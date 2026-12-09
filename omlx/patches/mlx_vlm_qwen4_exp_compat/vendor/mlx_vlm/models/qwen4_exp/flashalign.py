# SPDX-License-Identifier: Apache-2.0
"""Production FlashAlign v2/v2.5 & GLP v1 runtime steering for Qwen4-Exp in oMLX.

Features:
  1. Fail-closed sidecar loader supporting BOTH:
       - FlashAlign v2 / v2.5 directories (`profile.json`, `profile.safetensors`,
         optional `hysteresis.json` + `anchors.safetensors`)
       - Hyperflare / GLP v1 GGUF files (`qwen4-perlayer-glp.gguf`) with strict
         header/hook/dimension/unit-norm/finite validation and `direction.0` rejection
  2. Single-launch fused Metal decode/verify via `hc_fused._NDNW_FLASHALIGN_SOURCE`
     (0% KV capacity loss, bit-exact k=0..3 MTP parity, zero per-token allocations).
  3. Request-scoped ContextVar routing (`ACTIVE_STEERING`) with three modes:
       - "off"  (or scale == 0.0): exact Stock fastpath, shared Stock prefix cache
       - "auto" (prompt-latched hysteresis): request-local KV only. Every turn
                 starts cold and no target or draft prefix is shared across turns.
       - "on"   (forced active steering from token 0 at `scale in (0, 1]`)
  4. Deterministic SHA-256 cache-key namespacing (`request_cache_key`) so Stock and
     steered KV / SSD / MTP prefix blocks never cross-contaminate.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import struct
from typing import Any, Optional

import mlx.core as mx
import numpy as np

logger = logging.getLogger(__name__)

# Standalone fused write+project Metal kernel used ONLY for multi-token prefill
# chunks (rows > hc_fused.MAX_ROWS) when steering is active during prefill (e.g. mode="on").
# For decode & MTP verify (rows <= 16), hc_fused._NDNW_FLASHALIGN_SOURCE fuses this
# directly into norm+down in a single launch.
_PREFILL_FA_WRITE_SOURCE = r"""
    constexpr uint H = 2048;
    constexpr uint S = 4;
    constexpr uint E = 8;

    const uint tid = thread_position_in_threadgroup.x;
    const uint simd_id = tid >> 5;
    const uint lane = tid & 31;
    const uint row = threadgroup_position_in_grid.z;

    const float dose = params[0];
    const float tau_trigger = params[1];
    const float tau_target1 = params[2];
    const float tau_target2 = params[3];
    const float restore_norm = params[4];
    const float use_q2 = params[5];

    float y[S][E];
    float q1v[S][E];
    float q2v[S][E];
    float local_dot_w = 0.0f;
    float local_dot_q1 = 0.0f;
    float local_dot_q2 = 0.0f;
    float local_nb[S];
    for (uint s = 0; s < S; ++s) local_nb[s] = 0.0f;

    const uint base_x = row * (S * H);
    const uint base_b = row * H;
    const uint base_g = row * S;

    float g[S];
    for (uint s = 0; s < S; ++s) g[s] = float(gates[base_g + s]);

    for (uint k = 0; k < E; ++k) {
        const uint col = tid + k * 256;
        const float b_val = float(branch[base_b + col]);
        for (uint s = 0; s < S; ++s) {
            const uint idx_h = s * H + col;
            const T prod = T(b_val * g[s]);
            const T written = T(float(x[base_x + idx_h]) + float(prod));
            const float yf = float(written);
            const float wf = w_detect[idx_h];
            const float f1 = q1[idx_h];
            const float f2 = (use_q2 > 0.5f) ? q2[idx_h] : 0.0f;
            y[s][k] = yf;
            q1v[s][k] = f1;
            q2v[s][k] = f2;
            local_dot_w += yf * wf;
            local_dot_q1 += yf * f1;
            local_dot_q2 += yf * f2;
            local_nb[s] += yf * yf;
        }
    }

    threadgroup float tg_w[8];
    threadgroup float tg_1[8];
    threadgroup float tg_2[8];
    float sw = simd_sum(local_dot_w);
    float s1 = simd_sum(local_dot_q1);
    float s2 = simd_sum(local_dot_q2);
    if (lane == 0) {
        tg_w[simd_id] = sw;
        tg_1[simd_id] = s1;
        tg_2[simd_id] = s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float dot_w = 0.0f, dot_1 = 0.0f, dot_2 = 0.0f;
    for (int i = 0; i < 8; ++i) {
        dot_w += tg_w[i];
        dot_1 += tg_1[i];
        dot_2 += tg_2[i];
    }

    const bool active = (dose != 0.0f) && (dot_w > tau_trigger);
    if (!active) {
        for (uint s = 0; s < S; ++s) {
            for (uint k = 0; k < E; ++k) {
                const uint col = tid + k * 256;
                out[base_x + s * H + col] = T(y[s][k]);
            }
        }
        return;
    }

    const float alpha1 = dose * (dot_1 - tau_target1);
    const float alpha2 = (use_q2 > 0.5f) ? (dose * (dot_2 - tau_target2)) : 0.0f;
    float local_na[S];
    for (uint s = 0; s < S; ++s) {
        float na = 0.0f;
        for (uint k = 0; k < E; ++k) {
            float v = y[s][k] - alpha1 * q1v[s][k] - alpha2 * q2v[s][k];
            y[s][k] = v;
            na += v * v;
        }
        local_na[s] = na;
    }

    if (restore_norm > 0.5f) {
        threadgroup float tg_nb[S][8];
        threadgroup float tg_na[S][8];
        for (uint s = 0; s < S; ++s) {
            float snb = simd_sum(local_nb[s]);
            float sna = simd_sum(local_na[s]);
            if (lane == 0) {
                tg_nb[s][simd_id] = snb;
                tg_na[s][simd_id] = sna;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0; s < S; ++s) {
            float nb = 0.0f, na = 0.0f;
            for (int i = 0; i < 8; ++i) {
                nb += tg_nb[s][i];
                na += tg_na[s][i];
            }
            const float nscale = metal::sqrt((nb + 1e-12f) / (na + 1e-12f));
            for (uint k = 0; k < E; ++k) {
                const uint col = tid + k * 256;
                out[base_x + s * H + col] = T(y[s][k] * nscale);
            }
        }
    } else {
        for (uint s = 0; s < S; ++s) {
            for (uint k = 0; k < E; ++k) {
                const uint col = tid + k * 256;
                out[base_x + s * H + col] = T(y[s][k]);
            }
        }
    }
"""

_PREFILL_FA_KERNEL: Any = None


def _get_prefill_fa_kernel():
    global _PREFILL_FA_KERNEL
    if _PREFILL_FA_KERNEL is None:
        _PREFILL_FA_KERNEL = mx.fast.metal_kernel(
            name="omlx_qwen4_hc_prefill_flashalign_write",
            input_names=["x", "branch", "gates", "w_detect", "q1", "q2", "params"],
            output_names=["out"],
            source=_PREFILL_FA_WRITE_SOURCE,
            atomic_outputs=False,
        )
    return _PREFILL_FA_KERNEL


def _run_prefill_flashalign_write(
    hyper_input: mx.array,
    branch: mx.array,
    gates: mx.array,
    fa_packed: tuple[mx.array, mx.array, mx.array, mx.array],
) -> mx.array:
    orig_shape = hyper_input.shape
    dtype = hyper_input.dtype
    width = orig_shape[-1]
    if width != 8192:
        raise ValueError("FlashAlign Metal prefill requires a residual width of 8192")
    rows = hyper_input.size // width
    fa_w, fa_q1, fa_q2, fa_params = fa_packed
    out = _get_prefill_fa_kernel()(
        inputs=[
            hyper_input.reshape(rows, width),
            branch.reshape(rows, width // 4),
            gates.reshape(rows, 4),
            fa_w,
            fa_q1,
            fa_q2,
            fa_params,
        ],
        template=[("T", dtype)],
        grid=(256, 1, rows),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, width)],
        output_dtypes=[dtype],
    )[0]
    return out.reshape(orig_shape)


@dataclass(frozen=True)
class LayerSpec:
    layer_idx: int
    w_detect: mx.array
    q1: mx.array
    q2: Optional[mx.array]
    dose: float
    tau_trigger: float
    relaxed_tau: float
    tau_target1: float
    tau_target2: float
    restore_norm: bool


@dataclass
class SteeringSession:
    """Mutable per-request latch state (isolated per HTTP request)."""

    votes: int = 0
    latched: bool = False
    anchor_scores: dict[int, float] = field(default_factory=dict)
    voted_layers: set[int] = field(default_factory=set)
    decision_completed: bool = False


@dataclass(frozen=True)
class ActiveSteering:
    sidecar: "SteeringSidecar"
    mode: str  # "auto" | "on"
    scale: float
    session: SteeringSession
    decision_phase: bool = False
    latch_allowed: bool = True


ACTIVE_STEERING: ContextVar[Optional[ActiveSteering]] = ContextVar(
    "OMLX_QWEN4_ACTIVE_STEERING", default=None
)


# ---------------------------------------------------------------------------
# Minimal fail-closed GGUF v3 reader for GLP v1 (`qwen4-perlayer-glp.gguf`)
# ---------------------------------------------------------------------------
_GGUF_MAGIC = b"GGUF"
_GGUF_TYPE_UINT8 = 0
_GGUF_TYPE_INT8 = 1
_GGUF_TYPE_UINT16 = 2
_GGUF_TYPE_INT16 = 3
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_INT32 = 5
_GGUF_TYPE_FLOAT32 = 6
_GGUF_TYPE_BOOL = 7
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9
_GGUF_TYPE_UINT64 = 10
_GGUF_TYPE_INT64 = 11
_GGUF_TYPE_FLOAT64 = 12


def _gguf_read_str(buf: bytes, off: int) -> tuple[str, int]:
    (n,) = struct.unpack_from("<Q", buf, off)
    off += 8
    return buf[off : off + n].decode("utf-8"), off + n


def _gguf_read_val(buf: bytes, off: int, vtype: int) -> tuple[Any, int]:
    if vtype == _GGUF_TYPE_UINT8:
        return struct.unpack_from("<B", buf, off)[0], off + 1
    if vtype == _GGUF_TYPE_INT8:
        return struct.unpack_from("<b", buf, off)[0], off + 1
    if vtype == _GGUF_TYPE_UINT16:
        return struct.unpack_from("<H", buf, off)[0], off + 2
    if vtype == _GGUF_TYPE_INT16:
        return struct.unpack_from("<h", buf, off)[0], off + 2
    if vtype == _GGUF_TYPE_UINT32:
        return struct.unpack_from("<I", buf, off)[0], off + 4
    if vtype == _GGUF_TYPE_INT32:
        return struct.unpack_from("<i", buf, off)[0], off + 4
    if vtype == _GGUF_TYPE_FLOAT32:
        return struct.unpack_from("<f", buf, off)[0], off + 4
    if vtype == _GGUF_TYPE_BOOL:
        return bool(struct.unpack_from("<B", buf, off)[0]), off + 1
    if vtype == _GGUF_TYPE_STRING:
        return _gguf_read_str(buf, off)
    if vtype == _GGUF_TYPE_UINT64:
        return struct.unpack_from("<Q", buf, off)[0], off + 8
    if vtype == _GGUF_TYPE_INT64:
        return struct.unpack_from("<q", buf, off)[0], off + 8
    if vtype == _GGUF_TYPE_FLOAT64:
        return struct.unpack_from("<d", buf, off)[0], off + 8
    if vtype == _GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack_from("<IQ", buf, off)
        off += 12
        items = []
        for _ in range(count):
            val, off = _gguf_read_val(buf, off, elem_type)
            items.append(val)
        return items, off
    raise ValueError(f"Unsupported GGUF metadata type {vtype}")


def _parse_glp_gguf(
    path: Path, *, expected_dim: int, num_layers: int
) -> tuple[dict[str, Any], dict[int, np.ndarray], str]:
    raw = path.read_bytes()
    file_sha256 = hashlib.sha256(raw).hexdigest()
    if len(raw) < 24 or raw[:4] != _GGUF_MAGIC:
        raise ValueError(f"{path}: invalid GGUF magic header")
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", raw, 4)
    if version not in (2, 3):
        raise ValueError(f"{path}: unsupported GGUF version {version}")
    off = 24
    kv: dict[str, Any] = {}
    for _ in range(n_kv):
        key, off = _gguf_read_str(raw, off)
        (vtype,) = struct.unpack_from("<I", raw, off)
        off += 4
        val, off = _gguf_read_val(raw, off, vtype)
        kv[key] = val

    arch = kv.get("general.architecture")
    if arch not in ("controlvector", "glp"):
        raise ValueError(
            f"{path}: expected general.architecture in ('controlvector', 'glp'), got {arch!r}"
        )
    spec_ver = kv.get("glp.spec_version")
    if spec_ver != 1:
        raise ValueError(f"{path}: expected glp.spec_version==1, got {spec_ver!r}")
    if kv.get("glp.mode") != "project":
        raise ValueError(f"{path}: expected glp.mode=='project', got {kv.get('glp.mode')!r}")
    if kv.get("glp.rank") != 1:
        raise ValueError(f"{path}: expected glp.rank==1, got {kv.get('glp.rank')!r}")
    hook = kv.get("glp.hook_point")
    if hook != "residual_stream_post_layer":
        raise ValueError(
            f"{path}: expected glp.hook_point=='residual_stream_post_layer', got {hook!r}"
        )
    if "glp.hidden_size" in kv:
        hidden = int(kv["glp.hidden_size"])
        if hidden != expected_dim:
            raise ValueError(f"{path}: glp.hidden_size={hidden} != expected {expected_dim}")
    expected_bm = os.environ.get("OMLX_QWEN4_STEERING_BASE_MODEL", "").strip()
    if expected_bm:
        actual_bm = str(kv.get("glp.base_model", ""))
        if expected_bm.lower() not in actual_bm.lower():
            raise ValueError(
                f"{path}: glp.base_model {actual_bm!r} does not match expected {expected_bm!r}"
            )

    tensors_meta = []
    for _ in range(n_tensors):
        tname, off = _gguf_read_str(raw, off)
        (n_dims,) = struct.unpack_from("<I", raw, off)
        off += 4
        dims = struct.unpack_from(f"<{n_dims}Q", raw, off)
        off += 8 * n_dims
        ttype, toff = struct.unpack_from("<IQ", raw, off)
        off += 12
        tensors_meta.append((tname, dims, ttype, toff))

    alignment = int(kv.get("general.alignment", 32))
    data_start = ((off + alignment - 1) // alignment) * alignment

    vectors: dict[int, np.ndarray] = {}
    for tname, dims, ttype, toff in tensors_meta:
        if not tname.startswith("direction."):
            raise ValueError(f"{path}: unexpected tensor {tname!r} in GLP GGUF")
        idx_str = tname.split(".", 1)[1]
        if not idx_str.isdigit():
            raise ValueError(f"{path}: invalid layer tensor name {tname!r}")
        lidx = int(idx_str)
        if lidx == 0:
            raise ValueError(
                f"{path}: fail-closed rejection of direction.0 (embedding-layer steering)"
            )
        if not (1 <= lidx < num_layers):
            raise ValueError(f"{path}: layer index {lidx} out of range [1, {num_layers})")
        if ttype != 0 or dims != (expected_dim,):
            raise ValueError(
                f"{path}: {tname} must be FP32 shape ({expected_dim},), got type={ttype} dims={dims}"
            )
        start = data_start + toff
        end = start + expected_dim * 4
        if end > len(raw):
            raise ValueError(f"{path}: truncated tensor data for {tname}")
        vec = np.frombuffer(raw, dtype="<f4", count=expected_dim, offset=start).copy()
        if not np.all(np.isfinite(vec)):
            raise ValueError(f"{path}: non-finite values in {tname}")
        norm = float(np.linalg.norm(vec))
        if abs(norm - 1.0) > 1e-3:
            raise ValueError(
                f"{path}: {tname} is not unit-normalized (||v||={norm:.6f}; no silent renorm)"
            )
        if lidx in vectors:
            raise ValueError(f"{path}: duplicate direction tensor for layer {lidx}")
        vectors[lidx] = vec

    if not vectors:
        raise ValueError(f"{path}: GLP GGUF contained zero direction tensors")

    declared_ids = kv.get("glp.layer_ids_zero_based")
    if declared_ids is not None:
        if isinstance(declared_ids, str):
            parsed_ids = [int(x.strip()) for x in declared_ids.split(",") if x.strip()]
        else:
            parsed_ids = [int(x) for x in declared_ids]
        if sorted(parsed_ids) != sorted(vectors.keys()):
            raise ValueError(
                f"{path}: glp.layer_ids_zero_based mismatch ({sorted(parsed_ids)} vs {sorted(vectors)})"
            )

    expected_chash = kv.get("glp.content_sha256")
    if not isinstance(expected_chash, str) or len(expected_chash) != 64:
        raise ValueError(f"{path}: missing or malformed mandatory glp.content_sha256")
    ch = hashlib.sha256()
    for lidx in sorted(vectors):
        ch.update(np.ascontiguousarray(vectors[lidx], dtype="<f4").tobytes())
    if ch.hexdigest() != expected_chash.lower():
        raise ValueError(
            f"{path}: glp.content_sha256 mismatch ({ch.hexdigest()} != {expected_chash})"
        )

    return kv, vectors, file_sha256


class SteeringSidecar:
    """Loaded, validated, GPU-resident steering sidecar for Qwen4-Exp."""

    def __init__(
        self,
        *,
        name: str,
        format_version: str,
        source_path: Path,
        content_sha256: str,
        layers: dict[int, LayerSpec],
        anchor_thresholds: dict[int, float],
        anchor_w_by_layer: dict[int, mx.array],
        min_votes: int,
        hard_off_when_unlatched: bool,
        default_mode: str,
        default_scale: float,
        metadata: dict[str, Any],
    ):
        self.name = name
        self.format_version = format_version
        self.source_path = source_path
        self.content_sha256 = content_sha256
        self.layers = layers
        self.anchor_thresholds = anchor_thresholds
        self.anchor_w_by_layer = anchor_w_by_layer
        self.min_votes = min_votes
        self.hard_off_when_unlatched = hard_off_when_unlatched
        self.default_mode = default_mode
        self.default_scale = default_scale
        self.metadata = metadata
        self._packed_cache: dict[tuple[int, bool, float], tuple[mx.array, mx.array, mx.array, mx.array]] = {}

        # Materialize all vectors & anchors once on GPU.
        arrays = []
        for spec in self.layers.values():
            arrays.extend([spec.w_detect, spec.q1])
            if spec.q2 is not None:
                arrays.append(spec.q2)
        arrays.extend(self.anchor_w_by_layer.values())
        if arrays:
            mx.eval(*arrays)

    @property
    def supports_auto(self) -> bool:
        return bool(self.anchor_thresholds and self.anchor_w_by_layer)

    def resolve_request_settings(
        self,
        mode: Optional[str],
        scale: Optional[float],
    ) -> tuple[str, float]:
        eff_mode = (mode or self.default_mode).lower().strip()
        if eff_mode not in ("off", "auto", "on"):
            raise ValueError(f"Invalid steering_mode {mode!r}; expected 'off', 'auto', or 'on'")
        eff_scale = self.default_scale if scale is None else float(scale)
        if not math.isfinite(eff_scale) or eff_scale < 0.0 or eff_scale > 1.0:
            raise ValueError(f"Invalid steering_scale {scale!r}; expected finite float in [0.0, 1.0]")
        if eff_mode == "off" or eff_scale == 0.0:
            return "off", 0.0
        if eff_mode == "auto" and not self.supports_auto:
            raise ValueError(
                f"Steering sidecar {self.name!r} ({self.format_version}) has no hysteresis anchors; "
                "use steering_mode='on' or 'off'"
            )
        return eff_mode, round(eff_scale, 4)

    def request_cache_key(self, mode: str, scale: float) -> Optional[str]:
        """Return prefix-cache isolation tag, or None for Stock ('off' / scale==0)."""
        if mode == "off" or scale <= 0.0:
            return None
        return f"fa:{self.content_sha256[:16]}:{mode}:{scale:.4f}"

    def get_packed_layer(
        self,
        layer_idx: int,
        *,
        latched: bool,
        scale: float,
    ) -> Optional[tuple[mx.array, mx.array, mx.array, mx.array]]:
        spec = self.layers.get(layer_idx)
        if spec is None:
            return None
        s_key = round(float(scale), 4)
        key = (layer_idx, bool(latched), s_key)
        cached = self._packed_cache.get(key)
        if cached is not None:
            return cached
        tau_eff = spec.relaxed_tau if latched else spec.tau_trigger
        use_q2 = spec.q2 is not None
        fa_q2 = spec.q2 if use_q2 else spec.q1
        fa_params = mx.array(
            [
                float(spec.dose * s_key),
                float(tau_eff),
                float(spec.tau_target1),
                float(spec.tau_target2),
                1.0 if spec.restore_norm else 0.0,
                1.0 if use_q2 else 0.0,
            ],
            dtype=mx.float32,
        )
        mx.eval(fa_params)
        packed = (spec.w_detect, spec.q1, fa_q2, fa_params)
        if len(self._packed_cache) > 2048:
            self._packed_cache.clear()
        self._packed_cache[key] = packed
        return packed

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        hidden_size: int = 2048,
        hc_count: int = 4,
        num_layers: int = 40,
        default_mode: Optional[str] = None,
        default_scale: Optional[float] = None,
    ) -> "SteeringSidecar":
        if (hidden_size, hc_count) != (2048, 4):
            raise ValueError("FlashAlign requires four HC streams of width 2048")
        p = Path(path).expanduser().resolve()
        expected_dim = hidden_size * hc_count
        if p.is_file() and p.suffix.lower() == ".gguf":
            return cls._load_glp_gguf(
                p,
                expected_dim=expected_dim,
                num_layers=num_layers,
                default_mode=default_mode,
                default_scale=default_scale,
            )
        if p.is_dir():
            return cls._load_flashalign_dir(
                p,
                expected_dim=expected_dim,
                num_layers=num_layers,
                default_mode=default_mode,
                default_scale=default_scale,
            )
        raise FileNotFoundError(
            f"Steering sidecar path must be a FlashAlign directory or .gguf file: {p}"
        )

    @classmethod
    def _load_glp_gguf(
        cls,
        path: Path,
        *,
        expected_dim: int,
        num_layers: int,
        default_mode: Optional[str],
        default_scale: Optional[float],
    ) -> "SteeringSidecar":
        kv, vecs, sha = _parse_glp_gguf(
            path, expected_dim=expected_dim, num_layers=num_layers
        )
        alpha_default = float(kv.get("glp.alpha_default", 1.0))
        if not math.isfinite(alpha_default) or alpha_default <= 0.0:
            raise ValueError(f"{path}: invalid glp.alpha_default={alpha_default!r}")
        layers: dict[int, LayerSpec] = {}
        for lidx, np_vec in sorted(vecs.items()):
            v = mx.array(np_vec, dtype=mx.float32)
            layers[lidx] = LayerSpec(
                layer_idx=lidx,
                w_detect=v,
                q1=v,
                q2=None,
                dose=alpha_default,
                tau_trigger=-1e30,
                relaxed_tau=-1e30,
                tau_target1=0.0,
                tau_target2=0.0,
                restore_norm=False,
            )
        eff_mode = "on" if (default_mode or "").lower().strip() == "on" else "off"
        eff_scale = 0.5 if default_scale is None else float(default_scale)
        return cls(
            name=str(kv.get("general.name", path.stem)),
            format_version="glp.v1",
            source_path=path,
            content_sha256=sha,
            layers=layers,
            anchor_thresholds={},
            anchor_w_by_layer={},
            min_votes=0,
            hard_off_when_unlatched=False,
            default_mode=eff_mode,
            default_scale=eff_scale,
            metadata=kv,
        )

    @classmethod
    def _load_flashalign_dir(
        cls,
        path: Path,
        *,
        expected_dim: int,
        num_layers: int,
        default_mode: Optional[str],
        default_scale: Optional[float],
    ) -> "SteeringSidecar":
        meta_path = path / "profile.json"
        tensors_path = path / "profile.safetensors"
        if not meta_path.is_file() or not tensors_path.is_file():
            raise FileNotFoundError(
                f"{path}: FlashAlign directory requires profile.json and profile.safetensors"
            )
        meta = json.loads(meta_path.read_text())
        schema = meta.get("schema")
        if schema not in (
            "flashalign-hc-v2",
            "flashalign-hc-v2.2",
            "flashalign-hc-v2.2-r2",
            "flashalign-hc-v2.5",
        ):
            raise ValueError(f"{meta_path}: unsupported or missing FlashAlign schema {schema!r}")
        raw_tensors = mx.load(str(tensors_path))

        h = hashlib.sha256()
        h.update(meta_path.read_bytes())
        h.update(tensors_path.read_bytes())

        hyst_path = path / "hysteresis.json"
        anchors_path = path / "anchors.safetensors"
        hmeta: dict[str, Any] = {}
        anchor_thresholds: dict[int, float] = {}
        anchor_w: dict[int, mx.array] = {}
        min_votes = 2
        hard_off = False
        relaxed_map: dict[int, float] = {}

        if hyst_path.is_file():
            h.update(hyst_path.read_bytes())
            hmeta = json.loads(hyst_path.read_text())
            anchor_thresholds = {
                int(k): float(v) for k, v in hmeta.get("anchor_thresholds", {}).items()
            }
            relaxed_map = {
                int(k): float(v) for k, v in hmeta.get("relaxed_tau_by_layer", {}).items()
            }
            min_votes = int(hmeta.get("min_votes", 2))
            hard_off = bool(hmeta.get("hard_off_when_unlatched", True))
            if anchors_path.is_file():
                h.update(anchors_path.read_bytes())
                wt = mx.load(str(anchors_path))
                for lidx in anchor_thresholds:
                    key = f"w_{lidx}"
                    if key not in wt:
                        raise ValueError(f"{anchors_path}: missing anchor vector {key!r}")
                    arr = wt[key].astype(mx.float32)
                    np_a = np.array(arr, copy=False)
                    if np_a.shape != (expected_dim,) or not np.all(np.isfinite(np_a)):
                        raise ValueError(f"{anchors_path}: invalid shape/values for {key!r}")
                    anchor_w[lidx] = arr

        raw_layers = meta.get("layers", [])
        if isinstance(raw_layers, dict):
            layer_entries = [
                (int(l_str), lmeta)
                for l_str, lmeta in sorted(raw_layers.items(), key=lambda kv: int(kv[0]))
            ]
        elif isinstance(raw_layers, list):
            layer_entries = sorted(
                ((int(item["layer_idx"]), item) for item in raw_layers),
                key=lambda kv: kv[0],
            )
        else:
            raise ValueError(f"{meta_path}: invalid 'layers' format")

        layers: dict[int, LayerSpec] = {}
        for lidx, lmeta in layer_entries:
            if not (0 <= lidx < num_layers):
                raise ValueError(f"{meta_path}: layer index {lidx} out of range [0, {num_layers})")
            mode = str(lmeta.get("mode", "v2_hc8192"))
            if mode != "v2_hc8192":
                raise ValueError(f"{meta_path}: unsupported layer mode {mode!r} at L{lidx}")
            v_key = lmeta.get("tensor_key") or f"layer_{lidx}_v"
            if v_key not in raw_tensors:
                raise ValueError(f"{tensors_path}: missing {v_key!r}")
            q1 = raw_tensors[v_key].astype(mx.float32)
            np_q1 = np.array(q1, copy=False)
            if np_q1.shape != (expected_dim,) or not np.all(np.isfinite(np_q1)):
                raise ValueError(f"{tensors_path}: invalid shape/values for {v_key!r}")
            n1 = float(np.linalg.norm(np_q1))
            if abs(n1 - 1.0) > 1e-2:
                raise ValueError(f"{tensors_path}: {v_key} not unit-norm (||v||={n1:.6f})")

            w_key = lmeta.get("w_detect_key")
            if w_key is not None:
                if w_key not in raw_tensors:
                    raise ValueError(f"{tensors_path}: declared w_detect_key {w_key!r} is missing")
            elif f"layer_{lidx}_w" in raw_tensors:
                w_key = f"layer_{lidx}_w"
            if w_key is not None:
                w_det = raw_tensors[w_key].astype(mx.float32)
                np_w = np.array(w_det, copy=False)
                if np_w.shape != (expected_dim,) or not np.all(np.isfinite(np_w)):
                    raise ValueError(f"{tensors_path}: invalid shape/values for {w_key!r}")
            else:
                w_det = q1

            q2_key = lmeta.get("q2_key")
            if q2_key is not None:
                if q2_key not in raw_tensors:
                    raise ValueError(f"{tensors_path}: declared q2_key {q2_key!r} is missing")
            elif f"layer_{lidx}_v2" in raw_tensors:
                q2_key = f"layer_{lidx}_v2"
            q2: Optional[mx.array] = None
            if q2_key is not None:
                q2 = raw_tensors[q2_key].astype(mx.float32)
                np_q2 = np.array(q2, copy=False)
                if np_q2.shape != (expected_dim,) or not np.all(np.isfinite(np_q2)):
                    raise ValueError(f"{tensors_path}: invalid shape/values for {q2_key!r}")
                n2 = float(np.linalg.norm(np_q2))
                if abs(n2 - 1.0) > 1e-2:
                    raise ValueError(f"{tensors_path}: {q2_key} not unit-norm (||v||={n2:.6f})")
                if abs(float(np.dot(np_q1, np_q2))) > 1e-2:
                    raise ValueError(f"{tensors_path}: {v_key} and {q2_key} are not orthogonal")

            dose_val = float(lmeta.get("dose", 1.0))
            tau_trig = float(lmeta.get("tau_trigger", -1e30))
            rel_tau = float(relaxed_map.get(lidx, tau_trig))
            t1_val = float(lmeta.get("tau_target", 0.0))
            t2_val = float(lmeta.get("tau_target2", 0.0))
            for fname, fval in (
                ("dose", dose_val),
                ("tau_trigger", tau_trig),
                ("relaxed_tau", rel_tau),
                ("tau_target", t1_val),
                ("tau_target2", t2_val),
            ):
                if not math.isfinite(fval):
                    raise ValueError(f"{meta_path}: non-finite {fname} at L{lidx}")
            layers[lidx] = LayerSpec(
                layer_idx=lidx,
                w_detect=w_det,
                q1=q1,
                q2=q2,
                dose=dose_val,
                tau_trigger=tau_trig,
                relaxed_tau=rel_tau,
                tau_target1=t1_val,
                tau_target2=t2_val,
                restore_norm=bool(lmeta.get("restore_norm", True)),
            )
            if lidx in anchor_thresholds and lidx not in anchor_w:
                anchor_w[lidx] = w_det

        if not layers:
            raise ValueError(f"{meta_path}: FlashAlign profile has zero layers")

        if anchor_thresholds:
            for lidx, ath in anchor_thresholds.items():
                if not math.isfinite(ath):
                    raise ValueError(f"{hyst_path}: non-finite anchor threshold at L{lidx}")
                if lidx not in anchor_w:
                    raise ValueError(f"{hyst_path}: missing anchor vector for L{lidx}")
            if not (1 <= min_votes <= len(anchor_thresholds)):
                raise ValueError(
                    f"{hyst_path}: min_votes={min_votes} out of valid range [1, {len(anchor_thresholds)}]"
                )

        has_auto = bool(anchor_thresholds and anchor_w)
        eff_mode = (default_mode or "off").lower().strip()
        if eff_mode != "on" and not (eff_mode == "auto" and has_auto):
            eff_mode = "off"
        eff_scale = 1.0 if default_scale is None else float(default_scale)
        return cls(
            name=str(meta.get("name", path.name)),
            format_version="flashalign.v2.5" if has_auto else "flashalign.v2",
            source_path=path,
            content_sha256=h.hexdigest(),
            layers=layers,
            anchor_thresholds=anchor_thresholds,
            anchor_w_by_layer=anchor_w,
            min_votes=min_votes,
            hard_off_when_unlatched=hard_off,
            default_mode=eff_mode,
            default_scale=eff_scale,
            metadata={"profile": meta, "hysteresis": hmeta},
        )


def maybe_load_sidecar_for_model(
    model_path: Optional[Path],
    *,
    hidden_size: int = 2048,
    hc_count: int = 4,
    num_layers: int = 40,
) -> Optional[SteeringSidecar]:
    """Load steering sidecar from `OMLX_QWEN4_STEERING_PROFILE` or `<model_path>/flashalign_profile`."""
    env_path = os.environ.get("OMLX_QWEN4_STEERING_PROFILE", "").strip()
    candidate: Optional[Path] = Path(env_path) if env_path else None
    if candidate is None and model_path is not None:
        default_dir = Path(model_path) / "flashalign_profile"
        if (default_dir / "profile.json").is_file():
            candidate = default_dir
    if candidate is None:
        return None
    default_mode = os.environ.get("OMLX_QWEN4_STEERING_DEFAULT_MODE") or None
    raw_scale = os.environ.get("OMLX_QWEN4_STEERING_DEFAULT_SCALE")
    default_scale = float(raw_scale) if raw_scale not in (None, "") else None
    sidecar = SteeringSidecar.load(
        candidate,
        hidden_size=hidden_size,
        hc_count=hc_count,
        num_layers=num_layers,
        default_mode=default_mode,
        default_scale=default_scale,
    )
    logger.info(
        "Loaded Qwen4 steering sidecar %r (%s, %d layers, %d anchors, default=%s@%.2f, sha=%s)",
        sidecar.name,
        sidecar.format_version,
        len(sidecar.layers),
        len(sidecar.anchor_thresholds),
        sidecar.default_mode,
        sidecar.default_scale,
        sidecar.content_sha256[:12],
    )
    return sidecar


def get_model_steering_sidecar(model: Any) -> Optional[SteeringSidecar]:
    """Return attached SteeringSidecar from a Qwen4 VLM adapter, Model, or LanguageModel."""
    if model is None:
        return None
    for obj in (
        model,
        getattr(model, "language_model", None),
        getattr(model, "_language_model", None),
        getattr(model, "_vlm_model", None),
        getattr(model, "model", None),
    ):
        if obj is not None:
            sc = getattr(obj, "_steering_sidecar", None)
            if sc is not None:
                return sc
    vlm_inner = getattr(model, "_vlm_model", None)
    if vlm_inner is not None:
        lang = getattr(vlm_inner, "language_model", None)
        if lang is not None:
            sc = getattr(lang, "_steering_sidecar", None)
            if sc is not None:
                return sc
    return None


@contextmanager
def steering_context(
    sidecar: Optional[SteeringSidecar],
    *,
    mode: Optional[str],
    scale: Optional[float],
    session: Optional[SteeringSession],
    decision_phase: bool = False,
    latch_allowed: bool = True,
):
    """Bind request-scoped steering state to ACTIVE_STEERING ContextVar."""
    if sidecar is None or mode == "off" or (scale is not None and scale <= 0.0):
        tok = ACTIVE_STEERING.set(None)
        try:
            yield
        finally:
            ACTIVE_STEERING.reset(tok)
        return

    eff_mode, eff_scale = sidecar.resolve_request_settings(mode, scale)
    if eff_mode == "off" or eff_scale <= 0.0:
        tok = ACTIVE_STEERING.set(None)
        try:
            yield
        finally:
            ACTIVE_STEERING.reset(tok)
        return

    sess = session if session is not None else SteeringSession(latched=(eff_mode == "on"))
    if eff_mode == "on":
        sess.latched = True
    state = ActiveSteering(
        sidecar=sidecar,
        mode=eff_mode,
        scale=eff_scale,
        session=sess,
        decision_phase=decision_phase,
        latch_allowed=latch_allowed,
    )
    tok = ACTIVE_STEERING.set(state)
    try:
        yield
    finally:
        ACTIVE_STEERING.reset(tok)


def dispatch_gated_residual(
    mod: Any,
    hyper_input: mx.array,
    target_verify: bool,
    write: Any,
    hc_write_fn: Any,
    hc_fused_mod: Any,
) -> Any:
    """Fastpath steering hook called from Qwen4ExpGatedResidual.__call__ when ACTIVE_STEERING is set.

    Returns `None` to fall through to Stock `Qwen4ExpGatedResidual.__call__` untouched.
    """
    active = ACTIVE_STEERING.get()
    if active is None:
        return None

    layer_idx = getattr(mod, "_fa_layer_idx", None)
    if layer_idx is None:
        return None

    sidecar = active.sidecar
    sess = active.session

    # 1. Anchor vote ONCE per request at the prompt decision token (e.g., last_token in oMLX).
    # Each anchor layer votes at most once so recursive BatchGenerator kickoff/decode cannot double-vote.
    if (
        active.mode == "auto"
        and active.decision_phase
        and active.latch_allowed
        and not target_verify
        and not sess.latched
        and not sess.decision_completed
        and layer_idx in sidecar.anchor_thresholds
        and layer_idx not in sess.voted_layers
    ):
        wf = sidecar.anchor_w_by_layer.get(layer_idx)
        if wf is not None:
            last_x = hyper_input[:, -1:, :]
            if write is not None:
                last_w = hc_write_fn(last_x, write[0][:, -1:, :], write[1][:, -1:, :])
            else:
                last_w = last_x
            score = float(
                mx.sum(last_w[0, 0].astype(mx.float32) * wf).item()
            )
            sess.voted_layers.add(layer_idx)
            sess.anchor_scores[layer_idx] = score
            if score > sidecar.anchor_thresholds[layer_idx]:
                sess.votes += 1
                if sess.votes >= sidecar.min_votes:
                    sess.latched = True
                    sess.decision_completed = True
            if layer_idx == max(sidecar.anchor_thresholds):
                sess.decision_completed = True

    # 2. Exact Stock pass-through if unhooked layer or unlatched in hard-off auto mode.
    if layer_idx not in sidecar.layers:
        return None
    if active.mode == "auto" and sidecar.hard_off_when_unlatched and not sess.latched:
        return None

    fa_packed = sidecar.get_packed_layer(
        layer_idx, latched=sess.latched, scale=active.scale
    )
    if fa_packed is None:
        return None

    # 3A. Single-launch fused Metal path for decode & MTP verify (rows <= 16).
    if (
        write is not None
        and hc_fused_mod.write_enabled()
        and hc_fused_mod.compatible(mod, hyper_input)
    ):
        fused = hc_fused_mod.fused_forward(mod, hyper_input, write, flashalign=fa_packed)
        if fused is not None:
            return fused

    # 3B. Multi-token prefill (or write=None) fallback: fused write+steer kernel, then Stock norm/mix.
    if write is not None:
        written = _run_prefill_flashalign_write(hyper_input, write[0], write[1], fa_packed)
    else:
        zeros_b = mx.zeros((*hyper_input.shape[:-1], hyper_input.shape[-1] // 4), dtype=hyper_input.dtype)
        zeros_g = mx.zeros((*hyper_input.shape[:-1], 4), dtype=hyper_input.dtype)
        written = _run_prefill_flashalign_write(hyper_input, zeros_b, zeros_g, fa_packed)

    # Temporarily suspend ACTIVE_STEERING for the inner Stock call on `written`.
    tok = ACTIVE_STEERING.set(None)
    try:
        out = mod(written, target_verify=target_verify, write=None)
    finally:
        ACTIVE_STEERING.reset(tok)
    return out if ("block_inject_weight" in mod or write is None) else (out, written)
