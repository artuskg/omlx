import json
import logging
import re
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path
from threading import Lock

import mlx.core as mx
import mlx.nn as nn

from omlx.patches.mlx_vlm_mtp.qwen38_fp8 import dequantize_fp8_weights
from omlx.patches.mlx_vlm_qwen4_exp_compat.lm_head_override import (
    SIDECAR_NAME,
    LMHeadOverride,
)

from ..base import InputEmbeddingsFeatures
from ..qwen3_5 import Model as Qwen3_5Model
from ..qwen3_5.qwen3_5 import sanitize_key
from . import flashalign
from .config import ModelConfig
from .language import (
    LanguageModel,
    Qwen4ExpMTPModule,
    Qwen4ExpRMSNorm,
    compile_hyper_connections,
    fuse_hyper_connection_projections,
    fuse_resident_ple_embeddings,
    get_mtp_runtime,
    get_ple_runtime_mode,
)
from .vision import _VISION_PREFIXES, TEXT_ONLY_LOAD, VisionModel, vision_weight_key

logger = logging.getLogger(__name__)

_NGRAM_SHARD_RE = re.compile(r"\.ngram_embedding\.shard_(\d+)(?=\.)")
_NGRAM_STORAGE_RE = re.compile(
    r"\.ple\.ple_embedding\.ngram_embedding\."
    r"(?:shard_\d+|shards\.\d+)\.(?:weight|scales|biases)$"
)
_MTP_PREFIXES = (
    "model.language_model.mtp.",
    "language_model.mtp.",
    "model.mtp.",
    "mtp.",
)
# mlx-lm: its Qwen4 conversion saves the text model at the top level.
_MLX_LM_PREFIXES = (
    ("model.", "language_model.model."),
    ("lm_head.", "language_model.lm_head."),
)
_MLX_LM_NGRAM_TABLE_RE = re.compile(r"\.ngram_embedding\.(\d+)\.")
_PLE_ID_CONSTANTS = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
_RMSNORM_CENTER_ANCHOR_RE = re.compile(
    r"^language_model\.model\.layers\.\d+"
    r"\.attn_hyper_connection\.hc_norm\.weight$"
)
_RMSNORM_CENTER_MIN_ANCHORS = 8
_RMSNORM_ONES_CENTERED_VOTE = 0.9
_RMSNORM_ONES_CENTERED_MEDIAN_MIN = 0.75
_RMSNORM_ONES_CENTERED_MEDIAN_MAX = 1.5
_RMSNORM_ZERO_CENTERED_VOTE = 0.1
_RMSNORM_ZERO_CENTERED_MEDIAN_MIN = -0.5
_RMSNORM_ZERO_CENTERED_MEDIAN_MAX = 0.25


def _normalize_ones_centered_rmsnorm_weights(model, weights):
    """Canonicalize legacy direct-gamma Qwen4 RMSNorm checkpoints.

    Qwen4 stores most RMSNorm parameters as a residual around zero and applies
    ``1 + weight`` at runtime. Some early community MLX conversions instead
    stored the direct gamma around one. Use the stable per-layer attention
    hyper-connection norms to identify that checkpoint-wide conversion, then
    recenter only modules backed by :class:`Qwen4ExpRMSNorm`.

    The MTP head is normalized using the base-model decision. Its trained norm
    means are not independently centered near zero, so sampling the MTP head
    alone would be ambiguous.
    """
    named_modules = getattr(model, "named_modules", None)
    if named_modules is None:
        return

    anchors = [
        value
        for key, value in weights.items()
        if _RMSNORM_CENTER_ANCHOR_RE.fullmatch(key)
        and isinstance(value, mx.array)
        and mx.issubdtype(value.dtype, mx.floating)
    ]
    if len(anchors) < _RMSNORM_CENTER_MIN_ANCHORS:
        return

    means = mx.stack([mx.mean(value.astype(mx.float32)) for value in anchors])
    median = mx.median(means)
    ones_count = mx.sum((means > 0.5).astype(mx.int32))
    mx.eval(median, ones_count)
    median_value = float(median.item())
    ones_vote_value = int(ones_count.item()) / len(anchors)

    ones_centered = (
        ones_vote_value >= _RMSNORM_ONES_CENTERED_VOTE
        and _RMSNORM_ONES_CENTERED_MEDIAN_MIN
        <= median_value
        <= _RMSNORM_ONES_CENTERED_MEDIAN_MAX
    )
    zero_centered = (
        ones_vote_value <= _RMSNORM_ZERO_CENTERED_VOTE
        and _RMSNORM_ZERO_CENTERED_MEDIAN_MIN
        <= median_value
        <= _RMSNORM_ZERO_CENTERED_MEDIAN_MAX
    )
    if not ones_centered:
        if not zero_centered:
            logger.warning(
                "Qwen4-Exp RMSNorm checkpoint centering is ambiguous "
                "(%d anchors, median %.4f, ones-centered vote %.1f%%); "
                "leaving weights unchanged",
                len(anchors),
                median_value,
                ones_vote_value * 100.0,
            )
        return

    logger.info(
        "Canonicalized %d ones-centered Qwen4-Exp RMSNorm tensors "
        "(%d anchors, median %.4f)",
        _recenter_rmsnorm_weights(model, weights),
        len(anchors),
        median_value,
    )


def _recenter_rmsnorm_weights(model, weights) -> int:
    target_keys = {
        f"{path}.weight"
        for path, module in model.named_modules()
        if isinstance(module, Qwen4ExpRMSNorm)
    }
    normalized = 0
    for key in target_keys:
        value = weights.get(key)
        if not isinstance(value, mx.array) or not mx.issubdtype(
            value.dtype, mx.floating
        ):
            continue
        # Subtract in FP32: in BF16 it can lose information for direct gamma
        # values below 0.5, which occur in the trained MTP head. Keep the
        # checkpoint dtype when it holds the residual exactly (gammas in
        # [0.5, 2] always do), so 1 + weight is unchanged and BF16-only kernels
        # such as the fused hyper-connection norm still apply.
        residual = value.astype(mx.float32) - 1.0
        narrow = residual.astype(value.dtype)
        exact = mx.array_equal(narrow.astype(mx.float32), residual).item()
        weights[key] = narrow if exact else residual
        normalized += 1
    return normalized


def _from_mlx_lm_layout(model, weights):
    """Runtime names and splits for a checkpoint saved by mlx-lm's Qwen4 port."""
    if not any(key.startswith("model.layers.") for key in weights):
        return weights
    text = model.config.text_config
    renamed = {}
    for key, value in weights.items():
        if key.startswith(_VISION_PREFIXES):
            renamed[vision_weight_key(key)] = value
            continue
        for old, new in _MLX_LM_PREFIXES:
            if key.startswith(old):
                key = new + key[len(old) :]
                break
        table = _MLX_LM_NGRAM_TABLE_RE.sub(r".ngram_embedding.shards.\1.", key)
        if table != key:
            model._renamed_module_paths.add(table.rpartition(".")[0])
        renamed[table] = value
    # mlx-lm: appends each block's injection rows to its mix-down projection.
    for key in [k for k in renamed if "_hyper_connection.input_mix_weight_down." in k]:
        stacked = renamed[key]
        if stacked.shape[0] > text.hc_lowrank:
            inject = key.replace("input_mix_weight_down", "block_inject_weight")
            renamed[key] = stacked[: text.hc_lowrank]
            renamed[inject] = stacked[text.hc_lowrank :]
            model._renamed_module_paths.add(inject.rpartition(".")[0])
    # mlx-lm: drops the n-gram id constants, which the config determines.
    for path, module in model.named_modules():
        if path.endswith("ple.ple_embedding"):
            for name in _PLE_ID_CONSTANTS:
                renamed.setdefault(f"{path}.{name}", getattr(module, name))
    # mlx-lm: stores each Qwen4ExpRMSNorm weight as 1 + weight.
    _recenter_rmsnorm_weights(model, renamed)
    return renamed


def _vision_shard_keys(checkpoint):
    index = checkpoint / "model.safetensors.index.json"
    if index.is_file():
        shards = {}
        for key, filename in json.loads(index.read_text())["weight_map"].items():
            if key.startswith(_VISION_PREFIXES):
                shards.setdefault(checkpoint / filename, []).append(key)
        return shards

    from safetensors import safe_open

    shards = {}
    for shard in sorted(checkpoint.glob("*.safetensors")):
        if shard.name in (SIDECAR_NAME, "consolidated.safetensors") or shard.name.startswith(
            "engram-"
        ):
            continue
        with safe_open(str(shard), framework="np") as handle:
            keys = [key for key in handle.keys() if key.startswith(_VISION_PREFIXES)]  # noqa: SIM118
        if keys:
            shards[shard] = keys
    return shards


def _prepare_vision_weights(weights, config, model, checkpoint):
    """Apply mlx-vlm's source-weight transforms and native format defaults."""
    from mlx_vlm.quantization.checkpoint import (
        merge_quantization_configs,
        transform_quantized_weights,
    )

    metadata = config.get("quantization_config") or (
        config.get("text_config") or {}
    ).get("quantization_config") or model.config.quantization_config
    quantization = config.get("quantization") or model.config.quantization
    weights, transformed = transform_quantized_weights(weights, metadata)
    metadata = metadata or {}
    method = metadata.get("quant_method")
    if quantization is None and method != "fp8":
        quantization = transformed
    if quantization is None:
        if method == "fp8":
            from mlx_vlm.fp8 import transform_fp8_weights

            config["quantization_config"] = metadata
            weights, quantization = transform_fp8_weights(weights, config)
        elif method in ("mxfp4", "mxfp8", "compressed-tensors"):
            mode = method
            if method == "compressed-tensors":
                mode = "mxfp4" if metadata.get("format") == "mxfp4-pack-quantized" else "affine"
            quantization = {
                **(metadata if mode == "mxfp8" else {}),
                "group_size": 32, "bits": 8 if mode == "mxfp8" else 4, "mode": mode,
            }
        elif {"group_size", "bits"} <= metadata.keys():
            quantization = metadata
        else:
            hf_config = checkpoint / "hf_quant_config.json"
            hf_quant = (
                json.loads(hf_config.read_text()).get("quantization", {})
                if not metadata and hf_config.is_file()
                else metadata
            )
            if hf_quant.get("quant_algo") == "NVFP4":
                quantization = {"group_size": 16, "bits": 4, "mode": "nvfp4"}

    weights = {
        vision_weight_key(key): value
        for key, value in dequantize_fp8_weights(weights, copy_weights=False).items()
    }
    if transformed is not None and method == "fp8":
        quantization = merge_quantization_configs(weights, quantization or transformed, transformed)
    if quantization is not None:
        config["quantization"] = {
            vision_weight_key(key): value for key, value in quantization.items()
        }
    return weights


class Model(Qwen3_5Model):
    def __init__(self, config: ModelConfig):
        nn.Module.__init__(self)
        self.config = config
        for name in ("quantization", "quantization_config"):
            quantization = getattr(config, name)
            if isinstance(quantization, dict):
                setattr(config, name, {
                    vision_weight_key(key): value for key, value in quantization.items()
                })
        self._renamed_module_paths = set()
        self._text_only = TEXT_ONLY_LOAD.get()
        self._vision_lock = Lock()
        self._vision_users = 0
        self._vision_pinned = config.vision_config is not None and not self._text_only
        object.__setattr__(self, "_vision_shards_by_path", {})
        if self._vision_pinned:
            self.vision_tower = VisionModel(config.vision_config)
        self.language_model = LanguageModel(config.text_config, config)
        if get_mtp_runtime().enabled:
            self.mtp = Qwen4ExpMTPModule(config.text_config)
            self.language_model.bind_mtp_owner(self)

    def quantization_path_aliases(self, path):
        if path not in self._renamed_module_paths:
            return ()
        source = path.replace("block_inject_weight", "input_mix_weight_down")
        source = source.replace(".ngram_embedding.shards.", ".ngram_embedding.")
        return source, source.removeprefix("language_model.")

    def _vision_checkpoint(self, model_path):
        path = model_path or self.config.model_path
        if path is None:
            raise ValueError("Pass the local Qwen4-Exp checkpoint path to load vision")
        checkpoint = Path(path).resolve(strict=True)
        if not checkpoint.is_dir():
            raise NotADirectoryError(checkpoint)
        return checkpoint

    def has_vision_weights(self, model_path=None) -> bool:
        """Check the index or safetensors headers without reading tensor data."""
        if self.config.vision_config is None:
            return False
        with self._vision_lock:
            return bool(self._vision_shards(self._vision_checkpoint(model_path)))

    def _vision_shards(self, checkpoint):
        if checkpoint not in self._vision_shards_by_path:
            self._vision_shards_by_path[checkpoint] = _vision_shard_keys(checkpoint)
        return self._vision_shards_by_path[checkpoint]

    def load_vision(self, model_path=None) -> bool:
        """Pin the vision tower, loading it if absent."""
        with self._vision_lock:
            loaded = "vision_tower" not in self
            if loaded:
                self._load_vision(model_path)
            self._vision_pinned = True
            return loaded

    def _load_vision(self, model_path):
        if self.config.vision_config is None:
            raise ValueError("The Qwen4-Exp checkpoint has no vision configuration")
        checkpoint = self._vision_checkpoint(model_path)
        shards = self._vision_shards(checkpoint)
        if not shards:
            raise ValueError(f"The Qwen4-Exp checkpoint has no vision weights: {checkpoint}")

        from mlx_vlm.utils import load_model_weights

        weights = {}
        for shard, keys in shards.items():
            # MLX safetensors loads are lazy. Only the selected arrays are
            # retained and evaluated, even in shards shared with text weights.
            arrays = mx.load(str(shard))
            weights.update((key, arrays[key]) for key in keys)
            del arrays

        token = TEXT_ONLY_LOAD.set(False)
        try:
            tower = VisionModel(self.config.vision_config)
        finally:
            TEXT_ONLY_LOAD.reset(token)
        config_file = checkpoint / "config.json"
        config = json.loads(config_file.read_text()) if config_file.is_file() else {}
        if not config.get("vision_config"):
            config["vision_config"] = asdict(self.config.vision_config)
        weights = tower.sanitize(_prepare_vision_weights(weights, config, self, checkpoint))

        # Keep the tower's normal module paths for the full loader's quantization
        # predicate and strict shape/key validation.
        holder = nn.Module()
        holder.vision_tower = tower
        load_model_weights(holder, config, weights, checkpoint, lazy=True, strict=True)
        mx.eval(holder.parameters())
        if getattr(self, "_omlx_fp16_recast", False):
            from omlx.utils.model_loading import cast_bf16_params_to_fp16

            cast_bf16_params_to_fp16(holder)
        self.vision_tower = holder.vision_tower
        self._text_only = False

    def unload_vision(self) -> bool:
        """Unpin the tower, deferring release while any request has a lease."""
        with self._vision_lock:
            self._vision_pinned = False
            if self._vision_users or "vision_tower" not in self:
                return False
            self._release_vision()
            return True

    def _release_vision(self):
        del self["vision_tower"]
        self._text_only = True
        mx.synchronize()
        mx.clear_cache()

    @contextmanager
    def vision_lease(self, model_path=None):
        """Keep vision resident while the caller encodes and evaluates its outputs."""
        with self._vision_lock:
            if "vision_tower" not in self:
                self._load_vision(model_path)
                self._vision_pinned = False
            self._vision_users += 1
        try:
            yield
        finally:
            with self._vision_lock:
                self._vision_users -= 1
                if not self._vision_users and not self._vision_pinned:
                    self._release_vision()

    def get_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
        if pixel_values is None:
            pixel_values = kwargs.get("pixel_values_videos")
        if pixel_values is None:
            return super().get_input_embeddings(input_ids, **kwargs)

        image_grid = kwargs.get("image_grid_thw")
        video_grid = kwargs.get("video_grid_thw")
        cache = kwargs.get("vision_cache")
        image_key = kwargs.get("_image_key")
        features = kwargs.get("cached_image_features")
        if features is None and cache is not None and image_key is not None:
            features = cache.get(image_key)

        needs_tower = features is None
        with self.vision_lease() if needs_tower else nullcontext():
            if needs_tower:
                grid = image_grid if image_grid is not None else video_grid
                features = self.vision_tower.encode(pixel_values, grid)
                if cache is not None and image_key is not None:
                    cache.put(image_key, features)

            inputs_embeds, _ = self.merge_input_ids_with_image_features(
                features,
                self.language_model.model.embed_tokens(input_ids),
                input_ids,
                self.config.image_token_index,
                self.config.video_token_index,
            )
            position_ids, rope_deltas = self.language_model.get_rope_index(
                input_ids, image_grid, video_grid, kwargs.get("mask")
            )
            result = InputEmbeddingsFeatures(
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                rope_deltas=rope_deltas,
            )
            if needs_tower:
                mx.eval(inputs_embeds, position_ids, rope_deltas)
            return result

    def sanitize(self, weights):
        if self._text_only:
            weights = {
                key: value for key, value in weights.items() if not key.startswith(_VISION_PREFIXES)
            }
        weights = _from_mlx_lm_layout(self, weights)
        if get_ple_runtime_mode() == "mmap" and not getattr(
            self, "_omlx_preserve_qwen4_ple_for_quantization", False
        ):
            for key in [key for key in weights if _NGRAM_STORAGE_RE.search(key)]:
                weights.pop(key)
        weights = dequantize_fp8_weights(weights, copy_weights=False)
        for layer_id in getattr(self.config.text_config, "ple_layer_ids", ()):
            source_scale_key = (
                f"model.language_model.layers.{int(layer_id) - 1}.ple."
                "ple_embedding.ngram_embedding.weight_scale"
            )
            runtime_scale_key = (
                f"language_model.model.layers.{int(layer_id) - 1}.ple."
                "ple_embedding.ngram_embedding.weight_scale"
            )
            # Converted MLX checkpoints already use the runtime prefix. Do not
            # add the raw-HF default as a second key: sanitize_key() maps both
            # spellings to runtime_scale_key, and the default would otherwise
            # overwrite a real shared FP8 PLE scale during normalization.
            if (
                source_scale_key not in weights
                and runtime_scale_key not in weights
            ):
                weights[source_scale_key] = mx.ones((1,), dtype=mx.bfloat16)
        mtp_enabled = get_mtp_runtime().enabled

        normalized = {}
        for key, value in weights.items():
            mtp_key = next(
                (prefix for prefix in _MTP_PREFIXES if key.startswith(prefix)),
                None,
            )
            if mtp_key is not None:
                if not mtp_enabled:
                    continue
                key = "mtp." + key[len(mtp_key) :]
            normalized[key] = value
        weights = normalized

        if self.config.text_config.tie_word_embeddings:
            weights.pop("lm_head.weight", None)

        num_experts = int(getattr(self.config.text_config, "num_experts", 0) or 0)

        def stack_experts(prefix, expert_count):
            if f"{prefix}.switch_mlp.gate_proj.weight" in weights:
                return

            gate_up_key = next(
                (
                    key
                    for key in (
                        f"{prefix}.experts.gate_up_proj",
                        f"{prefix}.experts.gate_up_proj.weight",
                    )
                    if key in weights
                ),
                None,
            )
            if gate_up_key is not None:
                gate, up = mx.split(weights.pop(gate_up_key), 2, axis=-2)
                weights[f"{prefix}.switch_mlp.gate_proj.weight"] = gate
                weights[f"{prefix}.switch_mlp.up_proj.weight"] = up
                for down_key in (
                    f"{prefix}.experts.down_proj",
                    f"{prefix}.experts.down_proj.weight",
                ):
                    if down_key in weights:
                        weights[f"{prefix}.switch_mlp.down_proj.weight"] = weights.pop(
                            down_key
                        )
                        break
                for suffix in ("scales", "biases"):
                    key = f"{prefix}.experts.gate_up_proj.{suffix}"
                    if key in weights:
                        gate, up = mx.split(weights.pop(key), 2, axis=-2)
                        weights[f"{prefix}.switch_mlp.gate_proj.{suffix}"] = gate
                        weights[f"{prefix}.switch_mlp.up_proj.{suffix}"] = up
                    key = f"{prefix}.experts.down_proj.{suffix}"
                    if key in weights:
                        weights[f"{prefix}.switch_mlp.down_proj.{suffix}"] = (
                            weights.pop(key)
                        )
                return

            if f"{prefix}.experts.0.gate_proj.weight" not in weights:
                return
            for projection in ("gate_proj", "up_proj", "down_proj"):
                for suffix in ("weight", "scales", "biases"):
                    first = f"{prefix}.experts.0.{projection}.{suffix}"
                    if first not in weights:
                        continue
                    weights[f"{prefix}.switch_mlp.{projection}.{suffix}"] = mx.stack(
                        [
                            weights.pop(
                                f"{prefix}.experts.{expert}.{projection}.{suffix}"
                            )
                            for expert in range(expert_count)
                        ]
                    )

        for layer_idx in range(self.config.text_config.num_hidden_layers):
            stack_experts(f"model.language_model.layers.{layer_idx}.mlp", num_experts)

        if mtp_enabled:
            mtp_num_experts = getattr(self.config.text_config, "mtp_num_experts", None)
            if mtp_num_experts is None:
                mtp_num_experts = num_experts
            mtp_layer_indices = sorted(
                {
                    int(key.split(".")[2])
                    for key in weights
                    if key.startswith("mtp.layers.")
                    and len(key.split(".")) > 2
                    and key.split(".")[2].isdigit()
                }
            )
            for layer_idx in mtp_layer_indices:
                stack_experts(f"mtp.layers.{layer_idx}.mlp", mtp_num_experts)

        sanitized = {}
        for key, value in weights.items():
            key = vision_weight_key(sanitize_key(key))
            key = _NGRAM_SHARD_RE.sub(r".ngram_embedding.shards.\1", key)
            if "conv1d.weight" in key and value.shape[-1] != 1:
                value = value.moveaxis(2, 1)
            sanitized[key] = value
        _normalize_ones_centered_rmsnorm_weights(self, sanitized)
        return sanitized

    def _load_lm_head_override(self):
        if self.config.model_path is None:
            return
        language = self.language_model
        if language._lm_head_override is None:
            language._lm_head_override = LMHeadOverride.load(
                Path(self.config.model_path),
                hidden_size=language.args.hidden_size,
                vocab_size=language.args.vocab_size,
            )

    def _load_steering_sidecar(self):
        language = self.language_model
        core = language.model
        num_layers = len(core.layers)
        for lidx in range(num_layers):
            target = (
                core.layers[lidx + 1].attn_hyper_connection
                if (lidx + 1 < num_layers)
                else core.hyper_connection_mixer
            )
            target._fa_layer_idx = lidx
        mtp = getattr(self, "mtp", None)
        if mtp is not None and hasattr(mtp, "hyper_connection_mixer"):
            mtp.hyper_connection_mixer._fa_layer_idx = -1
        if getattr(language, "_steering_sidecar", None) is None:
            model_path = (
                Path(self.config.model_path) if self.config.model_path is not None else None
            )
            sidecar = flashalign.maybe_load_sidecar_for_model(
                model_path,
                hidden_size=language.args.hidden_size,
                hc_count=getattr(language.args, "hc_count", 4),
                num_layers=num_layers,
            )
            language._steering_sidecar = sidecar
            self._steering_sidecar = sidecar

    def load_weights(self, weights, strict=True):
        result = super().load_weights(weights, strict=strict)
        self._load_lm_head_override()
        self._load_steering_sidecar()
        mtp_enabled = get_mtp_runtime().enabled
        hybrid = 0 if mtp_enabled else fuse_hyper_connection_projections(self)
        fused_ple = fuse_resident_ple_embeddings(self)
        compiled = compile_hyper_connections(self)
        if mtp_enabled:
            logger.info(
                "Skipped Qwen4-Exp exact hybrid projections while "
                "Lightning MTP target verification is enabled"
            )
        logger.info(
            "Enabled Qwen4-Exp hyper-connection optimizations: "
            "%d exact hybrid projection pairs, %d compiled decode paths",
            hybrid,
            compiled,
        )
        if fused_ple:
            logger.info(
                "Fused %d resident Qwen4-Exp PLE table into one packed "
                "device-side embedding",
                fused_ple,
            )
        return result

    def close(self):
        """Release external PLE mmap handles during oMLX model unload."""
        for layer in self.language_model.model.layers:
            ple = getattr(layer, "ple", None)
            embedding = getattr(
                getattr(ple, "ple_embedding", None), "ngram_embedding", None
            )
            close = getattr(embedding, "close", None)
            if close is not None:
                close()

    @property
    def quant_predicate(self):
        return self.language_model.quant_predicate

    @property
    def cast_predicate(self):
        return self.language_model.cast_predicate
