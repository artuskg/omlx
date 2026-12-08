"""GQA-8 attention over selected affine-8 rows of the Qwen4 cache."""

import os
from functools import lru_cache

import mlx.core as mx


@lru_cache(maxsize=1)
def _merge_kernel():
    return mx.fast.metal_kernel(
        name="qsa_affine8_merge",
        input_names=["partials", "stats"],
        output_names=["out"],
        source="""
        uint dim = thread_position_in_grid.x;
        uint qrow = thread_position_in_grid.y;
        uint base = qrow * P;
        float maximum = -INFINITY;
        for (uint i = 0; i < P; ++i) maximum = max(maximum, stats[(base + i) * 2]);
        float sum = 0.0f, norm = 0.0f;
        for (uint i = 0; i < P; ++i) {
            uint slot = base + i;
            float count = stats[slot * 2 + 1];
            if (count == 0) continue;
            float w = exp(stats[slot * 2] - maximum);
            sum = fma(w, partials[slot * 256 + dim], sum);
            norm = fma(w, count, norm);
        }
        out[qrow * 256 + dim] = norm > 0 ? T(sum / norm) : T(0);
        """,
    )


@lru_cache(maxsize=1)
def _shared_kv_kernel():
    """Load each four-token tile once per KV head and share it across eight queries."""
    return mx.fast.metal_kernel(
        name="qsa_affine8_shared_kv_partial",
        input_names=["queries", "kc", "ks", "kb", "vc", "vs", "vb", "indices", "valid"],
        output_names=["partials", "stats"],
        source="""
        constexpr uint PACK = 4;
        uint lane = thread_index_in_simdgroup;
        uint subgroup = simdgroup_index_in_threadgroup;
        uint split = threadgroup_position_in_grid.y;
        uint kvrow = threadgroup_position_in_grid.z;
        uint kv = kvrow % 2;
        uint row = kvrow / 2;
        uint qrow = row * 16 + kv * 8 + subgroup;
        uint slot = qrow * P + split;
        threadgroup T shared_k[PACK][256];
        threadgroup T shared_v[PACK][256];

        float acc[8] = {0.0f};
        float q[8];
        for (uint i = 0; i < 8; ++i) {
            q[i] = float(queries[qrow * 256 + (i / 4) * 128 + lane * 4 + i % 4]);
        }
        float maximum = -INFINITY;
        float total = 0.0f;
        for (uint base = split * C; base < min(uint(S), (split + 1) * C); base += PACK) {
            // One SIMDgroup per direction and token cooperatively decodes 256 values.
            uint load_token = base + subgroup / 2;
            bool load_key = (subgroup % 2 == 0);
            if (load_token < S && valid[row * S + load_token]) {
                uint pos = kv * N + uint(indices[row * S + load_token]);
                for (uint part = 0; part < 2; ++part) {
                    uint word = part * 32 + lane;
                    uint affine = pos * 4 + word / 16;
                    uint packed = load_key ? kc[pos * 64 + word] : vc[pos * 64 + word];
                    float scale = float(load_key ? ks[affine] : vs[affine]);
                    float bias = float(load_key ? kb[affine] : vb[affine]);
                    for (uint byte = 0; byte < 4; ++byte) {
                        uint dim = word * 4 + byte;
                        T rounded = T(fma(float(packed & 255u), scale, bias));
                        if (load_key) shared_k[subgroup / 2][dim] = rounded;
                        else shared_v[subgroup / 2][dim] = rounded;
                        packed >>= 8;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint i = 0; i < PACK && base + i < S; ++i) {
                if (!valid[row * S + base + i]) continue;
                float dot = 0.0f;
                for (uint d = 0; d < 8; ++d) {
                    uint dim = (d / 4) * 128 + lane * 4 + d % 4;
                    dot = fma(q[d], float(shared_k[i][dim]), dot);
                }
                float score = simd_sum(dot) * 0.0625f;
                float updated = max(maximum, score);
                float a = exp(maximum - updated);
                float b = exp(score - updated);
                total = fma(a, total, b);
                for (uint d = 0; d < 8; ++d) {
                    uint dim = (d / 4) * 128 + lane * 4 + d % 4;
                    acc[d] = fma(a, acc[d], b * float(shared_v[i][dim]));
                }
                maximum = updated;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint d = 0; d < 8; ++d) {
            partials[slot * 256 + (d / 4) * 128 + lane * 4 + d % 4] = acc[d];
        }
        if (lane == 0) {
            stats[slot * 2] = maximum;
            stats[slot * 2 + 1] = total;
        }
        """,
    )


def shared_affine8_attention(queries, keys, values, indices, valid, *, scale):
    """Return None for layouts that need the portable gather backend."""
    if os.environ.get("OMLX_QWEN4_QSA_FUSED_AFFINE8") == "0" or not mx.metal.is_available():
        return None
    rows, heads, width, dim = queries.shape
    selected = indices.shape[-1]
    backing = keys[0].shape[2]
    if (
        (heads, width, dim) != (16, 1, 256)
        or not 1 <= rows <= 8
        or not 1 <= selected <= 2056
        or keys[0].shape != (1, 2, backing, 64)
        or values[0].shape != keys[0].shape
        or scale != 0.0625
        or queries.dtype not in (mx.bfloat16, mx.float16)
        or any(part.dtype != queries.dtype for part in (*keys[1:], *values[1:]))
    ):
        return None
    tile = 64
    splits = (selected + tile - 1) // tile
    partial, stats = _shared_kv_kernel()(
        inputs=[queries, *keys, *values, indices, valid],
        template=[
            ("T", queries.dtype),
            ("N", backing),
            ("S", selected),
            ("P", splits),
            ("C", tile),
        ],
        grid=(256, splits, rows * 2),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows * heads, splits, dim), (rows * heads, splits, 2)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return _merge_kernel()(
        inputs=[partial, stats],
        template=[("P", splits), ("T", queries.dtype)],
        grid=(dim, rows * heads, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[queries.dtype],
    )[0]
