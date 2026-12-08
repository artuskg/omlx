"""Qwen4 vision compatibility bridge for the pinned mlx-vlm revision.

The ``VisionModel.__call__`` implementation below follows mlx-vlm commit
``1249c7d`` (PR #1982) and is used under mlx-vlm's MIT license:

Copyright © 2025 Prince Canuma

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from contextvars import ContextVar
from dataclasses import replace

import mlx.core as mx
import mlx.nn as nn

from ..qwen3_vl import VisionModel as Qwen3VLVisionModel

TEXT_ONLY_LOAD = ContextVar("qwen4_text_only_load", default=False)

_VISION_PREFIXES = (
    "vision_tower.",
    "model.vision_tower.",
    "model.language_model.visual.",
    "language_model.model.visual.",
    "model.visual.",
    "visual.",
)


def vision_weight_key(key):
    for prefix in _VISION_PREFIXES:
        if key.startswith(prefix):
            return "vision_tower." + key[len(prefix):]
    return key


class PaddedVisionLinear(nn.QuantizedLinear):
    """Expose the original input width while storing full affine groups."""

    def __init__(self, linear, group_size, bits, mode):
        out_features, self.logical_width = linear.weight.shape
        padded_width = (self.logical_width + group_size - 1) // group_size * group_size
        super().__init__(padded_width, out_features, "bias" in linear, group_size, bits, mode)
        padded = mx.pad(linear.weight, [(0, 0), (0, padded_width - self.logical_width)])
        self.weight, self.scales, self.biases = mx.quantize(padded, group_size, bits, mode=mode)
        if "bias" in linear:
            self.bias = linear.bias

    def __call__(self, x):
        if x.shape[-1] != self.logical_width:
            raise ValueError(f"Expected {self.logical_width} Vision features, got {x.shape[-1]}")
        padding = self.scales.shape[-1] * self.group_size - self.logical_width
        return super().__call__(mx.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, padding)]))


class VisionProjection(nn.Linear):
    def to_quantized(self, group_size=None, bits=None, mode="affine", quantize_input=False):
        if self.weight.shape[-1] == 4304 and group_size in (None, 64) and bits == 8 and mode == "affine":
            if quantize_input:
                raise ValueError("Padded affine Vision projection requires unquantized inputs")
            return PaddedVisionLinear(self, 64, bits, mode)
        return super().to_quantized(group_size, bits, mode=mode, quantize_input=quantize_input)


class VisionModel(Qwen3VLVisionModel):
    def __init__(self, config):
        if TEXT_ONLY_LOAD.get():
            # mlx-vlm constructs a separate VisionModel for its sanitize pass.
            nn.Module.__init__(self)
            self.config = config
            return
        # The pinned qwen3_vl tower predates the qwen4_exp type aliases; its
        # graph is otherwise the same published ViT used by Flash Next.
        super().__init__(replace(config, model_type="qwen3_5_moe_vision"))
        self.config = config
        self.model_type = config.model_type
        for block in self.blocks:
            original = block.mlp.linear_fc2
            out_features, in_features = original.weight.shape
            if in_features == 4304:
                projection = VisionProjection(in_features, out_features, bias="bias" in original)
                projection.update(original.parameters())
                block.mlp.linear_fc2 = projection

    def sanitize(self, weights):
        """Sanitize both the full checkpoint and a tower-only weight subset."""
        sanitized = {}
        patch_key = "vision_tower.patch_embed.proj.weight"
        for key, value in weights.items():
            # The full mlx-vlm loader also passes language weights through here.
            if "position_ids" in key:
                continue
            key = vision_weight_key(key)
            if key == patch_key:
                config = self.config
                out, channels = config.hidden_size, config.in_channels
                t = config.temporal_patch_size
                h = w = config.patch_size
                nchw = (out, channels, t, h, w)
                if value.shape == (out, channels * t * h * w):
                    value = value.reshape(nchw).transpose(0, 2, 3, 4, 1)
                elif value.shape == nchw and value.shape != (out, t, h, w, channels):
                    value = value.transpose(0, 2, 3, 4, 1)
            sanitized[key] = value
        return sanitized

    def encode(self, pixel_values, grid_thw):
        """Materialize all tower outputs before the caller can release it."""
        if not isinstance(pixel_values, mx.array):
            pixel_values = mx.array(pixel_values)
        features, deepstack = self(
            pixel_values.astype(self.patch_embed.proj.weight.dtype),
            grid_thw,
        )
        mx.eval(features, deepstack)
        return features

    def __call__(
        self,
        hidden_states: mx.array,
        grid_thw: mx.array,
        **kwargs,
    ) -> mx.array:
        """Run the shared Qwen ViT with MLX-safe temporal repeat counts.

        oMLX currently pins mlx-vlm before upstream #1982.  That revision
        passes a scalar ``mx.array`` as ``mx.repeat(..., repeats=...)``, which
        newer MLX releases reject.  Qwen4-Exp inherits that tower for both
        images and videos, so keep the upstream computation verbatim while
        scalarizing only the temporal repeat count.  This is the same fix
        shipped by mlx-vlm commit 1249c7d.
        """
        del kwargs

        hidden_states = self.patch_embed(hidden_states)
        pos_embeds = self.fast_pos_embed_interpolate(grid_thw)
        hidden_states = hidden_states + pos_embeds
        rotary_pos_emb = self.rot_pos_emb(grid_thw)

        seq_len = hidden_states.shape[0]
        hidden_states = hidden_states.reshape(seq_len, -1)
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)

        cu_seqlens = []
        for i in range(grid_thw.shape[0]):
            spatial_seq_len = grid_thw[i, 1] * grid_thw[i, 2]
            temporal_patches = int(grid_thw[i, 0])
            cu_seqlens.append(mx.repeat(spatial_seq_len, temporal_patches))

        cu_seqlens = mx.concatenate(cu_seqlens)
        cu_seqlens = mx.cumsum(cu_seqlens.astype(mx.int32), axis=0)
        cu_seqlens = mx.pad(
            cu_seqlens,
            (1, 0),
            mode="constant",
            constant_values=0,
        )

        deepstack_feature_lists = []
        for layer_num, block in enumerate(self.blocks):
            hidden_states = block(
                hidden_states,
                cu_seqlens=cu_seqlens,
                rotary_pos_emb=rotary_pos_emb,
            )
            if layer_num in self.deepstack_visual_indexes:
                deepstack_feature = self.deepstack_merger_list[
                    self.deepstack_visual_indexes.index(layer_num)
                ](hidden_states)
                deepstack_feature_lists.append(deepstack_feature)

        hidden_states = self.merger(hidden_states)
        return hidden_states, deepstack_feature_lists
