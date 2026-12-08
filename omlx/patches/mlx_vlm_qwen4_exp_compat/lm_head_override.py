"""Exact checkpoint rows for the Qwen4 language projection."""

from pathlib import Path

import mlx.core as mx

SIDECAR_NAME = "lm_head_overrides.safetensors"


@mx.compile
def _apply_override(hidden, logits, ids, weights):
    values = (hidden.astype(mx.float32) @ weights.T).astype(logits.dtype)
    indices = ids.reshape((1,) * (logits.ndim - 1) + (-1,))
    return mx.put_along_axis(logits, indices, values, axis=-1)


class LMHeadOverride:
    def __init__(self, tensors, *, hidden_size: int, vocab_size: int):
        weight_key = "weights" if "weights" in tensors else "lm_head.weight"
        if set(tensors) != {"token_ids", weight_key}:
            raise ValueError(f"{SIDECAR_NAME} must contain token_ids and weights")
        ids, weights = tensors["token_ids"], tensors[weight_key]
        if ids.ndim != 1 or ids.size == 0 or ids.dtype not in (
            mx.int32, mx.int64, mx.uint32, mx.uint64,
        ):
            raise ValueError("Override token_ids must be a nonempty integer vector")
        if weights.dtype != mx.bfloat16 or weights.shape != (ids.size, hidden_size):
            raise ValueError("Override weights must be BF16 [token_ids, hidden_size]")
        host_ids = ids.tolist()
        if len(set(host_ids)) != len(host_ids) or not all(
            0 <= token < vocab_size for token in host_ids
        ):
            raise ValueError("Override token_ids must be unique and inside the vocabulary")
        self._ids = ids.astype(mx.int32)
        self._weights = mx.contiguous(weights.astype(mx.float32))
        mx.eval(self._ids, self._weights)

    @classmethod
    def load(cls, checkpoint: Path, *, hidden_size: int, vocab_size: int):
        path = checkpoint / SIDECAR_NAME
        if not path.is_file():
            return None
        return cls(mx.load(str(path)), hidden_size=hidden_size, vocab_size=vocab_size)

    def apply(self, hidden: mx.array, logits: mx.array) -> mx.array:
        if hidden.shape[:-1] != logits.shape[:-1]:
            raise ValueError("Override hidden and logits must have equal leading shapes")
        return _apply_override(hidden, logits, self._ids, self._weights)
