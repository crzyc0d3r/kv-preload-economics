"""KV-cache size arithmetic.

For a standard multi-head / grouped-query attention model every layer stores
one key and one value vector per KV head per token::

    bytes_per_token = layers * 2 * kv_heads * head_dim * dtype_bytes

Multi-head latent attention (MLA, as in DeepSeek-V2/V3) stores a single
compressed latent per token per layer (plus a small rotary part) instead of
per-head keys and values::

    bytes_per_token = layers * (latent_dim + rope_dim) * dtype_bytes
"""
from __future__ import annotations

from dataclasses import dataclass

from .tables import format_table, human_bytes

GIB = 1024**3
DEFAULT_CONTEXTS = (4096, 16384, 65536, 131072)


@dataclass(frozen=True)
class ModelSpec:
    """The handful of architecture numbers that determine cache size and FLOPs."""

    key: str
    name: str
    params_b: float  # parameters used per forward pass, in billions (active params for MoE)
    layers: int
    hidden_dim: int  # attention width (query heads * head_dim), for attention FLOPs
    kv_heads: int
    head_dim: int
    dtype_bytes: int = 2  # BF16/FP16
    mla_latent_dim: int | None = None
    mla_rope_dim: int = 0

    @property
    def weights_bytes(self) -> float:
        """Bytes streamed from memory for one decode step (weights only)."""
        return self.params_b * 1e9 * self.dtype_bytes

    @property
    def kv_bytes_per_token(self) -> int:
        """KV cache bytes stored per token across all layers."""
        if self.mla_latent_dim is not None:
            per_layer = (self.mla_latent_dim + self.mla_rope_dim) * self.dtype_bytes
        else:
            per_layer = 2 * self.kv_heads * self.head_dim * self.dtype_bytes
        return self.layers * per_layer


MODELS: dict[str, ModelSpec] = {
    "llama3-8b": ModelSpec("llama3-8b", "Llama-3-8B-style (GQA, 8 KV heads)", 8.0, 32, 4096, 8, 128),
    "llama3-70b": ModelSpec("llama3-70b", "Llama-3-70B-style (GQA, 8 KV heads)", 70.6, 80, 8192, 8, 128),
    "mha-7b": ModelSpec("mha-7b", "Llama-2-7B-style (MHA, 32 KV heads)", 6.7, 32, 4096, 32, 128),
    "deepseek-mla": ModelSpec(
        "deepseek-mla",
        "DeepSeek-V3-style MLA (latent 512 + 64 rope, 37B active)",
        37.0,
        61,
        7168,
        128,
        128,
        mla_latent_dim=512,
        mla_rope_dim=64,
    ),
}


def kv_bytes(spec: ModelSpec, tokens: int) -> int:
    """Total KV cache bytes for ``tokens`` of context."""
    return spec.kv_bytes_per_token * tokens


def kv_gib(spec: ModelSpec, tokens: int) -> float:
    """Total KV cache size in GiB."""
    return kv_bytes(spec, tokens) / GIB


def kv_table(models: list[ModelSpec] | None = None, contexts: tuple[int, ...] = DEFAULT_CONTEXTS) -> str:
    """Bytes per token and GiB at each context length, one row per model."""
    rows = []
    for spec in models or list(MODELS.values()):
        rows.append([spec.name, human_bytes(spec.kv_bytes_per_token)] + [kv_gib(spec, t) for t in contexts])
    headers = ["model", "KV/token"] + [f"{t // 1024}K ctx (GiB)" for t in contexts]
    return format_table(headers, rows, title="KV cache size (BF16)")
