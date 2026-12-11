from __future__ import annotations

import functools
import platform
import torch

from vllm_cpu_attn import _C

if hasattr(torch.cpu, "_is_amx_tile_supported") and torch.cpu._is_amx_tile_supported():
    torch.cpu._init_amx()


def has_isa(isa: str) -> bool:
    return _C.cpu_attn_has_isa(isa)


def has_amx_fp8() -> bool:
    return _C.cpu_has_amx_fp8()


@functools.lru_cache(maxsize=1)
def _riscv_supports_rvv() -> bool:
    if _C.cpu_attn_has_isa("rvv"):
        return True
    try:
        with open("/proc/cpuinfo") as f:
            cpuinfo = f.read()
    except OSError:
        return False
    return any(f"zvl{n}b" in cpuinfo for n in (128, 256))


def get_isa(
    dtype: torch.dtype = torch.bfloat16,
    block_size: int = 32,
    head_size: int | None = None,
    kv_cache_dtype: str | None = None,
) -> str:
    """Select the optimal CPU attention ISA for the current hardware and parameters."""
    fp8_kv = kv_cache_dtype in ("fp8", "fp8_e4m3", "fp8_e5m2")
    if head_size is not None and head_size % 32 != 0 and head_size % 16 == 0:
        if fp8_kv:
            raise NotImplementedError("FP8 KV cache requires head_size divisible by 32 on CPU.")
        return "vec16"

    machine = platform.machine().lower()
    supports_amx = hasattr(torch.cpu, "_is_amx_tile_supported") and torch.cpu._is_amx_tile_supported()
    supports_avx512 = hasattr(torch.cpu, "_is_avx512_supported") and torch.cpu._is_avx512_supported()

    if fp8_kv and not supports_amx and not supports_avx512:
        raise NotImplementedError("FP8 KV cache on CPU requires x86 with AVX-512 or AMX.")

    if supports_amx and dtype == torch.bfloat16 and block_size % 32 == 0:
        if fp8_kv and _C.cpu_attn_has_isa("amx_fp8"):
            return "amx_fp8"
        return "amx"
    if machine in ("aarch64", "arm64"):
        return "neon"
    if block_size % 32 == 0:
        if machine.startswith("riscv") and _riscv_supports_rvv():
            return "rvv"
        if machine.startswith("s390"):
            return "vxe"
        if machine.startswith(("ppc", "power")):
            return "vsx"
        return "vec"
    return "vec16"


def get_scheduler_metadata(
    num_reqs: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    seq_lens: torch.Tensor,
    dtype: torch.dtype,
    query_start_loc: torch.Tensor,
    causal: bool = True,
    sliding_window_size: int = -1,
    isa: str | None = None,
    enable_kv_split: bool = True,
    dynamic_causal: torch.Tensor | None = None,
    kv_cache_dtype: str = "auto",
    block_size: int = 32,
) -> torch.Tensor:
    if isa is None:
        isa = get_isa(dtype, block_size, head_dim, kv_cache_dtype)
    return _C.get_scheduler_metadata(
        num_reqs,
        num_heads,
        num_kv_heads,
        head_dim,
        seq_lens,
        dtype,
        query_start_loc,
        causal,
        sliding_window_size,
        isa,
        enable_kv_split,
        dynamic_causal,
        kv_cache_dtype,
    )


def reshape_and_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    isa: str | None = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    kv_cache_dtype: str = "auto",
) -> None:
    if isa is None:
        isa = get_isa(key.dtype, key_cache.size(2), key.size(2), kv_cache_dtype)
    _C.cpu_attn_reshape_and_cache(
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        isa,
        k_scale,
        v_scale,
        kv_cache_dtype,
    )


def attention_with_kv_cache(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    output: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float | None = None,
    causal: bool = True,
    alibi_slopes: torch.Tensor | None = None,
    sliding_window: int = -1,
    block_table: torch.Tensor | None = None,
    softcap: float = 0.0,
    scheduler_metadata: torch.Tensor | None = None,
    s_aux: torch.Tensor | None = None,
    dynamic_causal: torch.Tensor | None = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    kv_cache_dtype: str = "auto",
) -> torch.Tensor:
    if block_table is None:
        raise ValueError("block_table is required")
    if scale is None:
        scale = float(query.size(-1) ** -0.5)
    if scheduler_metadata is None:
        scheduler_metadata = get_scheduler_metadata(
            num_reqs=seq_lens.size(0),
            num_heads=query.size(1),
            num_kv_heads=key_cache.size(1),
            head_dim=query.size(2),
            seq_lens=seq_lens,
            dtype=query.dtype,
            query_start_loc=query_start_loc,
            causal=causal,
            sliding_window_size=sliding_window,
            dynamic_causal=dynamic_causal,
            kv_cache_dtype=kv_cache_dtype,
            block_size=key_cache.size(2),
        )
    if s_aux is not None and s_aux.dtype not in (torch.bfloat16, torch.float32):
        s_aux = s_aux.to(torch.float32)
    _C.cpu_attention_with_kv_cache(
        query,
        key_cache,
        value_cache,
        output,
        query_start_loc,
        seq_lens,
        scale,
        causal,
        alibi_slopes,
        sliding_window,
        block_table,
        softcap,
        scheduler_metadata,
        s_aux,
        dynamic_causal,
        k_scale,
        v_scale,
        kv_cache_dtype,
    )
    return output


def mla_decode_kvcache(
    out: torch.Tensor,
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    scale: float,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
) -> torch.Tensor:
    _C.mla_decode_kvcache(out, query, kv_cache, scale, block_tables, seq_lens)
    return out


def compute_slot_mapping(
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    _C.compute_slot_mapping_kernel_impl(
        query_start_loc, positions, block_table, slot_mapping, block_size
    )
    return slot_mapping


def greedy_argmax(logits: torch.Tensor) -> torch.Tensor:
    """Row-wise argmax of float32 [batch, vocab] logits. Returns int64 [batch]."""
    return _C.greedy_argmax(logits)


def fused_gumbel_argmax(logits: torch.Tensor, seeds: torch.Tensor) -> torch.Tensor:
    """Gumbel-max sample of float32 [batch, vocab] logits with int64 [batch] seeds."""
    return _C.fused_gumbel_argmax(logits, seeds)


def gumbel_sample(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
    apply_temperature: bool = True,
    is_drafting: bool = False,
    use_fp64: bool = False,
) -> torch.Tensor:
    """vLLM model-runner-v2 Gumbel sampler. Greedy for rows with temperature == 0."""
    return _C.gumbel_sample_cpu(
        logits,
        expanded_idx_mapping,
        temperature,
        seeds,
        positions,
        apply_temperature,
        is_drafting,
        use_fp64,
    )


__all__ = [
    "_C",
    "attention_with_kv_cache",
    "compute_slot_mapping",
    "fused_gumbel_argmax",
    "get_isa",
    "get_scheduler_metadata",
    "greedy_argmax",
    "gumbel_sample",
    "has_amx_fp8",
    "has_isa",
    "mla_decode_kvcache",
    "reshape_and_cache",
]
