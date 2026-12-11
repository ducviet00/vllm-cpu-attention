# vllm-cpu-attn

Standalone Python wrapper for vLLM's CPU Attention kernels ([`csrc/cpu`](https://github.com/vllm-project/vllm/tree/main/csrc/cpu)), linked directly against the upstream `vllm` git submodule (`third_party/vllm`) with `shallow = true` in [`.gitmodules`](.gitmodules) and zero copied kernel code.

## Prerequisites

- Linux or macOS (`x86_64` with AVX2 / AVX-512 / AMX, `aarch64` with NEON/BF16, `ppc64le` VSX, `s390x` VXE, or `riscv64` RVV)
- Python $\ge 3.12$, `torch`, `setuptools`, and `git`
- A C++20 compiler with OpenMP support (e.g., `g++ >= 12.3` on x86_64)

## Installation

### Direct install from GitHub

Ensure `torch` and `setuptools` are installed in your environment first, then install with `--no-build-isolation` (`uv` automatically initializes the `third_party/vllm` submodule):

```bash
uv pip install torch setuptools --index-url https://download.pytorch.org/whl/cpu
uv pip install --no-build-isolation git+https://github.com/ducviet00/vllm-cpu-attention.git
```

### Local development install (shallow + sparse checkout of `csrc/cpu` only)

```bash
git clone https://github.com/ducviet00/vllm-cpu-attention.git
cd vllm-cpu-attention
git submodule update --init --depth 1 --filter=blob:none
git -C third_party/vllm sparse-checkout set --no-cone '/csrc/cpu/'
uv sync
```

### Updating to a newer upstream vLLM commit

```bash
git -C third_party/vllm fetch --depth 1 --filter=blob:none origin main
git -C third_party/vllm checkout FETCH_HEAD
uv sync --reinstall-package vllm-cpu-attn
```

---

## Exposed Python APIs

### 1. `reshape_and_cache`

Packs contiguous `key` and `value` tensors into the ISA-specific head-major paged KV cache layout expected by `attention_with_kv_cache`.

```python
vllm_cpu_attn.reshape_and_cache(
    key: torch.Tensor,            # [num_tokens, num_kv_heads, head_dim], stride(-1) == 1
    value: torch.Tensor,          # [num_tokens, num_kv_heads, head_dim], stride(-1) == 1
    key_cache: torch.Tensor,      # [num_blocks, num_kv_heads, block_size, head_dim] (uint8 if FP8)
    value_cache: torch.Tensor,    # [num_blocks, num_kv_heads, block_size, head_dim] (uint8 if FP8)
    slot_mapping: torch.Tensor,   # [num_tokens], dtype=torch.int64 (flat slot index = block_id * block_size + offset)
    isa: str | None = None,       # Auto-detected via get_isa() when None
    k_scale: float = 1.0,         # Quantization scale for FP8 key cache
    v_scale: float = 1.0,         # Quantization scale for FP8 value cache
    kv_cache_dtype: str = "auto", # "auto", "fp8", "fp8_e4m3", or "fp8_e5m2"
) -> None
```

### 2. `get_scheduler_metadata`

Builds work-splitting scheduler metadata across OpenMP threads for a batch of sequences.

```python
vllm_cpu_attn.get_scheduler_metadata(
    num_reqs: int,                 # Number of sequences in the batch
    num_heads: int,                # Number of query heads
    num_kv_heads: int,             # Number of key/value heads (MHA/GQA/MQA)
    head_dim: int,                 # Head dimension (32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 512)
    seq_lens: torch.Tensor,        # [num_reqs], dtype=torch.int32 (total KV length per sequence)
    dtype: torch.dtype,            # Query dtype: torch.bfloat16, torch.float16, or torch.float32
    query_start_loc: torch.Tensor, # [num_reqs + 1], dtype=torch.int32 (cumulative query token offsets, starting with 0)
    causal: bool = True,           # Causal masking
    sliding_window_size: int = -1, # Sliding window size (-1 for full attention)
    isa: str | None = None,        # Auto-detected via get_isa() when None
    enable_kv_split: bool = True,  # Enable KV-splitting across threads for decode/long-KV
    dynamic_causal: torch.Tensor | None = None, # Optional [num_reqs] int32 per-request causal flag
    kv_cache_dtype: str = "auto",  # "auto", "fp8", "fp8_e4m3", or "fp8_e5m2"
    block_size: int = 32,          # KV cache block size (multiple of 32 for AMX/VEC, 16 for VEC16)
) -> torch.Tensor
```

### 3. `attention_with_kv_cache`

Executes paged prefill, decode, or mixed prefill+decode attention reading from `key_cache` and `value_cache`.

```python
vllm_cpu_attn.attention_with_kv_cache(
    query: torch.Tensor,           # [num_tokens, num_heads, head_dim], stride(-1) == 1
    key_cache: torch.Tensor,       # [num_blocks, num_kv_heads, block_size, head_dim]
    value_cache: torch.Tensor,     # [num_blocks, num_kv_heads, block_size, head_dim]
    output: torch.Tensor,          # [num_tokens, num_heads, head_dim] (written in-place and returned)
    query_start_loc: torch.Tensor, # [num_reqs + 1], dtype=torch.int32
    seq_lens: torch.Tensor,        # [num_reqs], dtype=torch.int32
    scale: float | None = None,    # Softmax scale (defaults to head_dim ** -0.5)
    causal: bool = True,
    alibi_slopes: torch.Tensor | None = None, # Optional [num_heads], dtype=torch.float32
    sliding_window: int = -1,      # -1 disables sliding window
    block_table: torch.Tensor = ..., # [num_reqs, max_blocks_per_seq], dtype=torch.int32
    softcap: float = 0.0,          # Logits softcap (0.0 disables)
    scheduler_metadata: torch.Tensor | None = None, # Computed automatically if None
    s_aux: torch.Tensor | None = None, # Optional attention sinks [num_heads] (bfloat16 or float32)
    dynamic_causal: torch.Tensor | None = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    kv_cache_dtype: str = "auto",
) -> torch.Tensor
```

### 4. `compute_slot_mapping`

Computes flat KV cache slot indices (`block_id * block_size + block_offset`) in parallel for each token from request positions and `block_table`.

```python
vllm_cpu_attn.compute_slot_mapping(
    query_start_loc: torch.Tensor, # [num_reqs + 1], dtype=torch.int32
    positions: torch.Tensor,       # [num_tokens], dtype=torch.int64
    block_table: torch.Tensor,     # [num_reqs, max_blocks_per_seq], dtype=torch.int32
    slot_mapping: torch.Tensor,    # [num_tokens], dtype=torch.int64 (written in-place and returned)
    block_size: int,
) -> torch.Tensor
```

### 5. `mla_decode_kvcache`

Multi-head Latent Attention (MLA) CPU decode kernel (`head_dim=576`, `v_head_dim=512`, `block_size=16`).

```python
vllm_cpu_attn.mla_decode_kvcache(
    out: torch.Tensor,          # [num_seqs, num_heads, 512] (written in-place and returned)
    query: torch.Tensor,        # [num_seqs, num_heads, 576]
    kv_cache: torch.Tensor,     # [num_blocks, 16, 576]
    scale: float,
    block_tables: torch.Tensor, # [num_seqs, max_blocks_per_seq], dtype=torch.int32
    seq_lens: torch.Tensor,     # [num_seqs], dtype=torch.int32
) -> torch.Tensor
```

### 6. Sampling

Logits are `float32 [batch, vocab]`, but `gumbel_sample` also accepts bf16 and fp16. Each function returns `int64 [batch]` token ids.

```python
vllm_cpu_attn.greedy_argmax(logits) -> torch.Tensor
vllm_cpu_attn.fused_gumbel_argmax(logits, seeds) -> torch.Tensor  # seeds: int64 [batch]
vllm_cpu_attn.gumbel_sample(
    logits: torch.Tensor,               # float32/bf16/fp16 [num_tokens, vocab], stride(1) == 1
    expanded_idx_mapping: torch.Tensor, # int64 [num_tokens], token -> request index
    temperature: torch.Tensor,          # float32 [num_reqs], 0.0 means greedy
    seeds: torch.Tensor,                # int64 [num_reqs]
    positions: torch.Tensor,            # int64 [num_tokens]
    apply_temperature: bool = True,
    is_drafting: bool = False,
    use_fp64: bool = False,
) -> torch.Tensor
```

### 7. ISA Helpers

- `vllm_cpu_attn.get_isa(dtype=torch.bfloat16, block_size=32, head_size=None, kv_cache_dtype=None) -> str`: Returns the best supported ISA string (`"amx"`, `"amx_fp8"`, `"vec"`, `"vec16"`, `"neon"`, `"rvv"`, `"vsx"`, or `"vxe"`).
- `vllm_cpu_attn.has_isa(isa: str) -> bool`: Checks whether the binary/CPU supports a given ISA (`"amx_fp8"`, `"rvv"`).
- `vllm_cpu_attn.has_amx_fp8() -> bool`: Runtime CPUID check for Intel AMX-FP8.

---

## Concrete Usage Example

```python
import torch
import vllm_cpu_attn

# Batch of 2 sequences:
# - Sequence 0: decode (1 query token, 35 total KV tokens -> 2 blocks of size 32)
# - Sequence 1: prefill (8 query tokens, 8 total KV tokens -> 1 block of size 32)
q_lens = [1, 8]
kv_lens = [35, 8]
num_heads, num_kv_heads, head_dim = 8, 2, 128
block_size, total_blocks = 32, 4
dtype = torch.bfloat16

query_start_loc = torch.tensor([0, 1, 9], dtype=torch.int32)
seq_lens = torch.tensor(kv_lens, dtype=torch.int32)

# Block table mapping each sequence to physical block IDs
block_table = torch.tensor([
    [0, 1],  # Sequence 0 uses blocks 0 and 1
    [2, 0],  # Sequence 1 uses block 2
], dtype=torch.int32)

# Allocate paged KV cache: [num_blocks, num_kv_heads, block_size, head_dim]
key_cache = torch.zeros(total_blocks, num_kv_heads, block_size, head_dim, dtype=dtype)
value_cache = torch.zeros(total_blocks, num_kv_heads, block_size, head_dim, dtype=dtype)

# Populate all KV tokens into the cache (35 tokens for seq 0, 8 tokens for seq 1)
total_kv_tokens = sum(kv_lens)
all_k = torch.randn(total_kv_tokens, num_kv_heads, head_dim, dtype=dtype)
all_v = torch.randn(total_kv_tokens, num_kv_heads, head_dim, dtype=dtype)
slot_mapping = torch.cat([
    torch.arange(0, 35, dtype=torch.int64),                  # blocks 0..1
    torch.arange(2 * block_size, 2 * block_size + 8, dtype=torch.int64),  # block 2
])

vllm_cpu_attn.reshape_and_cache(
    key=all_k,
    value=all_v,
    key_cache=key_cache,
    value_cache=value_cache,
    slot_mapping=slot_mapping,
)

# Run attention for the 1 + 8 = 9 query tokens
query = torch.randn(sum(q_lens), num_heads, head_dim, dtype=dtype)
output = torch.empty_like(query)

metadata = vllm_cpu_attn.get_scheduler_metadata(
    num_reqs=len(q_lens),
    num_heads=num_heads,
    num_kv_heads=num_kv_heads,
    head_dim=head_dim,
    seq_lens=seq_lens,
    dtype=dtype,
    query_start_loc=query_start_loc,
    causal=True,
)

vllm_cpu_attn.attention_with_kv_cache(
    query=query,
    key_cache=key_cache,
    value_cache=value_cache,
    output=output,
    query_start_loc=query_start_loc,
    seq_lens=seq_lens,
    block_table=block_table,
    scheduler_metadata=metadata,
)
print("Output shape:", output.shape)  # torch.Size([9, 8, 128])
```

## Running Tests

```bash
uv run python tests/test_cpu_attn.py
```
