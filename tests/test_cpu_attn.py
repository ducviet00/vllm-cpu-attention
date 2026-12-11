import torch
import vllm_cpu_attn


def _ref_paged_attn(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    query_lens: list[int],
    kv_lens: list[int],
    block_tables: torch.Tensor,
    scale: float,
    causal: bool = True,
    sliding_window: int = -1,
    softcap: float = 0.0,
) -> torch.Tensor:
    _, block_size, num_kv_heads, head_size = key_cache.shape
    outputs = []
    start_idx = 0
    for i, (q_len, kv_len) in enumerate(zip(query_lens, kv_lens)):
        q = query[start_idx : start_idx + q_len].float() * scale
        num_kv_blocks = (kv_len + block_size - 1) // block_size
        block_indices = block_tables[i, :num_kv_blocks]
        k = key_cache[block_indices].view(-1, num_kv_heads, head_size)[:kv_len].float()
        v = value_cache[block_indices].view(-1, num_kv_heads, head_size)[:kv_len].float()
        if q.shape[1] != k.shape[1]:
            k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
            v = v.repeat_interleave(q.shape[1] // v.shape[1], dim=1)
        attn = torch.einsum("qhd,khd->hqk", q, k)
        if softcap > 0:
            attn = softcap * torch.tanh(attn / softcap)
        mask = torch.zeros(q_len, kv_len, dtype=torch.bool)
        if causal:
            mask |= torch.triu(torch.ones(q_len, kv_len, dtype=torch.bool), diagonal=kv_len - q_len + 1)
            if sliding_window > 0:
                mask |= ~torch.triu(
                    torch.ones(q_len, kv_len, dtype=torch.bool),
                    diagonal=kv_len - (q_len + sliding_window) + 1,
                )
        attn.masked_fill_(mask, float("-inf"))
        attn = torch.softmax(attn, dim=-1)
        out = torch.einsum("hqk,khd->qhd", attn, v).to(query.dtype)
        outputs.append(out)
        start_idx += q_len
    return torch.cat(outputs, dim=0)


def test_paged_attention():
    torch.manual_seed(42)
    q_lens = [1, 5, 16]
    kv_lens = [37, 5, 64]
    num_seqs = len(q_lens)
    num_heads = 8
    num_kv_heads = 2
    block_size = 32

    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for head_dim in (80, 128):
            isa = vllm_cpu_attn.get_isa(dtype, block_size, head_dim)
            scale = head_dim**-0.5

            block_nums = [(kv_len + block_size - 1) // block_size for kv_len in kv_lens]
            max_blocks = max(block_nums)
            total_blocks = sum(block_nums)

            block_table = torch.zeros((num_seqs, max_blocks), dtype=torch.int32)
            slot_list = []
            cur_block = 0
            for i, (kv_len, n_blk) in enumerate(zip(kv_lens, block_nums)):
                block_table[i, :n_blk] = torch.arange(cur_block, cur_block + n_blk, dtype=torch.int32)
                slot_list.append(
                    torch.arange(cur_block * block_size, cur_block * block_size + kv_len, dtype=torch.int64)
                )
                cur_block += n_blk
            slot_mapping = torch.cat(slot_list)

            total_q = sum(q_lens)
            total_kv = sum(kv_lens)
            query = torch.randn(total_q, num_heads, head_dim, dtype=dtype)
            key = torch.randn(total_kv, num_kv_heads, head_dim, dtype=dtype)
            value = torch.randn(total_kv, num_kv_heads, head_dim, dtype=dtype)

            ref_k_cache = torch.zeros(total_blocks, block_size, num_kv_heads, head_dim, dtype=dtype)
            ref_v_cache = torch.zeros(total_blocks, block_size, num_kv_heads, head_dim, dtype=dtype)
            ref_k_cache.view(-1, num_kv_heads, head_dim)[slot_mapping] = key
            ref_v_cache.view(-1, num_kv_heads, head_dim)[slot_mapping] = value

            key_cache = torch.zeros(total_blocks, num_kv_heads, block_size, head_dim, dtype=dtype)
            value_cache = torch.zeros(total_blocks, num_kv_heads, block_size, head_dim, dtype=dtype)
            vllm_cpu_attn.reshape_and_cache(key, value, key_cache, value_cache, slot_mapping, isa=isa)

            query_start_loc = torch.tensor([0, 1, 6, 22], dtype=torch.int32)
            seq_lens = torch.tensor(kv_lens, dtype=torch.int32)

            out = torch.empty_like(query)
            vllm_cpu_attn.attention_with_kv_cache(
                query=query,
                key_cache=key_cache,
                value_cache=value_cache,
                output=out,
                query_start_loc=query_start_loc,
                seq_lens=seq_lens,
                scale=scale,
                causal=True,
                block_table=block_table,
            )

            ref_out = _ref_paged_attn(query, ref_k_cache, ref_v_cache, q_lens, kv_lens, block_table, scale)
            torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=1e-2)

    assert hasattr(torch.ops._C, "cpu_attention_with_kv_cache")
    assert hasattr(torch.ops._C, "cpu_attn_reshape_and_cache")
    assert hasattr(torch.ops._C, "get_scheduler_metadata")


def test_compute_slot_mapping_and_mla():
    query_start_loc = torch.tensor([0, 2, 5], dtype=torch.int32)
    positions = torch.tensor([0, 1, 16, 17, 18], dtype=torch.int64)
    block_table = torch.tensor([[3, 4], [7, 8]], dtype=torch.int32)
    slot_mapping = torch.empty(5, dtype=torch.int64)
    vllm_cpu_attn.compute_slot_mapping(query_start_loc, positions, block_table, slot_mapping, block_size=16)
    expected = torch.tensor([3 * 16 + 0, 3 * 16 + 1, 8 * 16 + 0, 8 * 16 + 1, 8 * 16 + 2], dtype=torch.int64)
    assert torch.equal(slot_mapping, expected)

    num_seqs, num_heads, head_dim, v_head_dim, block_size = 2, 4, 576, 512, 16
    query = torch.randn(num_seqs, num_heads, head_dim, dtype=torch.float32)
    kv_cache = torch.randn(4, block_size, head_dim, dtype=torch.float32)
    block_tables = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    seq_lens = torch.tensor([20, 32], dtype=torch.int32)
    out = torch.empty(num_seqs, num_heads, v_head_dim, dtype=torch.float32)
    scale = head_dim**-0.5
    vllm_cpu_attn.mla_decode_kvcache(out, query, kv_cache, scale, block_tables, seq_lens)
    assert not torch.isnan(out).any()


def test_sampling():
    torch.manual_seed(0)
    logits = torch.randn(4, 1000, dtype=torch.float32)
    assert torch.equal(vllm_cpu_attn.greedy_argmax(logits), logits.argmax(-1))

    seeds = torch.arange(4, dtype=torch.int64)
    a = vllm_cpu_attn.fused_gumbel_argmax(logits, seeds)
    assert torch.equal(a, vllm_cpu_attn.fused_gumbel_argmax(logits, seeds))  # deterministic per seed
    assert ((a >= 0) & (a < 1000)).all()

    # temperature 0 rows are greedy, others sample
    idx_mapping = torch.arange(4, dtype=torch.int64)
    temperature = torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=torch.float32)
    positions = torch.zeros(4, dtype=torch.int64)
    out = vllm_cpu_attn.gumbel_sample(logits, idx_mapping, temperature, seeds, positions)
    assert torch.equal(out[:2], logits[:2].argmax(-1))
    assert ((out >= 0) & (out < 1000)).all()



if __name__ == "__main__":
    test_paged_attention()
    test_compute_slot_mapping_and_mla()
    test_sampling()
    print("All tests passed!")
