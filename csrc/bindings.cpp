#include <optional>
#include <string>
#include <torch/extension.h>
#include <torch/library.h>

bool cpu_attn_has_isa(const std::string& isa);
bool cpu_has_amx_fp8();

torch::Tensor get_scheduler_metadata(
    const int64_t num_req, const int64_t num_heads_q,
    const int64_t num_heads_kv, const int64_t head_dim,
    const torch::Tensor& seq_lens, at::ScalarType dtype,
    const torch::Tensor& query_start_loc, const bool causal,
    const int64_t window_size, const std::string& isa_hint,
    const bool enable_kv_split,
    const std::optional<torch::Tensor>& dynamic_causal,
    const std::string& kv_cache_dtype);

void cpu_attn_reshape_and_cache(
    const torch::Tensor& key, const torch::Tensor& value,
    torch::Tensor& key_cache, torch::Tensor& value_cache,
    const torch::Tensor& slot_mapping, const std::string& isa,
    const double k_scale, const double v_scale,
    const std::string& kv_cache_dtype);

void cpu_attention_with_kv_cache(
    const torch::Tensor& query, const torch::Tensor& key_cache,
    const torch::Tensor& value_cache, torch::Tensor& output,
    const torch::Tensor& query_start_loc, const torch::Tensor& seq_lens,
    const double scale, const bool causal,
    const std::optional<torch::Tensor>& alibi_slopes,
    const int64_t sliding_window, const torch::Tensor& block_table,
    const double softcap, const torch::Tensor& scheduler_metadata,
    const std::optional<torch::Tensor>& s_aux,
    const std::optional<torch::Tensor>& dynamic_causal,
    const double k_scale, const double v_scale,
    const std::string& kv_cache_dtype);

void mla_decode_kvcache(
    torch::Tensor& out, torch::Tensor& query, torch::Tensor& kv_cache,
    double scale, torch::Tensor& block_tables, torch::Tensor& seq_lens);

void compute_slot_mapping_kernel_impl(
    const torch::Tensor query_start_loc, const torch::Tensor positions,
    const torch::Tensor block_table, torch::Tensor slot_mapping,
    const int64_t block_size);

torch::Tensor greedy_argmax(const torch::Tensor& logits);
torch::Tensor fused_gumbel_argmax(const torch::Tensor& logits,
                                  const torch::Tensor& seeds);
torch::Tensor gumbel_sample_cpu(const torch::Tensor& logits,
                                const torch::Tensor& expanded_idx_mapping,
                                const torch::Tensor& temperature,
                                const torch::Tensor& seeds,
                                const torch::Tensor& positions,
                                bool apply_temperature, bool is_drafting,
                                bool use_fp64);


TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ops.def("cpu_has_amx_fp8() -> bool", &cpu_has_amx_fp8);
  ops.def("cpu_attn_has_isa(str isa) -> bool", &cpu_attn_has_isa);
  ops.def(
      "get_scheduler_metadata(int num_req, int num_heads_q, int num_heads_kv, "
      "int head_dim, Tensor seq_lens, ScalarType dtype, Tensor "
      "query_start_loc, bool casual, int window_size, str isa_hint, bool "
      "enable_kv_split, Tensor? dynamic_causal, "
      "str kv_cache_dtype=\"auto\") -> Tensor",
      &get_scheduler_metadata);
  ops.def(
      "cpu_attn_reshape_and_cache(Tensor key, Tensor value, Tensor(a2!) "
      "key_cache, Tensor(a3!) value_cache, Tensor slot_mapping, str isa, "
      "float k_scale=1.0, float v_scale=1.0, str kv_cache_dtype=\"auto\") -> "
      "()",
      &cpu_attn_reshape_and_cache);
  ops.def(
      "cpu_attention_with_kv_cache(Tensor query, Tensor key_cache, Tensor "
      "value_cache, Tensor(a3!) output, Tensor query_start_loc, Tensor "
      "seq_lens, float scale, bool causal, Tensor? alibi_slopes, SymInt "
      "sliding_window_size, Tensor block_table, "
      "float softcap, Tensor scheduler_metadata, Tensor? s_aux, Tensor? "
      "dynamic_causal, "
      "float k_scale=1.0, float v_scale=1.0, str kv_cache_dtype=\"auto\") -> "
      "()",
      &cpu_attention_with_kv_cache);
  ops.def(
      "mla_decode_kvcache("
      "   Tensor! out, Tensor query, Tensor kv_cache,"
      "   float scale, Tensor block_tables, Tensor seq_lens) -> ()");
  ops.impl("mla_decode_kvcache", torch::kCPU, &mla_decode_kvcache);
  ops.def(
      "compute_slot_mapping_kernel_impl(Tensor query_start_loc, Tensor "
      "positions, Tensor block_table, Tensor(a3!) slot_mapping, SymInt "
      "block_size) -> ()",
      &compute_slot_mapping_kernel_impl);
  ops.def("greedy_argmax(Tensor logits) -> Tensor", &greedy_argmax);
  ops.def("fused_gumbel_argmax(Tensor logits, Tensor seeds) -> Tensor",
          &fused_gumbel_argmax);
  ops.def(
      "gumbel_sample_cpu(Tensor logits, Tensor expanded_idx_mapping, "
      "Tensor temperature, Tensor seeds, Tensor positions, "
      "bool apply_temperature, bool is_drafting, bool use_fp64) -> Tensor",
      &gumbel_sample_cpu);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "vLLM CPU Attention kernels";
  m.def("cpu_has_amx_fp8", &cpu_has_amx_fp8);
  m.def("cpu_attn_has_isa", &cpu_attn_has_isa, py::arg("isa"));
  m.def("get_scheduler_metadata", &get_scheduler_metadata,
        py::arg("num_req"), py::arg("num_heads_q"), py::arg("num_heads_kv"),
        py::arg("head_dim"), py::arg("seq_lens"), py::arg("dtype"),
        py::arg("query_start_loc"), py::arg("causal"), py::arg("window_size"),
        py::arg("isa_hint"), py::arg("enable_kv_split"),
        py::arg("dynamic_causal") = std::nullopt,
        py::arg("kv_cache_dtype") = "auto");
  m.def("cpu_attn_reshape_and_cache", &cpu_attn_reshape_and_cache,
        py::arg("key"), py::arg("value"), py::arg("key_cache"),
        py::arg("value_cache"), py::arg("slot_mapping"), py::arg("isa"),
        py::arg("k_scale") = 1.0, py::arg("v_scale") = 1.0,
        py::arg("kv_cache_dtype") = "auto");
  m.def("cpu_attention_with_kv_cache", &cpu_attention_with_kv_cache,
        py::arg("query"), py::arg("key_cache"), py::arg("value_cache"),
        py::arg("output"), py::arg("query_start_loc"), py::arg("seq_lens"),
        py::arg("scale"), py::arg("causal"), py::arg("alibi_slopes"),
        py::arg("sliding_window"), py::arg("block_table"), py::arg("softcap"),
        py::arg("scheduler_metadata"), py::arg("s_aux"),
        py::arg("dynamic_causal") = std::nullopt,
        py::arg("k_scale") = 1.0, py::arg("v_scale") = 1.0,
        py::arg("kv_cache_dtype") = "auto");
  m.def("mla_decode_kvcache", &mla_decode_kvcache,
        py::arg("out"), py::arg("query"), py::arg("kv_cache"),
        py::arg("scale"), py::arg("block_tables"), py::arg("seq_lens"));
  m.def("compute_slot_mapping_kernel_impl", &compute_slot_mapping_kernel_impl,
        py::arg("query_start_loc"), py::arg("positions"),
        py::arg("block_table"), py::arg("slot_mapping"), py::arg("block_size"));
  m.def("greedy_argmax", &greedy_argmax, py::arg("logits"));
  m.def("fused_gumbel_argmax", &fused_gumbel_argmax, py::arg("logits"),
        py::arg("seeds"));
  m.def("gumbel_sample_cpu", &gumbel_sample_cpu, py::arg("logits"),
        py::arg("expanded_idx_mapping"), py::arg("temperature"),
        py::arg("seeds"), py::arg("positions"), py::arg("apply_temperature"),
        py::arg("is_drafting"), py::arg("use_fp64"));
}
