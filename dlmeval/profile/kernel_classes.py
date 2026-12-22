"""GPU kernel classes for the decomposition, matched in order on the kernel's demangled name (CUDA) or
the encoder / kernel label (Metal). Unmatched names fall into "other"; analyze lists the largest
ones so this table can be refined."""

from __future__ import annotations

import re

CLASSES: list[tuple[str, re.Pattern]] = [
    # TorchInductor's own kernels. Their names list every op they fuse
    # (triton_red_fused__to_copy_..._rsqrt is an RMSNorm, triton_poi_fused__scaled_dot_product_..._sin_... a
    # RoPE/cat prologue), so the name-based rules below would misfile them. Pointwise / reduction /
    # persistent-reduction kernels are elementwise; template kernels (max-autotune) with a matmul are GEMMs.
    # GEMMs and SDPA stay extern (cuBLAS, flash / efficient attention) and keep their own names.
    ("gemm", re.compile(r"^triton_tem_\w*(mm|bmm|addmm|conv)")),
    ("elementwise", re.compile(r"^triton_(poi|red|per|tem)_")),
    ("attention", re.compile(r"flash|fmha|_attn|attention|sdpa|scaled_dot_product|mem_eff|efficient_attention"
                              r"|batch_(sequence_)?(prefill|decode)\w*_kv", re.I)),  # + TVM llm kernels
    # TVM-generated matmul / softmax kernels (e.g. fused_matmul_multiply8_add3_kernel = QK^T*scale+bias,
    # softmax_kernel, fused_matmul1_cast5_kernel = PV). On CUDA the dlm_cuda pipeline hands every
    # projection and the LM head to cuBLAS (dlmeval/build/patterns.py), so a matmul TVM generates itself is
    # an attention matmul
    ("attention", re.compile(r"^(fused_)?(matmul|softmax)\w*_kernel$")),
    ("gemm", re.compile(
        r"gemm|gemv|matmul|cutlass|xmma|cublas|cublasLt|\bsm\d+_|ampere_|turing_|volta_|ada_|hopper_|splitk|"
        r"MPSNDArrayMatrixMultiplication|MPSMatrixMultiplication|NT_matmul|_dense", re.I)),
    ("copy", re.compile(
        r"copy|CatArrayBatched|\bcat\b|index_put|scatter|memcpy|vm\.builtin\.(reshape|copy)|MPSNDArrayIdentity|"
        r"blit", re.I)),
    # norms, RoPE, activations, residual adds, casts, embedding lookups (PyTorch's elementwise / reduce
    # kernels; TVM's are named by the bare kernel map). What matches nothing stays "other", which the
    # ledger counts as unclassified GPU time
    ("elementwise", re.compile(
        r"elementwise_kernel|reduce_kernel|layer_?norm|rms_?norm|silu|gelu|swiglu|rotary|rope|index_select|"
        r"indexSelect|embedding|fill_kernel|arange|triu|tril|cumsum", re.I)),
]

# PyTorch MPS op names (torch.mps.profiler interval signposts; xctrace_parse._torch_ops), matched after
# aten_base() strips the MPS kernel suffixes: aten::mul_strided_float_float, aten::mean_out_mps,
# aten::gather_kernel_4, aten::mul_dense_broadcast_rhs_bfloat_bfloat, and under torch.compile
# aten::mm_out_mps_impl, aten::gather_kernel_n. An aten:: name is classed by this table only.
ATEN_CLASSES: list[tuple[str, re.Pattern]] = [
    ("attention", re.compile(r"^_?(sdpa|scaled_dot_product)\w*$")),
    ("gemm", re.compile(r"^(mm|addmm|bmm|baddbmm|linear|mps_linear|matmul)$")),
    ("copy", re.compile(r"^(_to_copy|to|clone|contiguous|cat|stack|index_put_?|_index_put_impl_|copy_?|"
                        r"slice_scatter|scatter\w*)$")),
    ("elementwise", re.compile(
        r"^(add|sub|mul|div|neg|pow|power|rsqrt|sqrt|exp|mean|sum|silu|gelu|sigmoid|tanh|where|masked_fill_?|"
        r"fill_|zeros|ones|full|eq|ne|lt|gt|le|ge|logical_\w+|bitwise_\w+|index_select|gather|expand|cos|sin|"
        r"fill_scalar|where_self|arange|clamp|minimum|maximum|max|min|argmax|topk|sort|_softmax|softmax|log_softmax|copy_cast|cast|"
        r"embedding|layer_norm|rms_norm)_?$")),
]
_ATEN_SUFFIX = re.compile(r"(_(strided|dense)(_broadcast(_lhs|_rhs)?)?(_[a-z0-9]+)*|_kernel(_\d+|_n)?|(_out)?_mps(_impl|_out)?)$")


def aten_base(name: str) -> str:
    """"aten::mul_strided_float_float" -> "mul"; "aten::mean_out_mps" -> "mean"."""
    return _ATEN_SUFFIX.sub("", name[len("aten::"):])


# Classes that hold only for kernels inside a model's forward (the "forward" and "attn" parts). PyTorch's
# softmax kernels there come from HF eager attention (SDAR's softmax_warp_forward / cunn_SoftMaxForward,
# 57-854 ms at 1-4k on ws); the policy's softmax keeps "other".
FORWARD_CLASSES: list[tuple[str, re.Pattern]] = [
    ("attention", re.compile(r"softmax_warp_forward|cunn_SoftMaxForward")),
]


def classify_in(name: str, part: str) -> str:
    """classify(name), then FORWARD_CLASSES for an unmatched kernel inside the forward."""
    cls = classify(name)
    if cls == "other" and part in ("forward", "attn"):
        for c, pat in FORWARD_CLASSES:
            if pat.search(name):
                return c
    return cls


def classify(name: str) -> str:
    if name.startswith("aten::"):
        base = aten_base(name)
        return next((cls for cls, pat in ATEN_CLASSES if pat.search(base)), "other")
    for cls, pat in CLASSES:
        if pat.search(name):
            return cls
    return "other"
