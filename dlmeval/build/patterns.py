"""BYOC partition patterns: upstream's cuBLAS / CUTLASS patterns with stricter checks.

projection_only_cublas_patterns: cuBLAS claims only matmuls with a 2D operand (the projection
GEMMs), never batched x batched ones. A model's explicit attention (`q @ k^T`, `probs @ v`, 4D x 4D)
must not go to cuBLAS: CallCublasLt's batch-count assertion fails when the batch dims differ.

equal_batch_cutlass_patterns: CUTLASS claims only plain 2D matmuls and batched x batched matmuls
with equal batch dims. On TVM main, CUTLASS GEMMs that broadcast one operand (batched x 2D, or
unequal / size-1 batch dims) return wrong results: output batches > 0 come back as zeros
(upstream tests/python/relax/test_codegen_cutlass.py::test_matmul_offload, 11 of 57 cases once the
test gate is forced on). See ADJUSTMENTS.md.

Partition cuBLAS first: CUTLASS also matches the projection GEMMs, and with cuBLAS first it only
sees the batched attention matmuls.
"""

from __future__ import annotations

from tvm.relax.transform import FusionPattern, PatternCheckContext


def _with_check(patterns, extra):
    return [
        FusionPattern(p.name, p.pattern, p.annotation_patterns, extra(p.check), p.attrs_getter) for p in patterns
    ]


def _reject_batched_x_batched(check):
    def wrapped(context: PatternCheckContext) -> bool:
        lhs = context.annotated_expr["lhs"]
        rhs = context.annotated_expr["rhs"]
        if len(lhs.ty.shape.values) > 2 and len(rhs.ty.shape.values) > 2:
            return False
        return bool(check(context)) if check is not None else True

    return wrapped


def _reject_broadcast_batched(check):
    def wrapped(context: PatternCheckContext) -> bool:
        lhs = context.annotated_expr.get("lhs")
        rhs = context.annotated_expr.get("rhs")
        if lhs is not None and rhs is not None:
            ls, rs = lhs.ty.shape.values, rhs.ty.shape.values
            if (len(ls) > 2) != (len(rs) > 2):
                return False  # batched x 2D or 2D x batched
            if len(ls) > 2:
                from tvm_tirx.sym import Analyzer  # noqa: PLC0415

                ana = Analyzer()
                if len(ls) != len(rs) or not all(ana.can_prove_equal(a, b) for a, b in zip(ls[:-2], rs[:-2])):
                    return False  # unequal (incl. size-1 broadcast) batch dims
        return bool(check(context)) if check is not None else True

    return wrapped


def projection_only_cublas_patterns() -> list[FusionPattern]:
    """Upstream `cublas.*` patterns (same names, priority order), batched x batched rejected."""
    import tvm.relax.backend.cuda.cublas  # noqa: F401, PLC0415  registers the upstream patterns
    from tvm.relax.backend.pattern_registry import get_patterns_with_prefix  # noqa: PLC0415

    return _with_check(get_patterns_with_prefix("cublas"), _reject_batched_x_batched)


def equal_batch_cutlass_patterns() -> list[FusionPattern]:
    """Upstream `cutlass.*` patterns, broadcasting batched matmuls rejected."""
    import tvm.relax.backend.cuda.cutlass  # noqa: F401, PLC0415  registers the upstream patterns
    from tvm.relax.backend.pattern_registry import get_patterns_with_prefix  # noqa: PLC0415

    return _with_check(get_patterns_with_prefix("cutlass"), _reject_broadcast_batched)
