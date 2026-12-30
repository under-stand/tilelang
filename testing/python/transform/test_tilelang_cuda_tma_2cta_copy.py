"""Regression tests for SM100 2-CTA TMA load annotation propagation in Copy lowering."""

import tilelang as tl
import tilelang.language as T
from tilelang import tvm
from tvm import tirx
from tvm.tirx.stmt_functor import post_order_visit


def _collect_tma_loads(func: tirx.PrimFunc) -> list[tirx.Call]:
    loads = []

    def visit(node):
        if isinstance(node, tirx.Call) and str(getattr(node.op, "name", "")) == "tl.tma_load":
            loads.append(node)

    post_order_visit(func.body, visit)
    return loads


def _collect_unrolled_for_extents(func: tirx.PrimFunc) -> list[int]:
    extents = []

    def visit(node):
        if isinstance(node, tirx.For) and node.kind == tirx.ForKind.UNROLLED:
            extents.append(int(node.extent))

    post_order_visit(func.body, visit)
    return extents


def _lower_to_tma(func: tirx.PrimFunc) -> tirx.PrimFunc:
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_100a"})
    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    mod = tvm.tirx.transform.BindTarget(target)(mod)
    mod = tl.transform.MaterializeKernelLaunch()(mod)
    mod = tl.transform.LayoutInference()(mod)
    mod = tl.transform.LowerTileOp()(mod)
    return mod["main"]


def test_sm100_multi_issue_tma_load_preserves_use_2cta_annotation():
    """When plan.rest_size > 1, explicit annotations={'use_2cta': 1} must propagate to tl.tma_load."""

    @T.prim_func
    def main(A: T.Tensor((128, 1024), T.float16)):
        with T.Kernel(1, threads=128):
            A_shared = T.alloc_shared((128, 512), T.float16)
            mbar = T.alloc_barrier(1)
            T.tma_copy(A[0:128, 0:512], A_shared, barrier=mbar[0], annotations={"use_2cta": 1})

    lowered = _lower_to_tma(main)
    loads = _collect_tma_loads(lowered)
    assert len(loads) >= 1, "Expected lowered tl.tma_load call(s)"
    assert any(ext > 1 for ext in _collect_unrolled_for_extents(lowered)), (
        f"Expected plan.rest_size > 1 unrolled loop, got {lowered.script()}"
    )
    for call in loads:
        assert int(call.annotations.get("use_2cta", 0)) == 1, f"Expected use_2cta=1 on {call}"


def test_sm100_tma_load_ignores_falsy_use_2cta_annotation():
    """Explicit annotations={'use_2cta': 0} must not enable 2-CTA TMA load."""

    @T.prim_func
    def main(A: T.Tensor((64, 128), T.float16)):
        with T.Kernel(1, threads=128):
            A_shared = T.alloc_shared((64, 64), T.float16)
            mbar = T.alloc_barrier(1)
            T.tma_copy(A[0:64, 0:64], A_shared, barrier=mbar[0], annotations={"use_2cta": 0})

    lowered = _lower_to_tma(main)
    loads = _collect_tma_loads(lowered)
    assert len(loads) == 1, f"Expected 1 tl.tma_load call, got {len(loads)}"
    assert int(loads[0].annotations.get("use_2cta", 0)) == 0, f"Unexpected use_2cta=1 on {loads[0]}"
