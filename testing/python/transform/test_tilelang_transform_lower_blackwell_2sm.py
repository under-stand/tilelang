"""Regression tests for LowerBlackwell2SM block annotation with nested SBlockRealize nodes."""

import pytest

import tilelang as tl
import tilelang.language as T
from tilelang import tvm
from tvm import tirx
from tvm.tirx.stmt_functor import post_order_visit


def _collect_tmem_calls(func: tirx.PrimFunc):
    init_calls = []
    dealloc_calls = []
    cluster_syncs = []

    def visit(node):
        if isinstance(node, tirx.Call):
            op_name = str(getattr(node.op, "name", ""))
            if op_name == "tl.ptx_init_tensor_memory":
                init_calls.append(node)
            elif op_name == "tl.ptx_deallocate_tensor_memory":
                dealloc_calls.append(node)
            elif op_name == "tl.cluster_sync":
                cluster_syncs.append(node)

    post_order_visit(func.body, visit)
    return init_calls, dealloc_calls, cluster_syncs


def _collect_block_use_2cta(func: tirx.PrimFunc) -> dict[str, int]:
    found: dict[str, int] = {}

    def visit(node):
        if isinstance(node, tirx.SBlock) and "use_2cta" in node.annotations:
            found[str(node.name_hint)] = int(node.annotations["use_2cta"])

    post_order_visit(func.body, visit)
    return found


def _run_2sm_and_tmem(func: tirx.PrimFunc):
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_100a"})
    mod = tvm.IRModule.from_expr(func.with_attr("global_symbol", "main"))
    mod = tvm.tirx.transform.BindTarget(target)(mod)
    mod = tl.transform.MaterializeKernelLaunch()(mod)
    mod_after_2sm = tl.cuda.transform.LowerBlackwell2SM()(mod)
    mod_after_tmem = tl.cuda.transform.LowerSharedTmem()(mod_after_2sm)
    return mod_after_2sm["main"], mod_after_tmem["main"]


def _make_2cta_kernel_with_nested_block(*, blockscaled: bool = False):
    @T.prim_func
    def main():
        with T.ClusterKernel(2, threads=128, cluster_dims=2):
            A_shared = T.alloc_shared((128, 64), T.float8_e4m3fn)
            B_shared = T.alloc_shared((64, 64), T.float8_e4m3fn)
            C_tmem = T.alloc_tmem((128, 128), T.float32)
            done = T.alloc_cluster_barrier(1)
            with T.sblock("inner_stage"):
                T.evaluate(0)
            if blockscaled:
                SFA = T.alloc_tmem((128, 4), T.uint32)
                SFB = T.alloc_tmem((128, 4), T.uint32)
                T.tcgen05_gemm_blockscaled(
                    A_shared,
                    B_shared,
                    C_tmem,
                    SFA,
                    SFB,
                    transpose_B=True,
                    k_start=0,
                    sf_a_granularity_k=128,
                    sf_b_granularity_k=128,
                    mbar=done[0],
                    use_2cta=True,
                )
            else:
                T.tcgen05_gemm(
                    A_shared,
                    B_shared,
                    C_tmem,
                    transpose_B=True,
                    clear_accum=True,
                    mbar=done[0],
                    use_2cta=True,
                )

    return main


@pytest.mark.parametrize("blockscaled", [False, True])
def test_lower_blackwell_2sm_annotates_tmem_owner_with_nested_block(blockscaled):
    """A nested SBlockRealize must not steal the use_2cta annotation from tilelang_root."""
    f_2sm, f_tmem = _run_2sm_and_tmem(_make_2cta_kernel_with_nested_block(blockscaled=blockscaled))
    annotated = _collect_block_use_2cta(f_2sm)
    assert annotated.get("tilelang_root") == 1, f"Expected tilelang_root to have use_2cta=1, got {annotated}"

    init_calls, dealloc_calls, cluster_syncs = _collect_tmem_calls(f_tmem)
    assert len(init_calls) >= 1
    assert len(dealloc_calls) >= 1
    for call in init_calls + dealloc_calls:
        assert int(call.annotations.get("use_2cta", 0)) == 1, f"Expected use_2cta=1 on {call}"
    assert len(cluster_syncs) >= 1, "Expected cluster_sync before 2-CTA TMEM deallocation"


def test_lower_blackwell_2sm_annotates_multiple_tmem_blocks():
    """Every SBlock allocating shared.tmem in a 2-CTA kernel must receive use_2cta=1."""

    @T.prim_func
    def main():
        with T.ClusterKernel(2, threads=128, cluster_dims=2):
            A_shared = T.alloc_shared((128, 64), T.bfloat16)
            B_shared = T.alloc_shared((64, 64), T.bfloat16)
            C_tmem = T.alloc_tmem((128, 128), T.float32)
            done = T.alloc_cluster_barrier(1)
            with T.sblock("inner_tmem_block"):
                Aux_tmem = T.alloc_tmem((128, 64), T.float32)
                T.evaluate(Aux_tmem[0, 0])
            T.tcgen05_gemm(
                A_shared,
                B_shared,
                C_tmem,
                transpose_B=True,
                clear_accum=True,
                mbar=done[0],
                use_2cta=True,
            )

    f_2sm, f_tmem = _run_2sm_and_tmem(main)
    annotated = _collect_block_use_2cta(f_2sm)
    assert annotated.get("tilelang_root") == 1
    assert annotated.get("inner_tmem_block") == 1

    init_calls, dealloc_calls, _ = _collect_tmem_calls(f_tmem)
    assert len(init_calls) == 2
    assert len(dealloc_calls) == 2
    for call in init_calls + dealloc_calls:
        assert int(call.annotations.get("use_2cta", 0)) == 1


def test_lower_blackwell_2sm_rejects_invalid_cluster_dims_for_blockscaled():
    """Block-scaled 2-CTA GEMM must also fail when cluster_dims is missing."""

    @T.prim_func
    def main():
        with T.Kernel(1, threads=128):
            A_shared = T.alloc_shared((128, 64), T.float8_e4m3fn)
            B_shared = T.alloc_shared((64, 64), T.float8_e4m3fn)
            C_tmem = T.alloc_tmem((128, 128), T.float32)
            SFA = T.alloc_tmem((128, 4), T.uint32)
            SFB = T.alloc_tmem((128, 4), T.uint32)
            done = T.alloc_barrier(1)
            T.tcgen05_gemm_blockscaled(
                A_shared,
                B_shared,
                C_tmem,
                SFA,
                SFB,
                transpose_B=True,
                k_start=0,
                sf_a_granularity_k=128,
                sf_b_granularity_k=128,
                mbar=done[0],
                use_2cta=True,
            )

    target = tvm.target.Target({"kind": "cuda", "arch": "sm_100a"})
    mod = tvm.IRModule({"main": main.with_attr("target", target)})
    with pytest.raises(Exception, match="cluster_dims"):
        tl.cuda.transform.LowerBlackwell2SM()(mod)
