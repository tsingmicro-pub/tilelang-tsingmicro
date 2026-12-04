"""Run two TileOPs operators on TX81 through the tsm backend.

Usage (from the TileLang checkout, with the toolchain environment sourced):

    source tsm_env_setup.sh
    export TILEOPS_ROOT=/path/to/TileOPs
    export PYTHONPATH=$PWD:$PYTHONPATH
    export TXDA_VISIBLE_DEVICES=24
    python3 examples/tileops_tsm/quickstart.py
"""

import sys


def main() -> int:
    # torch_txda registers the "txda" device module; create tensors only after it.
    import torch
    import torch_txda  # noqa: F401

    # Import this before any tileops family on Python 3.10: it installs the
    # importlib.resources.abc shim and puts the TileOPs checkout on sys.path.
    import tileops_tsm

    # Publishing the target is separate from importing it: without this call a txda
    # call finds no target and falls back to the CUDA-only in-tree kernels.
    tileops_tsm.register()

    from tileops.norm import RMSNormFwdOp
    from tileops.reduction import SoftmaxFwdOp

    if not torch.txda.is_available() or torch.txda.device_count() == 0:
        print("no TX81 device; set TXDA_VISIBLE_DEVICES to an allocated card", file=sys.stderr)
        return 1
    torch.txda.set_device(0)  # the card TXDA_VISIBLE_DEVICES selected

    torch.manual_seed(0)
    x = torch.randn(256, 4096, dtype=torch.float16, device="txda")
    weight = torch.randn(4096, dtype=torch.float16, device="txda")

    # RMSNorm: optional weight, eps is a construction parameter.
    out = RMSNormFwdOp(normalized_shape=(4096,), eps=1e-6)(x, weight)
    reference = x.float() * torch.rsqrt(x.float().pow(2).mean(1, keepdim=True) + 1e-6)
    reference = reference * weight.float()
    torch.txda.synchronize()
    norm_error = (out.float().cpu() - reference.cpu()).abs().max().item()

    # Softmax over the last axis; a wider row streams through SPM in chunks.
    logits = torch.randn(4, 102400, dtype=torch.float16, device="txda")
    probabilities = SoftmaxFwdOp(dim=-1)(logits)
    torch.txda.synchronize()
    expected = torch.softmax(logits.float(), -1).cpu()
    softmax_error = (probabilities.float().cpu() - expected).abs().max().item()

    print(f"rmsnorm   max abs error {norm_error:.3e}")
    print(f"softmax   max abs error {softmax_error:.3e}")

    ok = norm_error <= 1e-2 and softmax_error <= 1e-2
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
