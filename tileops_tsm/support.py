"""What the TX81 target serves, and why it refuses the rest.

The table is derived from the builder registry (so it cannot drift from the code) and from
the manifest (so every implemented op has a row).  It is the source for the CLI report and
for ``tileops_tsm.pytest_plugin``'s refusal messages.
"""

from __future__ import annotations

import dataclasses
import json

__all__ = ["Entry", "fidelity", "matrix", "refused", "served"]

# Ops a later wave will serve, with the blocker that keeps them out of this one.
_REFUSALS: dict[str, tuple[str, str]] = {
    "ArgmaxFwdOp": (
        "output.index",
        "the CRT has __ArgMax/__ArgMin, but no reducing op that carries the index is wired yet",
    ),
    "ArgminFwdOp": (
        "output.index",
        "the CRT has __ArgMax/__ArgMin, but no reducing op that carries the index is wired yet",
    ),
    "CumprodFwdOp": ("op.not_ported", "the scan engine computes sums only"),
    "MaskedFillTensorFwdOp": (
        "broadcast.scalar_tensor",
        "the manifest fills with a 0-dim tensor, which needs a runtime scalar broadcast; WhereFwdOp and MaskedFillScalarFwdOp are served",
    ),
    "DropoutFwdOp": ("param.random", "no random source in the device dialect"),
    "RemainderFwdOp": (
        "op.exact_division",
        "the CT divider keeps about 10 mantissa bits, so a quotient near an integer can floor the wrong way",
    ),
    "FloorDivideFwdOp": (
        "op.exact_division",
        "the CT divider keeps about 10 mantissa bits, so a quotient near an integer can floor the wrong way",
    ),
    "GEMMINT8W8A8FwdOp": ("op.not_ported", "planned for the GEMM wave"),
    "GroupedGEMMFwdOp": ("op.not_ported", "planned for the GEMM wave"),
    "RoPEFwdOp": ("op.not_ported", "planned for the RoPE wave"),
    "FusedQKNormRoPEFwdOp": (
        "op.not_ported",
        "the fused per-head norm and rotation still mis-writes lanes on a multi-row block; the pieces work separately (RMSNorm, RoPE)",
    ),
}


# Ops that are served but whose approximation cannot meet the reference tolerance. Their
# workload rows are reported as *tolerated* with the measured bound, never as silent passes.
_REFUSALS_LATE: dict[str, tuple[str, str]] = {}

_REFUSALS_LATE.update(
    {
        "CausalConv1dFwdOp": (
            "op.not_ported",
            "the per-tap weight broadcast is still wrong for channels beyond the first; not shipped rather than silently mis-computed",
        ),
        "CausalConv1dUpdateFwdOp": (
            "op.not_ported",
            "the per-tap weight broadcast is still wrong for channels beyond the first",
        ),
    }
)

_FIDELITY: dict[str, str] = {
    "SSDStatePassingFwdOp": (
        "the recurrence s = exp(dA) * s + u compounds an ill-conditioned draw: the runner "
        "materialises dA without a seed, so a run whose decay is positive grows the state to "
        "about 1e12 and a few f32 ulps in exp() show up as ~1e-2 relative deviation; with the "
        "workload's intended negative decay the kernel matches the reference to 6e-8"
    ),
    "PowFwdOp": (
        "general pow runs as exp2(y*log2(x)); the engine has no exact pow, so the "
        "measured relative deviation is about 1.5e-3 in f16 and 1e-4 in f32"
    ),
}


def fidelity(op: str) -> str | None:
    """The documented fidelity bound of a served op, or None when it meets tolerance."""
    return _FIDELITY.get(op)


@dataclasses.dataclass(frozen=True)
class Entry:
    op: str
    family: str
    status: str
    code: str
    reason: str

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


def _manifest():
    from ._compat import ensure_tileops

    ensure_tileops()
    from tileops.manifest import load_manifest

    return load_manifest()


def served() -> frozenset[str]:
    from .kernels import BUILDERS

    return frozenset(BUILDERS)


def refused() -> dict[str, tuple[str, str]]:
    from .kernels import REFUSALS

    return {**_REFUSALS, **_REFUSALS_LATE, **REFUSALS}


def matrix() -> list[Entry]:
    """One row per implemented manifest op: served, or refused with a reason."""
    manifest = _manifest()
    builders = served()
    refusals = refused()
    rows = []
    for op, entry in sorted(manifest.items()):
        if entry.get("status") != "implemented":
            continue
        family = str(entry.get("family", "?"))
        if op in builders:
            rows.append(Entry(op, family, "supported", "", ""))
            continue
        code, reason = refusals.get(op, ("op.not_ported", "this op has no TX81 kernel yet"))
        rows.append(Entry(op, family, "refused", code, reason))
    return rows


def to_json() -> str:
    return json.dumps([row.as_dict() for row in matrix()], indent=2)
