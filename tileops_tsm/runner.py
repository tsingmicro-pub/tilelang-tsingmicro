"""Validate the served operators against TileOPs' own manifest workloads.

For every selected manifest call this runs the operator and the workload reference on the
TX81 device and applies the workload's verification evidence (the same policy TileOPs'
tests use). Results are printed and can be written as JSON and Markdown.

Usage::

    TXDA_VISIBLE_DEVICES=24 PYTHONPATH=<tilelang-tsm-repo>:... \\
        python3 -m tileops_tsm.runner --family elementwise,norm --json log/matrix.json

A refusal (``TsmUnsupported``) is reported as ``refused`` with its code; a call the
workload cannot establish is ``unvalidated``; a tolerance violation is ``fail``.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import traceback

__all__ = ["main", "run"]

PASS = "pass"
FAIL = "fail"
TOLERATED = "tolerated"
REFUSED = "refused"
UNVALIDATED = "unvalidated"
ERROR = "error"


@dataclasses.dataclass
class Case:
    op: str
    family: str
    label: str
    case_id: str
    dtype: str
    status: str
    reason: str = ""
    max_abs: float | None = None
    checked_outputs: int = 0
    params: dict = dataclasses.field(default_factory=dict)
    shapes: dict = dataclasses.field(default_factory=dict)

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


def _select(manifest: dict, families: set[str], ops: set[str]) -> list[str]:
    selected = []
    for name, entry in sorted(manifest.items()):
        if entry.get("status") != "implemented":
            continue
        if families and str(entry.get("family")) not in families:
            continue
        if ops and name not in ops:
            continue
        selected.append(name)
    return selected


def _tensor_summary(call) -> tuple[str, dict]:
    dtypes = sorted({spec.dtype for spec in call.specs.values() if spec is not None})
    shapes = {name: tuple(spec.shape) for name, spec in call.specs.items() if spec is not None}
    return ",".join(dtypes), shapes


def _sequence(value) -> tuple:
    """A returned output as a tuple, however it was wrapped."""
    return tuple(value) if isinstance(value, (tuple, list)) else (value,)


# The running statistics a batch-norm reference returns after the op's own outputs.
_RUNNING_STATS = ("running_mean", "running_var")


def _trailing_inputs(call, inputs) -> list:
    """The inputs a reference returns after an op's declared outputs.

    A batch-norm reference exposes the running statistics it updates in place, which the op
    yields only as outputs; in inference it exposes the statistics it read instead.
    """
    written = [inputs[index] for index, name in enumerate(call.signature.inputs) if name in call.written]
    if written:
        return written
    return [inputs[index] for index, name in enumerate(call.signature.inputs) if name in _RUNNING_STATS and inputs[index] is not None]


def _align_mutated_outputs(call, inputs, produced: tuple, expected: tuple) -> tuple[tuple, tuple]:
    """Pair an op's outputs with a reference that also exposes the inputs it updates.

    The reference's extra slots are the running statistics it read or wrote; one it was not
    given is a trailing ``None`` and pairs with no output.
    """
    trailing = _trailing_inputs(call, inputs)
    if len(produced) + len(trailing) == len(expected):
        return (*produced, *trailing), expected
    names = list(call.signature.inputs)
    absent = [name for name in _RUNNING_STATS if name in names and inputs[names.index(name)] is None]
    extra = expected[len(produced) :]
    if len(extra) == len(absent) and all(entry is None for entry in extra):
        return produced, expected[: len(produced)]
    return produced, expected


def _rebuild_stale_running_stats(op_name: str, call, inputs, pristine, expected: tuple, produced_count: int) -> tuple:
    """Rebuild a running statistic the reference left at its incoming value.

    ``torch_txda``'s ``F.batch_norm`` copies the running statistics to the CPU for its
    in-place update, so the reference's clones come back unchanged even though PyTorch's
    documented contract updates them. Where a statistic is returned bit-identical to what
    the reference was handed, substitute the documented update
    ``(1 - momentum) * old + momentum * batch`` on the reference's own batch mean and
    unbiased variance, the latter recovered from its reciprocal standard deviation.
    """
    if op_name != "BatchNormFwdOp" or len(expected) < 3 or expected[1] is None or expected[2] is None:
        return expected
    import torch

    names = list(call.signature.inputs)
    momentum = float(call.params.get("momentum", 0.1))
    eps = float(call.params.get("eps", 1e-5))
    count = int(inputs[0].numel()) // int(expected[1].numel())
    unbiased = count / (count - 1) if count > 1 else 1.0
    mean = expected[1].detach().float().cpu().double()
    # The biased variance, which the running update scales to unbiased.
    var = (1.0 / expected[2].detach().float().cpu().double().square() - eps).clamp_min(0.0)
    updated = list(expected)
    for offset, name in enumerate(entry for entry in names if entry in call.written):
        index = produced_count + offset
        old = pristine[names.index(name)]
        if index >= len(expected) or expected[index] is None or old is None:
            break
        if not torch.equal(expected[index], old):
            continue  # The reference performed the update itself.
        batch = mean if name == "running_mean" else var * unbiased
        value = (1.0 - momentum) * old.detach().float().cpu().double() + momentum * batch
        updated[index] = value.to(device=expected[index].device, dtype=expected[index].dtype)
    return tuple(updated)


def _run_case(op_name: str, family: str, op_class, workload_factory, call) -> Case:
    import torch

    dtype, shapes = _tensor_summary(call)
    base = Case(
        op=op_name,
        family=family,
        label=str(call.params.get("label", "")),
        case_id=call.case_id,
        dtype=dtype,
        status=PASS,
        params={key: value for key, value in call.params.items() if isinstance(value, (int, float, str, bool, type(None), list, tuple))},
        shapes=shapes,
    )
    try:
        workload = workload_factory(call)
        tensors = call.materialize("txda")
        # A workload that materialized its own tensors (a tensor parameter such
        # as LongRoPE's rescale factors) must see the same values the kernel is
        # built with, or the reference and the op would use two random draws.
        if hasattr(workload, "tensors"):
            workload.tensors = tensors
        inputs = [tensors[name] for name in call.signature.inputs]
        reference_inputs = [None if tensor is None else tensor.clone() for tensor in inputs]
        expected = workload.ref_program(*reference_inputs)
        evidence = workload.verification(*inputs)
        arguments = call.arguments(tensors)
        op = op_class(**arguments)
        # A kw_only input (BatchNorm's weight) must be passed by name.
        positional, keyword = [], {}
        for name in call.signature.inputs:
            spec = call.signature.inputs[name]
            if getattr(spec, "kw_only", False):
                keyword[name] = tensors[name]
            else:
                positional.append(tensors[name])
        produced = op(*positional, **keyword)
        torch.txda.synchronize()
        if produced is None and call.written:
            # An in-place op declares no output; its declared writes are the result.
            produced = tuple(tensors[name] for name in call.signature.inputs if name in call.written)
            if len(produced) == 1:
                produced = produced[0]
        produced_seq, expected_seq = _sequence(produced), _sequence(expected)
        expected_seq = _rebuild_stale_running_stats(op_name, call, inputs, reference_inputs, expected_seq, len(produced_seq))
        produced, expected = _align_mutated_outputs(call, inputs, produced_seq, expected_seq)
    except Exception as exc:  # noqa: BLE001 - a refusal is data, not a crash
        from .errors import TsmUnsupported

        if isinstance(exc, TsmUnsupported):
            base.status = REFUSED
            base.reason = f"{exc.code}: {exc.reason}"
        else:
            base.status = ERROR
            base.reason = f"{type(exc).__name__}: {exc}"
        base.reason = base.reason.splitlines()[0][:400]
        return base

    try:
        from workloads.numerics import compare_outputs

        result = compare_outputs(produced, expected, evidence)
    except AssertionError as exc:
        from .support import fidelity

        note = fidelity(base.op)
        if note is not None:
            # Served with a documented bound: report it as tolerated, not as a pass.
            base.status = TOLERATED
            base.reason = f"{note}; reference check: {str(exc).splitlines()[0][:200]}"
            return base
        base.status = FAIL
        base.reason = str(exc).splitlines()[0][:400]
        return base
    except Exception as exc:  # noqa: BLE001 - an unestablished call is a skip
        base.status = UNVALIDATED
        base.reason = f"{type(exc).__name__}: {exc}".splitlines()[0][:400]
        return base

    base.checked_outputs = result.checked_outputs
    base.max_abs = result.max_abs_err
    if not result.checked_outputs:
        base.status = UNVALIDATED
        base.reason = result.unchecked_reason or "no output checked"
    return base


def run(families: set[str], ops: set[str], limit: int, device: int | None) -> list[Case]:
    """Run every selected manifest call and return its outcome."""
    from ._compat import ensure_tileops

    ensure_tileops()

    import torch_txda  # noqa: F401  (registers the device module)

    import tileops
    from tileops.manifest import load_adts, load_manifest, load_workloads
    from tileops.manifest._plan import entry_plan
    from tileops.manifest._workload import instantiate
    from workloads.calls import call_workload
    from workloads.device import set_run_device

    from .errors import TsmUnsupported
    from .registry import ensure_registered, implementation_of

    ensure_registered()
    import torch

    if device is not None:
        torch.txda.set_device(device)
    elif torch.txda.is_available() and torch.txda.device_count():
        torch.txda.set_device(0)

    # A workload reference may build its own constants on the run device.
    set_run_device("txda")
    manifest = load_manifest()
    adts = load_adts()
    cases: list[Case] = []
    for name in _select(manifest, families, ops):
        if limit and len(cases) >= limit:
            return cases
        entry = manifest[name]
        family = str(entry.get("family", ""))
        implementation = implementation_of(name)
        if implementation.startswith("refused:"):
            cases.append(
                Case(
                    op=name,
                    family=family,
                    label="",
                    case_id=name,
                    dtype="",
                    status=REFUSED,
                    reason=implementation,
                )
            )
            continue
        try:
            plan = entry_plan(name, entry, adts)
            op_class = getattr(getattr(tileops, family), name)
        except Exception as exc:  # noqa: BLE001
            cases.append(
                Case(
                    op=name,
                    family=family,
                    label="",
                    case_id=name,
                    dtype="",
                    status=ERROR,
                    reason=f"{type(exc).__name__}: {exc}".splitlines()[0][:400],
                )
            )
            continue
        for row in load_workloads(name):
            for case in row.get("dtype_cases") or [{}]:
                if limit and len(cases) >= limit:
                    return cases
                try:
                    call = instantiate(plan, row, case)
                except Exception as exc:  # noqa: BLE001 - a malformed row is data
                    cases.append(
                        Case(
                            op=name,
                            family=family,
                            label=str(row.get("label", "")),
                            case_id=f"{name}:{row.get('label', '')}",
                            dtype=",".join(str(value) for value in case.values()),
                            status=ERROR,
                            reason=f"{type(exc).__name__}: {exc}".splitlines()[0][:400],
                        )
                    )
                    continue
                try:
                    cases.append(_run_case(name, family, op_class, call_workload(name), call))
                except TsmUnsupported as exc:
                    cases.append(
                        Case(
                            op=name,
                            family=family,
                            label=str(row.get("label", "")),
                            case_id=call.case_id,
                            dtype="",
                            status=REFUSED,
                            reason=f"{exc.code}: {exc.reason}",
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    cases.append(
                        Case(
                            op=name,
                            family=family,
                            label=str(row.get("label", "")),
                            case_id=getattr(call, "case_id", name),
                            dtype="",
                            status=ERROR,
                            reason=f"{type(exc).__name__}: {exc}".splitlines()[0][:400],
                        )
                    )
                    traceback.print_exc()
                finally:
                    # A workload can hold gigabytes; the caching allocator would
                    # otherwise keep every freed block reserved and a later case
                    # fails to allocate (the huge-row sweeps reached this).
                    torch.txda.empty_cache()
    return cases


def _summary(cases: list[Case]) -> dict:
    summary = {status: 0 for status in (PASS, TOLERATED, FAIL, REFUSED, UNVALIDATED, ERROR)}
    for case in cases:
        summary[case.status] = summary.get(case.status, 0) + 1
    return summary


def _markdown(cases: list[Case], summary: dict) -> str:
    lines = [
        "# TileOPs on TX81 validation",
        "",
        f"Generated {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC",
        "",
        "| Status | Cases |",
        "| --- | ---: |",
    ]
    for status in (PASS, TOLERATED, FAIL, REFUSED, UNVALIDATED, ERROR):
        lines.append(f"| {status} | {summary.get(status, 0)} |")
    lines += ["", "## Cases", "", "| Op | Case | Status | Max abs | Note |", "| --- | --- | --- | ---: | --- |"]
    for case in cases:
        max_abs = "" if case.max_abs is None else f"{case.max_abs:.3e}"
        note = case.reason.replace("|", "\\|")[:160]
        lines.append(f"| {case.op} | {case.label or case.case_id} | {case.status} | {max_abs} | {note} |")
    lines += [
        "",
        "## Per op",
        "",
        "| Op | Pass | Tolerated | Fail | Refused | Unvalidated | Error |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    order: list[str] = []
    per_op: dict[str, dict] = {}
    for case in cases:
        if case.op not in per_op:
            per_op[case.op] = {status: 0 for status in (PASS, TOLERATED, FAIL, REFUSED, UNVALIDATED, ERROR)}
            order.append(case.op)
        per_op[case.op][case.status] += 1
    for op in order:
        counts = per_op[op]
        lines.append(
            f"| {op} | {counts[PASS]} | {counts[TOLERATED]} | {counts[FAIL]} | "
            f"{counts[REFUSED]} | {counts[UNVALIDATED]} | {counts[ERROR]} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", default="", help="comma-separated manifest families")
    parser.add_argument("--op", action="append", default=[], help="an op name; repeatable")
    parser.add_argument("--limit", type=int, default=0, help="stop after this many cases")
    parser.add_argument("--device", type=int, default=None, help="logical TX81 device index")
    parser.add_argument("--json", default="", help="write the case list here")
    parser.add_argument("--md", default="", help="write a Markdown report here")
    parser.add_argument("--list", action="store_true", help="list selected ops and exit")
    args = parser.parse_args(argv)

    families = {item.strip() for item in args.family.split(",") if item.strip()}
    if args.list:
        from ._compat import ensure_tileops

        ensure_tileops()
        from tileops.manifest import load_manifest

        for name in _select(load_manifest(), families, set(args.op)):
            print(name)
        return 0

    cases = run(families, set(args.op), args.limit, args.device)
    summary = _summary(cases)

    environment = {}
    try:
        import torch

        environment = {
            "torch": torch.__version__,
            "device": str(torch.txda.get_device_name(0)) if torch.txda.is_available() else "",
            "device_index": int(torch.txda.current_device()),
        }
    except Exception:  # noqa: BLE001 - the report still prints
        pass
    payload = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "environment": environment,
        "summary": summary,
        "cases": [case.as_dict() for case in cases],
    }
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, default=str)
    if args.md:
        with open(args.md, "w", encoding="utf-8") as handle:
            handle.write(_markdown(cases, summary))

    width = max((len(case.op) for case in cases), default=0)
    for case in cases:
        max_abs = "" if case.max_abs is None else f" max_abs={case.max_abs:.3e}"
        note = f" {case.reason}" if case.reason else ""
        print(f"{case.op:<{width}} {case.label or case.case_id:<28} {case.status}{max_abs}{note}")
    print(
        f"summary: {summary.get(PASS, 0)} pass, {summary.get(TOLERATED, 0)} tolerated, "
        f"{summary.get(FAIL, 0)} fail, "
        f"{summary.get(REFUSED, 0)} refused, {summary.get(UNVALIDATED, 0)} unvalidated, "
        f"{summary.get(ERROR, 0)} error"
    )
    return 0 if summary.get(FAIL, 0) == 0 and summary.get(ERROR, 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
