"""Budget check in front of every paid tool call (wired in BaseTool)."""

import argparse
import hashlib
import json
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from lib.paths import write_json_atomic

LEDGER = Path(__file__).resolve().parent.parent / "budget_ledger.json"
LEDGER_CONFIG = LEDGER.parent / "config.yaml"
_covered = threading.local()  # the reservation the current call runs under


def _check_ledger():
    """Raise unless the ledger is one whose totals can be trusted."""
    from tools.cost_tracker import EntryStatus

    def amount(value):  # bool is an int; NaN and infinity fail the range
        return type(value) in (int, float) and 0 <= value < float("inf")

    def require(ok, what):
        if not ok:
            raise ValueError(f"invalid budget ledger {LEDGER}: {what}. Restore a backup")

    data = json.loads(LEDGER.read_text(encoding="utf-8"))
    require(isinstance(data, dict), "not an object")
    entries = data.get("entries")
    require(isinstance(entries, list), "'entries' is not a list")
    statuses = [status.value for status in EntryStatus]
    spent = 0.0
    for entry in entries:
        require(isinstance(entry, dict), "an entry is not an object")
        require(entry.get("status") in statuses, "unknown entry status")
        for field in ("estimated_usd", "reserved_usd", "actual_usd"):
            require(amount(entry.get(field)), f"bad {field}")
        if entry["status"] in (EntryStatus.COMPLETED.value, EntryStatus.FAILED.value):
            spent += entry["actual_usd"]
    stored = data.get("budget_spent_usd", 0.0)
    require(amount(stored) and stored <= spent + 1e-4, "spent total exceeds its entries")


def _tracker():
    from lib.config_model import BudgetMode, OpenMontageConfig
    from tools.cost_tracker import CostTracker

    if not LEDGER.exists():  # a lost ledger must not restore the budget
        raise FileNotFoundError(
            f"no budget ledger at {LEDGER}. Run 'python -m lib.budget_gate init' only if no "
            "ledger ever existed, otherwise restore a backup"
        )
    _check_ledger()
    cfg = OpenMontageConfig.load(LEDGER_CONFIG).budget
    tracker = CostTracker(
        budget_total_usd=cfg.total_usd,
        reserve_pct=cfg.reserve_pct,
        single_action_approval_usd=cfg.single_action_approval_usd,
        require_approval_for_new_paid_tool=False,  # stays an orchestrator rule
        mode=BudgetMode.OBSERVE if cfg.mode == BudgetMode.OBSERVE else BudgetMode.CAP,
        cost_log_path=LEDGER,
    )
    tracker.budget_total_usd = cfg.total_usd  # config wins over the stored total
    return tracker


@contextmanager
def _locked():
    """Exclusive lock across threads and processes; released if a process dies."""
    with open(LEDGER.with_suffix(".lock"), "a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            deadline = time.monotonic() + 30
            while True:  # LK_LOCK only retries once a second
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise
                    time.sleep(0.01)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield


def _approvals_path():
    return LEDGER.with_name("budget_approvals.json")


def _read_approvals():
    path = _approvals_path()
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def main():
    parser = argparse.ArgumentParser(prog="python -m lib.budget_gate")
    parser.add_argument("command", choices=["status", "approve", "init"])
    parser.add_argument("request_id", nargs="?")
    parser.add_argument("--max-usd", type=float)
    args = parser.parse_args()
    with _locked():
        if args.command == "init":
            if LEDGER.exists():
                parser.error(f"{LEDGER} already exists and is left untouched")
            write_json_atomic(LEDGER, {"version": "1.0", "budget_spent_usd": 0.0, "entries": []})
            return
        approvals = _read_approvals()
        if args.command == "status":
            print(json.dumps({**_tracker().cost_snapshot(), "requests": approvals}, indent=2))
            return
        request = approvals.get(args.request_id)
        if request is None:
            parser.error(f"unknown request {args.request_id!r}")
        limit = args.max_usd if args.max_usd is not None else request["estimated_usd"]
        if limit is None or not 0 < limit < float("inf"):
            parser.error("cost is unknown: pass a positive --max-usd")
        request["max_usd"] = limit
        write_json_atomic(_approvals_path(), approvals)
    print(f"Approved one call of {request['tool']} up to ${limit:.2f}")


def _estimate(tool, inputs):
    """``(usd, "")``, or ``(None, why)`` when the cost cannot be known."""
    from tools.base_tool import BaseTool, ToolRuntime

    if (type(tool).estimate_cost is BaseTool.estimate_cost
            and tool.runtime in (ToolRuntime.API, ToolRuntime.HYBRID)):
        return None, "this API tool declares no cost estimate"
    try:
        usd = float(tool.estimate_cost(inputs))
    except Exception as exc:
        return None, str(exc)
    if not 0 <= usd < float("inf"):
        return None, f"invalid estimate {usd!r}"
    return usd, ""


class _Blocked(Exception):
    """The call may not spend."""


def _reserve(tool, inputs, usd, why):
    """Reserve ``usd`` for this call, or raise ``_Blocked`` leaving a request."""
    from tools.cost_tracker import ApprovalRequiredError, BudgetExceededError

    raw = json.dumps([tool.name, inputs], sort_keys=True, default=str)
    key = hashlib.sha256(raw.encode()).hexdigest()[:12]
    with _locked():  # check and reserve must be one step
        approvals = _read_approvals()
        allowed = approvals.get(key, {}).get("max_usd")
        approved = allowed is not None and (usd is None or usd <= allowed)
        amount = allowed if usd is None and approved else usd
        if amount is not None:
            tracker = _tracker()
            entry = tracker.estimate(tool.name, "execute", amount)
            try:
                tracker.reserve(entry, approved=approved, over_budget_ok=approved)
            except (ApprovalRequiredError, BudgetExceededError) as exc:
                why, amount = str(exc), None
        if amount is None:
            _tracker()  # raises on a missing ledger, so no request file is written
            approvals[key] = {"tool": tool.name, "estimated_usd": usd, "max_usd": None}
            write_json_atomic(_approvals_path(), approvals)
            cap = "" if usd is not None else " --max-usd <amount>"
            raise _Blocked(
                f"Budget check blocked {tool.name}: {why}. No money was spent. Only if the "
                f"user approves this call: python -m lib.budget_gate approve {key}{cap}"
            )
        if approved:  # one approval, one call
            del approvals[key]
            write_json_atomic(_approvals_path(), approvals)
    return entry, amount


def run_gated(tool, inputs, call):
    """Run ``call()`` only if the budget allows what ``tool`` may charge."""
    from tools.base_tool import ToolResult, ToolStatus

    # Selectors only delegate; the chosen provider is checked on its own.
    if tool.provider == "selector":
        return call()
    if inputs.get("dry_run") and "dry_run" in tool.input_schema.get("properties", {}):
        return call()
    outer = getattr(_covered, "value", None)
    if outer and outer[0] is tool:  # super().execute()
        return call()
    usd, why = _estimate(tool, inputs)
    if usd == 0:
        return call()
    if outer and usd is not None and usd <= outer[1] + 1e-9:
        outer[1] -= usd  # already reserved by the calling tool
        return call()
    try:
        entry, amount = _reserve(tool, inputs, usd, why)
    except _Blocked as exc:
        return ToolResult(success=False, error=str(exc))
    except Exception as exc:  # unreadable ledger or config: never spend blind
        return ToolResult(success=False, error=f"Budget check failed, {tool.name} not run: {exc!r}")
    result = None
    _covered.value = [tool, amount]
    try:
        result = call()
        return result
    finally:  # an exception may still have been billed
        _covered.value = outer
        cost = getattr(result, "cost_usd", None)
        actual = cost if isinstance(cost, (int, float)) and cost > 0 else amount
        ok = bool(getattr(result, "success", False))
        # A tool with a missing key or binary never reached the provider.
        if not ok and tool.get_status() == ToolStatus.UNAVAILABLE:
            actual = 0.0
        with _locked():
            _tracker().reconcile(entry, actual, success=ok)


if __name__ == "__main__":
    main()
