"""The budget gate in front of BaseTool.execute()."""
import json
import re
import subprocess
import sys
import threading
from pathlib import Path

import pytest

import lib.budget_gate as gate
from tools.base_tool import BaseTool, ToolResult, ToolRuntime


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "LEDGER", tmp_path / "budget_ledger.json")
    init(monkeypatch)


class Paid(BaseTool):
    name = "paid_fake"
    runtime = ToolRuntime.API

    def estimate_cost(self, inputs):
        return inputs["usd"]

    def execute(self, inputs):
        return ToolResult(success=True)


def test_missing_ledger_blocks_paid_but_not_free():
    gate.LEDGER.unlink()
    result = Paid().execute({"usd": 0.1})
    assert not result.success
    assert "only if no ledger ever existed" in result.error and "restore a backup" in result.error
    assert not gate.LEDGER.exists()
    assert Paid().execute({"usd": 0}).success


def init(monkeypatch):
    monkeypatch.setattr("sys.argv", ["budget_gate", "init"])
    gate.main()


def test_init_creates_an_empty_valid_ledger(monkeypatch):
    gate.LEDGER.unlink()
    init(monkeypatch)
    assert json.loads(gate.LEDGER.read_text())["entries"] == []
    assert Paid().execute({"usd": 0.4}).success


@pytest.mark.parametrize("content", [b'{"entries": []}\r\n', b"{not json", b""])
def test_init_refuses_any_existing_ledger(monkeypatch, content):
    gate.LEDGER.write_bytes(content)
    with pytest.raises(SystemExit) as refused:
        init(monkeypatch)
    assert refused.value.code != 0
    assert gate.LEDGER.read_bytes() == content


def test_within_limits_runs_and_is_charged():
    assert Paid().execute({"usd": 0.4}).success
    assert gate._tracker().budget_spent_usd == pytest.approx(0.4)


def test_over_budget_is_blocked_before_the_call():
    for i in range(18):  # 18 * 0.50 = the $9 usable out of $10
        assert Paid().execute({"usd": 0.5, "n": i}).success
    result = Paid().execute({"usd": 0.5, "n": 99})
    assert not result.success and "exceeds usable budget" in result.error


def approve(result, monkeypatch, *extra):
    request_id = re.search(r"approve (\w+)", result.error).group(1)
    monkeypatch.setattr("sys.argv", ["budget_gate", "approve", request_id, *extra])
    gate.main()


def test_approval_covers_that_call_once(monkeypatch):
    blocked = Paid().execute({"usd": 20.0})
    assert not blocked.success
    approve(blocked, monkeypatch)
    assert not Paid().execute({"usd": 20.0, "other": 1}).success
    assert Paid().execute({"usd": 20.0}).success
    assert not Paid().execute({"usd": 20.0}).success


def test_concurrent_calls_cannot_overshoot():
    results = []
    threads = [
        threading.Thread(target=lambda i=i: results.append(Paid().execute({"usd": 0.5, "n": i})))
        for i in range(30)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sum(r.success for r in results) == 18
    assert gate._tracker().budget_spent_usd == pytest.approx(9.0)


def test_broken_ledger_blocks_paid_but_not_free():
    gate.LEDGER.write_text("{not json", encoding="utf-8")
    result = Paid().execute({"usd": 0.1})
    assert not result.success and "Budget check failed" in result.error
    assert Paid().execute({"usd": 0}).success


ENTRY = {"id": "a", "tool": "t", "status": "completed",
         "estimated_usd": 1.0, "reserved_usd": 0.0, "actual_usd": 1.0}


def ledger_with(entry=ENTRY, **top):
    return json.dumps({"version": "1.0", "entries": [entry], **top})


INVALID_LEDGERS = {
    "empty_object": "{}",
    "not_an_object": "[]",
    "entries_not_a_list": '{"entries": {}}',
    "entry_not_an_object": '{"entries": [1]}',
    "unknown_status": ledger_with({**ENTRY, "status": "done"}),
    "spent_above_entries": ledger_with(budget_spent_usd=5.0),
    **{
        f"{field}_{label}": ledger_with({**ENTRY, field: bad})
        for field in ("estimated_usd", "reserved_usd", "actual_usd")
        for label, bad in [("negative", -1), ("text", "1"), ("bool", True),
                           ("nan", float("nan"))]
    },
    **{
        f"{field}_missing": ledger_with({k: v for k, v in ENTRY.items() if k != field})
        for field in ("estimated_usd", "reserved_usd", "actual_usd")
    },
}


@pytest.mark.parametrize("content", INVALID_LEDGERS.values(), ids=INVALID_LEDGERS.keys())
def test_invalid_ledger_blocks_paid_and_is_not_rewritten(content):
    gate.LEDGER.write_text(content, encoding="utf-8")
    before = gate.LEDGER.read_bytes()
    result = Paid().execute({"usd": 0.1})
    assert not result.success and "invalid budget ledger" in result.error
    assert gate.LEDGER.read_bytes() == before
    assert Paid().execute({"usd": 0}).success


def test_status_rejects_an_invalid_ledger(monkeypatch):
    gate.LEDGER.write_text("{}", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["budget_gate", "status"])
    with pytest.raises(ValueError, match="invalid budget ledger"):
        gate.main()
    assert gate.LEDGER.read_text() == "{}"


def test_history_is_kept_and_counts_against_the_cap():
    old = {**ENTRY, "estimated_usd": 8.8, "actual_usd": 8.8}
    gate.LEDGER.write_text(ledger_with(old, budget_spent_usd=8.8), encoding="utf-8")
    assert not Paid().execute({"usd": 0.5}).success
    assert Paid().execute({"usd": 0.1}).success
    entries = json.loads(gate.LEDGER.read_text())["entries"]
    assert entries[0] == old
    assert gate._tracker().budget_spent_usd == pytest.approx(8.9)


@pytest.mark.parametrize("content", [b"", ledger_with().encode()[:40], b"\xff\xfe\x00"],
                         ids=["empty", "truncated", "undecodable"])
def test_damaged_ledger_blocks_without_overwrite(content):
    gate.LEDGER.write_bytes(content)
    result = Paid().execute({"usd": 0.1})
    assert not result.success and "Budget check failed" in result.error
    assert gate.LEDGER.read_bytes() == content


def test_unreadable_ledger_blocks_without_overwrite(monkeypatch):
    before = gate.LEDGER.read_bytes()
    read_text = Path.read_text

    def deny(path, *args, **kwargs):
        if path == gate.LEDGER:
            raise PermissionError("denied")
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", deny)
    result = Paid().execute({"usd": 0.1})
    assert not result.success and "PermissionError" in result.error
    assert gate.LEDGER.read_bytes() == before


def test_failing_ledger_write_blocks_the_call(monkeypatch):
    before = gate.LEDGER.read_bytes()
    ran = []

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr("tools.cost_tracker.write_json_atomic", fail)
    monkeypatch.setattr(Paid, "estimate_cost", lambda self, inputs: ran.append("priced") or 0.1)

    class Spy(Paid):
        def execute(self, inputs):
            ran.append("called")
            return ToolResult(success=True)

    result = Spy().execute({})
    assert not result.success and "disk full" in result.error
    assert ran == ["priced"]
    assert gate.LEDGER.read_bytes() == before


class Selector(Paid):
    name = "selector_fake"
    provider = "selector"

    def execute(self, inputs):
        return Paid().execute(inputs)


class Wrapper(Paid):
    name = "wrapper_fake"

    def execute(self, inputs):
        return Paid().execute(inputs)


@pytest.mark.parametrize("outer", [Selector, Wrapper])
def test_delegation_is_charged_once(outer):
    assert outer().execute({"usd": 0.4}).success
    assert gate._tracker().budget_spent_usd == pytest.approx(0.4)


class Previewable(Paid):
    name = "previewable_fake"
    input_schema = {"properties": {"dry_run": {"type": "boolean"}}}


def test_declared_dry_run_is_not_charged():
    assert Previewable().execute({"usd": 20.0, "dry_run": True}).success
    assert not Paid().execute({"usd": 20.0, "dry_run": True}).success  # undeclared


def test_command_line_shows_pending_requests():
    result = Paid().execute({"usd": 20.0})
    request_id = re.search(r"approve (\w+)", result.error).group(1)
    code = (
        "import runpy, sys, pathlib, lib.budget_gate as g\n"
        f"g.LEDGER = pathlib.Path({str(gate.LEDGER)!r}); sys.argv = ['x', 'status']; g.main()"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert request_id in done.stdout, done.stderr
    assert '__name__ == "__main__"' in (ROOT / "lib" / "budget_gate.py").read_text()


def test_every_api_tool_declares_its_cost():
    from tools.tool_registry import registry

    registry.ensure_discovered()
    missing = [
        name for name, tool in registry._tools.items()
        if tool.runtime in (ToolRuntime.API, ToolRuntime.HYBRID) and tool.provider != "selector"
        and type(tool).estimate_cost is BaseTool.estimate_cost
    ]
    assert missing == []


class Boom(Paid):
    name = "boom_fake"

    def execute(self, inputs):
        raise RuntimeError("provider failed")


def test_a_failing_call_is_still_charged():
    with pytest.raises(RuntimeError):
        Boom().execute({"usd": 0.4})
    assert gate._tracker().budget_spent_usd == pytest.approx(0.4)


class Unpriced(BaseTool):
    name = "unpriced_fake"
    runtime = ToolRuntime.API

    def execute(self, inputs):
        return ToolResult(success=True)


def test_unknown_cost_on_a_missing_ledger_creates_no_file():
    gate.LEDGER.unlink()
    result = Unpriced().execute({})
    assert not result.success and "restore a backup" in result.error
    assert not gate.LEDGER.exists()
    assert not gate.LEDGER.with_name("budget_approvals.json").exists()


def test_unknown_cost_needs_an_approved_amount(monkeypatch):
    blocked = Unpriced().execute({})
    assert not blocked.success
    with pytest.raises(SystemExit):
        approve(blocked, monkeypatch)
    approve(blocked, monkeypatch, "--max-usd", "0.3")
    assert Unpriced().execute({}).success
    assert gate._tracker().budget_spent_usd == pytest.approx(0.3)
