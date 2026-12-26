"""The budget gate in front of BaseTool.execute()."""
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


class Paid(BaseTool):
    name = "paid_fake"
    runtime = ToolRuntime.API

    def estimate_cost(self, inputs):
        return inputs["usd"]

    def execute(self, inputs):
        return ToolResult(success=True)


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


def test_unknown_cost_needs_an_approved_amount(monkeypatch):
    blocked = Unpriced().execute({})
    assert not blocked.success
    with pytest.raises(SystemExit):
        approve(blocked, monkeypatch)
    approve(blocked, monkeypatch, "--max-usd", "0.3")
    assert Unpriced().execute({}).success
    assert gate._tracker().budget_spent_usd == pytest.approx(0.3)
