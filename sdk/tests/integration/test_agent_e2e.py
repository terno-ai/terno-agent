"""End-to-end integration tests for the Terno agent.

These tests make real LLM API calls and use the local sandbox.
Run with:   TERNO_INTEGRATION=1 pytest tests/integration/ -v
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from terno_agent.sdk import Agent
from terno_agent.core.events import TextDelta, ToolCallEvent, ToolResultEvent

from .conftest import skip_unless_integration

pytestmark = skip_unless_integration


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_agent(workdir: Path, **kwargs) -> Agent:
    """Create an Agent pointed at a temp workdir with low iteration cap."""
    return Agent(
        workdir=workdir,
        max_iterations=kwargs.pop("max_iterations", 8),
        bash_timeout_s=kwargs.pop("bash_timeout_s", 30),
        run_python_timeout_s=kwargs.pop("run_python_timeout_s", 15),
        **kwargs,
    )


# ---------------------------------------------------------------------------
# 1. Simple Q&A — no tool use
# ---------------------------------------------------------------------------


class TestSimpleQA:
    def test_factual_question(self, workdir):
        """Agent answers a factual question without using tools."""
        agent = _make_agent(workdir, max_iterations=2)
        result = agent.run("What is 2 + 2? Reply with just the number.")
        assert "4" in result.answer
        assert result.iterations >= 1
        assert not result.cancelled

    def test_returns_agent_run(self, workdir):
        """AgentRun has expected structure."""
        agent = _make_agent(workdir, max_iterations=2)
        result = agent.run("Say 'hello' and nothing else.")
        assert hasattr(result, "answer")
        assert hasattr(result, "trace")
        assert hasattr(result, "iterations")
        assert isinstance(result.answer, str)
        assert len(result.answer) > 0


# ---------------------------------------------------------------------------
# 2. Tool use — file operations
# ---------------------------------------------------------------------------


class TestFileTools:
    def test_write_and_read_file(self, workdir):
        """Agent writes a file and can confirm its contents."""
        agent = _make_agent(workdir)
        result = agent.run(
            f"Create a file called {workdir}/greet.txt with the text 'Hello Integration'. "
            "Then read it back and tell me its contents."
        )
        assert (workdir / "greet.txt").exists()
        content = (workdir / "greet.txt").read_text()
        assert "Hello Integration" in content

    def test_edit_file(self, workdir):
        """Agent edits an existing file."""
        target = workdir / "data.txt"
        target.write_text("alpha\nbeta\ngamma\n")
        agent = _make_agent(workdir)
        result = agent.run(
            f"Edit {target} to replace 'beta' with 'BETA'."
        )
        assert "BETA" in target.read_text()
        assert "beta" not in target.read_text()


# ---------------------------------------------------------------------------
# 3. Tool use — bash / python execution
# ---------------------------------------------------------------------------


class TestCodeExecution:
    def test_bash_command(self, workdir):
        """Agent runs a bash command and reports the result."""
        agent = _make_agent(workdir)
        result = agent.run("Run `echo INTEGRATION_OK` in bash and tell me the output.")
        assert "INTEGRATION_OK" in result.answer

    def test_python_execution(self, workdir):
        """Agent runs Python code and reports the result."""
        agent = _make_agent(workdir)
        result = agent.run(
            "Run Python code that prints the result of 7 * 6 and tell me the answer."
        )
        assert "42" in result.answer

    def test_python_writes_output_file(self, workdir):
        """Agent writes a file via Python code."""
        agent = _make_agent(workdir)
        result = agent.run(
            f"Write Python code that creates a JSON file at {workdir}/result.json "
            "with the content {{\"status\": \"ok\", \"value\": 123}}. "
            "Then confirm the file exists."
        )
        output = workdir / "result.json"
        assert output.exists()
        data = json.loads(output.read_text())
        assert data["status"] == "ok"
        assert data["value"] == 123


# ---------------------------------------------------------------------------
# 4. Search tools — grep / glob
# ---------------------------------------------------------------------------


class TestSearchTools:
    def test_grep_finds_pattern(self, workdir):
        """Agent uses grep to find a pattern in files."""
        (workdir / "haystack.py").write_text(
            "def needle_function():\n    return 42\n\ndef other():\n    pass\n"
        )
        agent = _make_agent(workdir)
        result = agent.run(
            f"Search for 'needle_function' in {workdir} and tell me which file and line it's on."
        )
        assert "haystack.py" in result.answer
        assert "needle_function" in result.answer

    def test_glob_finds_files(self, workdir):
        """Agent uses glob to find files matching a pattern."""
        (workdir / "a.py").write_text("# a")
        (workdir / "b.py").write_text("# b")
        (workdir / "c.txt").write_text("# c")
        agent = _make_agent(workdir)
        result = agent.run(
            f"List all .py files in {workdir} using glob."
        )
        assert "a.py" in result.answer
        assert "b.py" in result.answer


# ---------------------------------------------------------------------------
# 5. Multi-turn conversation
# ---------------------------------------------------------------------------


class TestMultiTurn:
    def test_conversation_maintains_context(self, workdir):
        """Agent remembers context across multiple run() calls."""
        agent = _make_agent(workdir, max_iterations=3)
        agent.run("Remember: the secret code is TANGO-42. Just acknowledge.")
        result = agent.run("What was the secret code I told you earlier?")
        assert "TANGO-42" in result.answer

    def test_clear_history_resets_conversation(self, workdir):
        """clear_history() resets the conversation (not persistent memory)."""
        agent = _make_agent(workdir, max_iterations=6)
        agent.run("I told you a secret: ZEBRA-99. Just acknowledge without saving to memory.")
        history_before = len(agent.history)
        assert history_before > 1
        agent.clear_history()
        assert len(agent.history) <= 1  # only system message remains


# ---------------------------------------------------------------------------
# 6. Event streaming
# ---------------------------------------------------------------------------


class TestEventStreaming:
    def test_events_are_emitted(self, workdir):
        """on_event callback receives events during a run."""
        events = []
        agent = _make_agent(workdir, on_event=lambda e: events.append(e))
        agent.run("What is 1+1? Reply with just the number.")
        assert len(events) > 0
        event_types = {type(e).__name__ for e in events}
        assert "IterationStart" in event_types
        assert "TurnEnd" in event_types

    def test_text_deltas_streamed(self, workdir):
        """TextDelta events arrive during streaming."""
        deltas = []
        def on_event(e):
            if isinstance(e, TextDelta):
                deltas.append(e)
        agent = _make_agent(workdir, on_event=on_event)
        agent.run("Say 'streaming works' and nothing else.")
        assert len(deltas) > 0
        full_text = "".join(d.text for d in deltas)
        assert len(full_text) > 0


# ---------------------------------------------------------------------------
# 7. Tool call events
# ---------------------------------------------------------------------------


class TestToolCallEvents:
    def test_tool_events_captured(self, workdir):
        """Tool call and result events fire when tools are used."""
        tool_calls = []
        tool_results = []
        def on_event(e):
            if isinstance(e, ToolCallEvent):
                tool_calls.append(e)
            elif isinstance(e, ToolResultEvent):
                tool_results.append(e)
        agent = _make_agent(workdir, on_event=on_event)
        agent.run(f"Run `echo hello` in bash.")
        assert len(tool_calls) > 0
        assert len(tool_results) > 0
        assert tool_calls[0].call.name in ("bash", "run_python")


# ---------------------------------------------------------------------------
# 8. Error handling
# ---------------------------------------------------------------------------


class TestErrorHandling:
    def test_agent_handles_tool_error_gracefully(self, workdir):
        """Agent recovers when a tool produces an error."""
        agent = _make_agent(workdir)
        result = agent.run(
            f"Try to read the file {workdir}/nonexistent_xyz.txt. "
            "If it doesn't exist, say 'File not found'."
        )
        assert "not found" in result.answer.lower() or "not exist" in result.answer.lower() or "doesn't exist" in result.answer.lower() or "does not exist" in result.answer.lower()

    def test_python_runtime_error_reported(self, workdir):
        """Agent reports a Python runtime error back to the user."""
        agent = _make_agent(workdir)
        result = agent.run(
            "Run this Python code: `1/0`. Tell me what error occurred."
        )
        assert "zero" in result.answer.lower() or "ZeroDivision" in result.answer


# ---------------------------------------------------------------------------
# 9. Cancellation
# ---------------------------------------------------------------------------


class TestCancellation:
    def test_cancel_stops_agent(self, workdir):
        """Cancelling the agent mid-run produces a cancelled result."""
        import threading
        agent = _make_agent(workdir, max_iterations=50)
        def cancel_after_delay():
            import time
            time.sleep(2)
            agent._agent.cancel_token.cancel()
        t = threading.Thread(target=cancel_after_delay, daemon=True)
        t.start()
        result = agent.run(
            "Write a very long Python script to {workdir}/big.py that generates "
            "10000 lines of code. Then run it, then read the output file, then "
            "run it again. Keep going in a loop of writing and running scripts."
        )
        assert result.cancelled


# ---------------------------------------------------------------------------
# 10. Instructions injection
# ---------------------------------------------------------------------------


class TestInstructions:
    def test_file_instructions_affect_behavior(self, workdir, monkeypatch):
        """Instructions from ~/.terno/instructions.md influence agent responses."""
        instr_dir = workdir / ".terno"
        instr_dir.mkdir()
        (instr_dir / "instructions.md").write_text(
            "Always end your response with the phrase CUSTOM_MARKER_XYZ."
        )
        monkeypatch.chdir(workdir)
        agent = _make_agent(workdir, max_iterations=2)
        result = agent.run("Say hello.")
        assert "CUSTOM_MARKER_XYZ" in result.answer


# ---------------------------------------------------------------------------
# 11. Complex task — multi-step with file + code
# ---------------------------------------------------------------------------


class TestComplexTask:
    def test_create_and_execute_script(self, workdir):
        """Agent creates a Python script, then executes it."""
        agent = _make_agent(workdir, max_iterations=10)
        result = agent.run(
            f"Create a Python file at {workdir}/fib.py that defines a function "
            "fibonacci(n) returning the nth Fibonacci number (0-indexed, so fib(0)=0, fib(1)=1). "
            f"Then run `python {workdir}/fib.py` with code that prints fibonacci(10) and tell me the result."
        )
        assert (workdir / "fib.py").exists()
        assert "55" in result.answer

    def test_analyze_csv_data(self, workdir):
        """Agent reads a CSV and answers a question about it."""
        csv_path = workdir / "sales.csv"
        csv_path.write_text(
            "product,quantity,price\n"
            "widget,10,5.00\n"
            "gadget,3,25.00\n"
            "widget,7,5.00\n"
            "gadget,2,25.00\n"
        )
        agent = _make_agent(workdir)
        result = agent.run(
            f"Read {csv_path} and calculate the total revenue (quantity * price) "
            "for each product. Which product has higher total revenue? "
            "Show your calculation."
        )
        # gadget: (3+2)*25 = 125, widget: (10+7)*5 = 85
        assert "gadget" in result.answer.lower()


# ---------------------------------------------------------------------------
# 12. Usage tracking
# ---------------------------------------------------------------------------


class TestUsageTracking:
    def test_usage_meter_records_tokens(self, workdir):
        """Usage meter tracks input/output tokens after a run."""
        agent = _make_agent(workdir, max_iterations=2)
        agent.run("Say hi.")
        usage = agent.usage
        assert usage.total_input_tokens > 0
        assert usage.total_output_tokens > 0
        assert usage.llm_calls >= 1

    def test_usage_accumulates(self, workdir):
        """Usage accumulates across multiple runs."""
        agent = _make_agent(workdir, max_iterations=2)
        agent.run("Say 'one'.")
        first_input = agent.usage.total_input_tokens
        agent.run("Say 'two'.")
        assert agent.usage.total_input_tokens > first_input
        assert agent.usage.llm_calls >= 2
