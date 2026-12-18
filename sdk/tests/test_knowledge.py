"""Tests for knowledge extraction modules: base, cli, phases/validation, context, store."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from terno_agent.knowledge.base import Phase, PhaseResult, Task, TaskResult, TaskStatus
from terno_agent.knowledge.context import PhaseContext, TaskContext
from terno_agent.knowledge.prompts import PromptChannel, PromptOption, UserPrompt, UserResponse
from terno_agent.knowledge.store import InMemoryStore


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

class _OkTask(Task):
    name = "ok"

    async def run(self, ctx: TaskContext) -> TaskResult:
        return TaskResult(task=self.name, status=TaskStatus.COMPLETED, output={"v": 1})


class _FailTask(Task):
    name = "fail"

    async def run(self, ctx: TaskContext) -> TaskResult:
        raise RuntimeError("boom")


class _DependentTask(Task):
    name = "dep"
    depends_on = ("ok",)

    async def run(self, ctx: TaskContext) -> TaskResult:
        return TaskResult(task=self.name, status=TaskStatus.COMPLETED)


class _DependsOnFailTask(Task):
    name = "after_fail"
    depends_on = ("fail",)

    async def run(self, ctx: TaskContext) -> TaskResult:
        return TaskResult(task=self.name, status=TaskStatus.COMPLETED)


def _make_phase_ctx() -> PhaseContext:
    return PhaseContext(
        db=None,
        llm=None,
        store=InMemoryStore(),
        channel=PromptChannel(),
    )


# ---------------------------------------------------------------------------
# TaskResult / PhaseResult
# ---------------------------------------------------------------------------


def test_task_result_fields():
    r = TaskResult(task="t1", status=TaskStatus.COMPLETED, output={"k": "v"})
    assert r.task == "t1"
    assert r.status is TaskStatus.COMPLETED
    assert r.output == {"k": "v"}
    assert r.error is None


def test_task_result_error():
    r = TaskResult(task="t1", status=TaskStatus.FAILED, error="oops")
    assert r.error == "oops"


def test_phase_result_ok_all_pass():
    pr = PhaseResult(
        phase="p",
        tasks=[
            TaskResult(task="a", status=TaskStatus.COMPLETED),
            TaskResult(task="b", status=TaskStatus.SKIPPED),
        ],
    )
    assert pr.ok is True


def test_phase_result_ok_has_failure():
    pr = PhaseResult(
        phase="p",
        tasks=[
            TaskResult(task="a", status=TaskStatus.COMPLETED),
            TaskResult(task="b", status=TaskStatus.FAILED),
        ],
    )
    assert pr.ok is False


def test_phase_result_ok_empty():
    assert PhaseResult(phase="x").ok is True


# ---------------------------------------------------------------------------
# Phase.run — single task, success
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_phase_runs_single_task():
    phase = Phase(tasks=[_OkTask()])
    phase.name = "test_phase"
    ctx = _make_phase_ctx()
    result = await phase.run(ctx)
    assert result.phase == "test_phase"
    assert len(result.tasks) == 1
    assert result.tasks[0].status is TaskStatus.COMPLETED
    assert result.tasks[0].output == {"v": 1}


# ---------------------------------------------------------------------------
# Phase.run — task that raises -> FAILED
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_phase_handles_exception():
    phase = Phase(tasks=[_FailTask()])
    phase.name = "p"
    result = await phase.run(_make_phase_ctx())
    assert len(result.tasks) == 1
    assert result.tasks[0].status is TaskStatus.FAILED
    assert "boom" in result.tasks[0].error


# ---------------------------------------------------------------------------
# Phase.run — dependency ordering
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_phase_dependency_ordering():
    phase = Phase(tasks=[_DependentTask(), _OkTask()])
    phase.name = "p"
    result = await phase.run(_make_phase_ctx())
    assert len(result.tasks) == 2
    assert all(t.status is TaskStatus.COMPLETED for t in result.tasks)


# ---------------------------------------------------------------------------
# Phase.run — dependent task skipped when upstream fails
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_phase_skips_downstream_on_failure():
    phase = Phase(tasks=[_FailTask(), _DependsOnFailTask()])
    phase.name = "p"
    result = await phase.run(_make_phase_ctx())
    assert len(result.tasks) == 2
    statuses = {t.task: t.status for t in result.tasks}
    assert statuses["fail"] is TaskStatus.FAILED
    assert statuses["after_fail"] is TaskStatus.SKIPPED


# ---------------------------------------------------------------------------
# Phase.build_tasks default
# ---------------------------------------------------------------------------


def test_phase_build_tasks_default():
    phase = Phase()
    assert phase.tasks == []


# ---------------------------------------------------------------------------
# TaskContext accessors
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_task_context_accessors():
    store = InMemoryStore()
    pctx = PhaseContext(db=MagicMock(), llm=MagicMock(), store=store, channel=PromptChannel())
    tctx = TaskContext(phase=pctx, phase_name="p", task_name="t")
    assert tctx.db is pctx.db
    assert tctx.llm is pctx.llm
    assert tctx.store is store


@pytest.mark.asyncio
async def test_task_context_ask():
    channel = PromptChannel()
    pctx = PhaseContext(db=None, llm=None, store=InMemoryStore(), channel=channel)
    tctx = TaskContext(phase=pctx, phase_name="p", task_name="t")
    prompt = UserPrompt.new(
        phase="p", task="t", question="Pick one",
        options=[PromptOption(label="A", value="a")],
    )

    async def _submit():
        await asyncio.sleep(0.01)
        channel.submit(UserResponse(prompt_id=prompt.id, selected=("a",)))

    asyncio.get_event_loop().create_task(_submit())
    resp = await tctx.ask(prompt)
    assert resp.selected == ("a",)


# ---------------------------------------------------------------------------
# InMemoryStore
# ---------------------------------------------------------------------------


def test_in_memory_store_write_org_prompt():
    s = InMemoryStore()
    s.write_org_prompt("hello")
    assert s.org_prompt == "hello"
    s.write_org_prompt("replaced")
    assert s.org_prompt == "replaced"


def test_in_memory_store_append_org_prompt():
    s = InMemoryStore()
    s.write_org_prompt("first")
    s.append_org_prompt("second")
    assert s.org_prompt == "first\n\nsecond"


def test_in_memory_store_upsert_dbi_model():
    s = InMemoryStore()
    s.upsert_dbi_model("users", {"columns": 5})
    s.upsert_dbi_model("users", {"rows": 100})
    assert s.dbi_models["users"] == {"columns": 5, "rows": 100}


def test_in_memory_store_write_description():
    s = InMemoryStore()
    s.write_description("users.id", "primary key")
    assert s.descriptions["users.id"] == "primary key"


def test_in_memory_store_write_embedding():
    s = InMemoryStore()
    s.write_embedding("key", "value", [0.1, 0.2])
    assert len(s.embeddings) == 1
    assert s.embeddings[0]["vector"] == [0.1, 0.2]


def test_in_memory_store_write_example():
    s = InMemoryStore()
    s.write_example("how many?", "SELECT COUNT(*)", "42")
    assert len(s.examples) == 1
    assert s.examples[0]["question"] == "how many?"


def test_in_memory_store_protocol():
    from terno_agent.knowledge.store import KnowledgeStore
    assert isinstance(InMemoryStore(), KnowledgeStore)


# ---------------------------------------------------------------------------
# PromptChannel
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_prompt_channel_roundtrip():
    ch = PromptChannel()
    prompt = UserPrompt.new(
        phase="p", task="t", question="Q?",
        options=[PromptOption(label="X", value="x")],
    )

    async def _produce():
        await ch.ask(prompt)

    task = asyncio.create_task(_produce())
    got = await ch.next_prompt()
    assert got.id == prompt.id
    ch.submit(UserResponse(prompt_id=prompt.id, selected=("x",)))
    await task
    assert ch.pending_count == 0


@pytest.mark.asyncio
async def test_prompt_channel_submit_unknown_id():
    ch = PromptChannel()
    ch.submit(UserResponse(prompt_id="unknown"))
    assert ch.pending_count == 0


# ---------------------------------------------------------------------------
# cli — _render_prompt, _parse_selection, _print_report
# ---------------------------------------------------------------------------


def test_render_prompt(capsys):
    from terno_agent.knowledge.cli import _render_prompt
    from rich.console import Console

    console = Console(force_terminal=False, width=80)
    prompt = UserPrompt.new(
        phase="org_context", task="t1", question="Choose one",
        options=[
            PromptOption(label="Opt1", value="1", description="desc1"),
            PromptOption(label="Opt2", value="2"),
        ],
        multi_select=False,
        allow_text=True,
        text_label="notes",
    )
    _render_prompt(console, prompt)


def test_render_prompt_multi_select():
    from terno_agent.knowledge.cli import _render_prompt
    from rich.console import Console

    console = Console(force_terminal=False, width=80)
    prompt = UserPrompt.new(
        phase="schema_crawl", task="t1", question="Choose many",
        options=[PromptOption(label="A", value="a"), PromptOption(label="B", value="b")],
        multi_select=True,
        allow_text=False,
    )
    _render_prompt(console, prompt)


def test_parse_selection_empty():
    from terno_agent.knowledge.cli import _parse_selection

    prompt = UserPrompt.new(
        phase="p", task="t", question="Q",
        options=[PromptOption(label="A", value="a")],
    )
    assert _parse_selection(prompt, "") == ()
    assert _parse_selection(prompt, "   ") == ()


def test_parse_selection_valid():
    from terno_agent.knowledge.cli import _parse_selection

    prompt = UserPrompt.new(
        phase="p", task="t", question="Q",
        options=[
            PromptOption(label="A", value="a"),
            PromptOption(label="B", value="b"),
            PromptOption(label="C", value="c"),
        ],
    )
    assert _parse_selection(prompt, "1,3") == ("a", "c")


def test_parse_selection_out_of_range():
    from terno_agent.knowledge.cli import _parse_selection

    prompt = UserPrompt.new(
        phase="p", task="t", question="Q",
        options=[PromptOption(label="A", value="a")],
    )
    assert _parse_selection(prompt, "0,5,abc") == ()


def test_parse_selection_non_numeric():
    from terno_agent.knowledge.cli import _parse_selection

    prompt = UserPrompt.new(
        phase="p", task="t", question="Q",
        options=[PromptOption(label="A", value="a")],
    )
    assert _parse_selection(prompt, "foo,bar") == ()


def test_print_report():
    from terno_agent.knowledge.cli import _print_report
    from terno_agent.knowledge.runner import KnowledgeReport
    from rich.console import Console

    report = KnowledgeReport(
        phases=[
            PhaseResult(
                phase="org_context",
                tasks=[
                    TaskResult(task="t1", status=TaskStatus.COMPLETED),
                    TaskResult(task="t2", status=TaskStatus.FAILED, error="oops"),
                ],
            )
        ]
    )
    console = Console(force_terminal=False, width=80)
    _print_report(console, report)


@pytest.mark.asyncio
async def test_run_knowledge_extraction_no_db():
    from terno_agent.config import Config
    from terno_agent.core.exceptions import ConfigError
    from terno_agent.knowledge.cli import run_knowledge_extraction

    cfg = Config(llm_api_key="test-key", database_url="")
    with pytest.raises(ConfigError, match="TERNO_DATABASE_URL is required"):
        await run_knowledge_extraction(config=cfg, require_database=True)


@pytest.mark.asyncio
async def test_run_knowledge_extraction_db_removed():
    from terno_agent.config import Config
    from terno_agent.core.exceptions import ConfigError
    from terno_agent.knowledge.cli import run_knowledge_extraction

    cfg = Config(llm_api_key="test-key", database_url="sqlite:///test.db")
    with pytest.raises(ConfigError, match="no longer available"):
        await run_knowledge_extraction(config=cfg, require_database=True)


# ---------------------------------------------------------------------------
# phases/validation — Tier enum
# ---------------------------------------------------------------------------


def test_tier_values():
    from terno_agent.knowledge.phases.validation import Tier

    assert Tier.LOOKUP == 1
    assert Tier.JOIN == 2
    assert Tier.TIME_SERIES == 3
    assert Tier.COMPARATIVE == 4
    assert Tier.DIAGNOSTIC == 5


# ---------------------------------------------------------------------------
# phases/validation — QuestionGenerationTask
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_question_generation_task():
    from terno_agent.knowledge.phases.validation import QuestionGenerationTask

    store = InMemoryStore()
    pctx = PhaseContext(db=None, llm=None, store=store, channel=PromptChannel())
    pctx.schema_ready.set()
    pctx.descriptions_ready.set()
    tctx = TaskContext(phase=pctx, phase_name="validation", task_name="question_generation")
    task = QuestionGenerationTask()
    result = await task.run(tctx)
    assert result.status is TaskStatus.COMPLETED
    assert result.output["count"] == 0
    assert "questions" in pctx.artifacts


# ---------------------------------------------------------------------------
# phases/validation — SQLValidationTask (no questions → trivial)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sql_validation_no_questions():
    from terno_agent.knowledge.phases.validation import SQLValidationTask

    store = InMemoryStore()
    pctx = PhaseContext(db=None, llm=None, store=store, channel=PromptChannel())
    pctx.artifacts["questions"] = []
    tctx = TaskContext(phase=pctx, phase_name="validation", task_name="sql_validation")
    task = SQLValidationTask()
    result = await task.run(tctx)
    assert result.status is TaskStatus.COMPLETED
    assert result.output["saved_examples"] == 0


# ---------------------------------------------------------------------------
# phases/validation — SQLValidationTask with questions
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sql_validation_with_questions():
    from terno_agent.knowledge.phases.validation import (
        GeneratedQuestion,
        SQLValidationTask,
        Tier,
    )

    store = InMemoryStore()
    channel = PromptChannel()
    pctx = PhaseContext(db=None, llm=None, store=store, channel=channel)
    q = GeneratedQuestion(tier=Tier.LOOKUP, text="How many users?")
    pctx.artifacts["questions"] = [q]
    tctx = TaskContext(phase=pctx, phase_name="validation", task_name="sql_validation")
    task = SQLValidationTask()

    async def _responder():
        prompt = await channel.next_prompt()
        channel.submit(UserResponse(prompt_id=prompt.id, selected=("0",), text="good"))

    asyncio.get_event_loop().create_task(_responder())
    result = await task.run(tctx)
    assert result.status is TaskStatus.COMPLETED


# ---------------------------------------------------------------------------
# phases/validation — ValidationPhase.build_tasks
# ---------------------------------------------------------------------------


def test_validation_phase_build_tasks():
    from terno_agent.knowledge.phases.validation import ValidationPhase

    phase = ValidationPhase()
    assert len(phase.tasks) == 2
    names = [t.name for t in phase.tasks]
    assert "question_generation" in names
    assert "sql_validation" in names


# ---------------------------------------------------------------------------
# phases/validation — _one_approach stub
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_one_approach_returns_empty():
    from terno_agent.knowledge.phases.validation import (
        GeneratedQuestion,
        SQLValidationTask,
        Tier,
    )

    task = SQLValidationTask()
    q = GeneratedQuestion(tier=Tier.LOOKUP, text="test")
    result = await task._one_approach(MagicMock(), q, 0)
    assert result == ("", "")


# ---------------------------------------------------------------------------
# phases/schema_crawl — task stubs
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fetch_schema_task():
    from terno_agent.knowledge.phases.schema_crawl import FetchSchemaTask

    store = InMemoryStore()
    pctx = PhaseContext(db=None, llm=None, store=store, channel=PromptChannel())
    tctx = TaskContext(phase=pctx, phase_name="schema_crawl", task_name="fetch_schema")
    task = FetchSchemaTask()
    result = await task.run(tctx)
    assert result.status is TaskStatus.COMPLETED
    assert "schema" in pctx.artifacts
    assert pctx.schema_ready.is_set()


@pytest.mark.asyncio
async def test_pii_detection_task():
    from terno_agent.knowledge.phases.schema_crawl import PIIDetectionTask

    channel = PromptChannel()
    pctx = PhaseContext(db=None, llm=None, store=InMemoryStore(), channel=channel)
    tctx = TaskContext(phase=pctx, phase_name="schema_crawl", task_name="pii_detection")
    task = PIIDetectionTask()

    async def _responder():
        prompt = await channel.next_prompt()
        channel.submit(UserResponse(prompt_id=prompt.id, selected=("users.email",)))

    asyncio.get_event_loop().create_task(_responder())
    result = await task.run(tctx)
    assert result.status is TaskStatus.COMPLETED
    assert "masked" in result.output


@pytest.mark.asyncio
async def test_profiling_task():
    from terno_agent.knowledge.phases.schema_crawl import ProfilingTask

    pctx = PhaseContext(db=None, llm=None, store=InMemoryStore(), channel=PromptChannel())
    tctx = TaskContext(phase=pctx, phase_name="schema_crawl", task_name="profiling")
    task = ProfilingTask()
    result = await task.run(tctx)
    assert result.status is TaskStatus.COMPLETED


@pytest.mark.asyncio
async def test_relationship_discovery_task():
    from terno_agent.knowledge.phases.schema_crawl import RelationshipDiscoveryTask

    pctx = PhaseContext(db=None, llm=None, store=InMemoryStore(), channel=PromptChannel())
    tctx = TaskContext(phase=pctx, phase_name="schema_crawl", task_name="relationship_discovery")
    task = RelationshipDiscoveryTask()
    result = await task.run(tctx)
    assert result.status is TaskStatus.COMPLETED
    assert result.output["candidates"] == 0


@pytest.mark.asyncio
async def test_find_enums_task():
    from terno_agent.knowledge.phases.schema_crawl import FindEnumsTask

    channel = PromptChannel()
    pctx = PhaseContext(db=None, llm=None, store=InMemoryStore(), channel=channel)
    tctx = TaskContext(phase=pctx, phase_name="schema_crawl", task_name="find_enums")
    task = FindEnumsTask()

    async def _responder():
        prompt = await channel.next_prompt()
        channel.submit(UserResponse(prompt_id=prompt.id, selected=("pending",)))

    asyncio.get_event_loop().create_task(_responder())
    result = await task.run(tctx)
    assert result.status is TaskStatus.COMPLETED


@pytest.mark.asyncio
async def test_staleness_task():
    from terno_agent.knowledge.phases.schema_crawl import StalenessTask

    pctx = PhaseContext(db=None, llm=None, store=InMemoryStore(), channel=PromptChannel())
    tctx = TaskContext(phase=pctx, phase_name="schema_crawl", task_name="staleness")
    task = StalenessTask()
    result = await task.run(tctx)
    assert result.status is TaskStatus.COMPLETED


def test_schema_crawl_phase_build_tasks():
    from terno_agent.knowledge.phases.schema_crawl import SchemaCrawlPhase

    phase = SchemaCrawlPhase()
    assert len(phase.tasks) == 6
    names = [t.name for t in phase.tasks]
    assert "fetch_schema" in names
    assert "pii_detection" in names
    assert "staleness" in names


# ---------------------------------------------------------------------------
# phases/org_context — task stubs
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_web_search_task():
    from terno_agent.knowledge.phases.org_context import WebSearchTask

    pctx = PhaseContext(db=None, llm=None, store=InMemoryStore(), channel=PromptChannel())
    tctx = TaskContext(phase=pctx, phase_name="org_context", task_name="web_search")
    task = WebSearchTask()
    result = await task.run(tctx)
    assert result.status is TaskStatus.COMPLETED
    assert "org_web_draft" in pctx.artifacts


@pytest.mark.asyncio
async def test_follow_up_questions_task():
    from terno_agent.knowledge.phases.org_context import FollowUpQuestionsTask

    channel = PromptChannel()
    pctx = PhaseContext(db=None, llm=None, store=InMemoryStore(), channel=channel)
    tctx = TaskContext(phase=pctx, phase_name="org_context", task_name="follow_up")
    task = FollowUpQuestionsTask()

    async def _responder():
        prompt = await channel.next_prompt()
        channel.submit(UserResponse(prompt_id=prompt.id, selected=("b2b_saas",), text="fintech"))

    asyncio.get_event_loop().create_task(_responder())
    result = await task.run(tctx)
    assert result.status is TaskStatus.COMPLETED
    assert "org_follow_up" in pctx.artifacts


@pytest.mark.asyncio
async def test_build_org_prompt_task():
    from terno_agent.knowledge.phases.org_context import BuildOrgPromptTask

    store = InMemoryStore()
    pctx = PhaseContext(db=None, llm=None, store=store, channel=PromptChannel())
    pctx.artifacts["org_web_draft"] = ""
    tctx = TaskContext(phase=pctx, phase_name="org_context", task_name="build_org_prompt")
    task = BuildOrgPromptTask()
    result = await task.run(tctx)
    assert result.status is TaskStatus.COMPLETED
    assert pctx.org_prompt_ready.is_set()


def test_org_context_phase_build_tasks():
    from terno_agent.knowledge.phases.org_context import OrgContextPhase

    phase = OrgContextPhase()
    assert len(phase.tasks) == 3


# ---------------------------------------------------------------------------
# phases/annotation — task stubs
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_descriptions_task():
    from terno_agent.knowledge.phases.annotation import DescriptionsTask

    channel = PromptChannel()
    store = InMemoryStore()
    pctx = PhaseContext(db=None, llm=None, store=store, channel=channel)
    pctx.schema_ready.set()
    pctx.org_prompt_ready.set()
    tctx = TaskContext(phase=pctx, phase_name="annotation", task_name="descriptions")
    task = DescriptionsTask()

    async def _responder():
        prompt = await channel.next_prompt()
        channel.submit(UserResponse(prompt_id=prompt.id, selected=("keep",)))

    asyncio.get_event_loop().create_task(_responder())
    result = await task.run(tctx)
    assert result.status is TaskStatus.COMPLETED
    assert pctx.descriptions_ready.is_set()


@pytest.mark.asyncio
async def test_embeddings_task():
    from terno_agent.knowledge.phases.annotation import EmbeddingsTask

    pctx = PhaseContext(db=None, llm=None, store=InMemoryStore(), channel=PromptChannel())
    pctx.schema_ready.set()
    tctx = TaskContext(phase=pctx, phase_name="annotation", task_name="embeddings")
    task = EmbeddingsTask()
    result = await task.run(tctx)
    assert result.status is TaskStatus.COMPLETED


@pytest.mark.asyncio
async def test_gotchas_task():
    from terno_agent.knowledge.phases.annotation import GotchasTask

    channel = PromptChannel()
    pctx = PhaseContext(db=None, llm=None, store=InMemoryStore(), channel=channel)
    tctx = TaskContext(phase=pctx, phase_name="annotation", task_name="gotchas")
    task = GotchasTask()

    async def _responder():
        prompt = await channel.next_prompt()
        channel.submit(UserResponse(
            prompt_id=prompt.id,
            selected=("soft_deletes", "tz"),
            text="timestamps are UTC in orders but local in users",
        ))

    asyncio.get_event_loop().create_task(_responder())
    result = await task.run(tctx)
    assert result.status is TaskStatus.COMPLETED
    assert "tags" in result.output
    assert "soft_deletes" in result.output["tags"]


def test_annotation_phase_build_tasks():
    from terno_agent.knowledge.phases.annotation import AnnotationPhase

    phase = AnnotationPhase()
    assert len(phase.tasks) == 3
    names = [t.name for t in phase.tasks]
    assert "descriptions" in names
    assert "embeddings" in names
    assert "gotchas" in names


# ---------------------------------------------------------------------------
# cli — _drain_prompts coverage
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_drain_prompts_stops_on_event():
    from terno_agent.knowledge.cli import _drain_prompts
    from rich.console import Console

    channel = PromptChannel()
    console = Console(force_terminal=False, width=80)
    stop = asyncio.Event()
    stop.set()  # stop immediately
    await _drain_prompts(channel, console, stop)
