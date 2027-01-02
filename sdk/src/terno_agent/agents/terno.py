"""The single Terno agent.

`TernoAgent` is a `BaseAgent` wired with the standard Terno toolset
(file ops, bash, task list, subagent spawner) and the canonical
`SYSTEM_PROMPT`. Subagents spawned via the `spawn_agent` tool are also
`TernoAgent` instances — they share the same LLM, task store, and
working directory, but get a caller-supplied system prompt.
"""

from __future__ import annotations

import atexit
import hashlib
import importlib.util
import re
import sys
from pathlib import Path
from typing import Any

from terno_agent.agents.base import AgentRun, BaseAgent
from terno_agent.background import (
    SANDBOX_RUNNER,
    BackgroundTasks,
    SandboxBackgroundRunner,
)
from terno_agent.config import BrowserConfig, Config
from terno_agent.core.cancel import CancelToken
from terno_agent.core.compaction import CompactionHook, ToolImagePruner
from terno_agent.core.events import TaskListUpdate
from terno_agent.core.exceptions import ConfigError, SandboxError
from terno_agent.core.hooks import (
    HookContext,
    HookEvent,
    HookManager,
    PreToolUseHook,
)
from terno_agent.core.messages import ContentPart
from terno_agent.core.permissions import (
    PermissionCallback,
    PermissionMode,
    PermissionPolicy,
)
from terno_agent.core.tool_output import ToolOutputLimiter, make_output_saver
from terno_agent.llm.base import LLMClient, sees_images
from terno_agent.llm.factory import create_llm_client
from terno_agent.mcp.manager import McpManager
from terno_agent.mcp.sandbox_session import (
    sandbox_mcp_session_factory,
    sandbox_mcp_supported,
)
from terno_agent.memory.extractor import ExtractionCallback, MemoryExtractor
from terno_agent.memory.retriever import MemoryRetriever
from terno_agent.memory.store import MemoryStore
from terno_agent.memory.tools import SearchMemoryTool
from terno_agent.prompts.prompt import SYSTEM_PROMPT
from terno_agent.rag.embeddings import EmbeddingClient, create_embedding_client
from terno_agent.rag.vector_store import VectorStore, create_vector_store
from terno_agent.sandbox.base import Sandbox
from terno_agent.sandbox.factory import create_sandbox
from terno_agent.sandbox.local import LocalSandbox
from terno_agent.skills import (
    ActivateSkillTool,
    SearchSkillsTool,
    Skill,
    SkillCatalog,
    SkillSearch,
    discover_skills,
)
from terno_agent.skills.search import search_prompt_section, shared_index
from terno_agent.tools.ask_user import AskCallback, AskUserTool
from terno_agent.tools.background import background_tools
from terno_agent.tools.browser import (
    BrowserSession,
    LocalBrowserSession,
    browser_skill,
    browser_tools,
)
from terno_agent.tools.browser.history import BrowserSnapshotPruner
from terno_agent.tools.browser.safety import BrowserSafetyHook
from terno_agent.tools.browser.tools import BrowserScreenshotTool
from terno_agent.tools.code_exec import RunPythonTool
from terno_agent.tools.files import EditFileTool, ReadFileTool, WriteFileTool
from terno_agent.tools.memory import MemoryContextProvider
from terno_agent.tools.monitor import MonitorTool
from terno_agent.tools.schedules import ScheduleStore, schedule_tools
from terno_agent.tools.search import GlobTool, GrepTool
from terno_agent.tools.shell import BashTool
from terno_agent.tools.subagent import SpawnAgentTool
from terno_agent.tools.tool_search import (
    ToolSearchTool,
    deferred_index,
    estimate_schema_tokens,
)
from terno_agent.tools.tasks import (
    InMemoryTaskStore,
    Task,
    TaskCreateTool,
    TaskGetTool,
    TaskListTool,
    TaskStore,
    TaskUpdateTool,
)
from terno_agent.tools.web import WebFetchTool, WebSearchTool


# Upper bound on run_python/bash output held in memory when a
# ToolOutputLimiter is active; the limiter decides what the model sees.
_RAW_OUTPUT_CAP = 2_000_000
_SKILL_SEARCH_TIMEOUT_S = 10

class TernoAgent(BaseAgent):
    name = "terno"
    max_iterations = 100

    def __init__(
        self,
        llm: LLMClient,
        *,
        system_prompt: str | None = None,
        session_dir: str = "",
        file_suffix: str = "",
        workdir: Path | None = None,
        task_store: TaskStore | None = None,
        wire_task_events: bool = True,
        sandbox: Sandbox | None = None,
        mcp_manager: McpManager | None = None,
        skill_catalog: SkillCatalog | None = None,
        skill_search: SkillSearch | None = None,
        bash_timeout_s: int = 120,
        run_python_timeout_s: int = 30,
        max_iterations: int | None = None,
        on_event=None,
        memory_store: MemoryStore | None = None,
        memory_retriever: MemoryRetriever | None = None,
        memory_extractor: MemoryExtractor | None = None,
        ask_callback: AskCallback | None = None,
        permission_hook: PreToolUseHook | None = None,
        permission_policy: PermissionPolicy | None = None,
        permission_mode: PermissionMode | str | None = None,
        allow_rules: list | tuple | None = None,
        on_permission_request: PermissionCallback | None = None,
        cancel_token: CancelToken | None = None,
        hook_manager: HookManager | None = None,
        compaction_hook: CompactionHook | None = None,
        memory_context: MemoryContextProvider | None = None,
        tool_output_limiter: ToolOutputLimiter | None = None,
        defer_mcp_tools: bool = False,
        defer_mcp_min_tokens: int = 3_000,
        max_tools: int | None = None,
        background: BackgroundTasks | None = None,
        schedule_store: ScheduleStore | None = None,
        defer_schedule_tools: bool = True,
        parallel_tool_calls: bool = True,
        max_parallel_tools: int = 4,
        tool_thread_cleanup=None,
        browser_config: BrowserConfig | None = None,
    ) -> None:
        self.workdir = (workdir or Path.cwd()).resolve()
        if max_parallel_tools <= 0:
            raise ConfigError("max_parallel_tools must be positive.")
        self.parallel_tool_calls = parallel_tool_calls
        self.max_parallel_tools = max_parallel_tools
        self.tool_thread_cleanup = tool_thread_cleanup
        if max_iterations is not None:
            if max_iterations <= 0:
                raise ConfigError("max_iterations must be positive.")
            self.max_iterations = max_iterations
        if max_tools is not None:
            if max_tools <= 0:
                raise ConfigError("max_tools must be positive.")
            self.max_tools = max_tools
        self.task_store = task_store or InMemoryTaskStore()
        self.sandbox = sandbox
        self.mcp_manager = mcp_manager
        self.skill_catalog = skill_catalog or SkillCatalog()
        self.skill_search = skill_search
        self.memory_store = memory_store
        self.memory_retriever = memory_retriever
        self.memory_extractor = memory_extractor
        # File-based memory (terno-ai style): the main agent reads AND writes
        # it inline with the ordinary file tools. This provider injects the
        # MEMORY.md index(es) and folder paths into each turn's context.
        self.memory_context = memory_context
        self.ask_callback = ask_callback
        # Top-level agent only: subagents are not given it, so background
        # work and its notices stay with the conversation that started them.
        self.background = background
        self.schedule_store = schedule_store

        resolved = _resolve_permissions(
            permission_policy=permission_policy,
            permission_hook=permission_hook,
            permission_mode=permission_mode,
            allow_rules=allow_rules,
            on_permission_request=on_permission_request,
        )
        # ``permissions`` is the mutable PermissionPolicy when one is
        # in play, or None if the caller wired a raw PreToolUseHook
        # (back-compat path — they manage their own state).
        self.permissions: PermissionPolicy | None = (
            resolved if isinstance(resolved, PermissionPolicy) else None
        )
        # Subagents inherit the same callable so "allow always"
        # decisions propagate across spawn boundaries.
        self.permission_hook: PreToolUseHook | None = resolved

        token = cancel_token or CancelToken()
        # With a limiter shortening every result (head + tail, full text saved
        # to a file), the code tools' own head-only caps would cut the output
        # before the limiter sees it; keep only a memory-safety cap.
        raw_output = (
            {"max_output_chars": _RAW_OUTPUT_CAP}
            if tool_output_limiter is not None
            else {}
        )

        tools: list = [
            ReadFileTool(workdir=self.workdir, sandbox=sandbox),
            WriteFileTool(workdir=self.workdir, sandbox=sandbox),
            EditFileTool(workdir=self.workdir, sandbox=sandbox),
            GlobTool(workdir=self.workdir, sandbox=sandbox),
            GrepTool(workdir=self.workdir, sandbox=sandbox),
            BashTool(
                workdir=self.workdir,
                default_timeout_s=bash_timeout_s,
                cancel_token=token,
                sandbox=sandbox,
                background=background,
                **raw_output,
            ),
            # MonitorTool(
            #     workdir=self.workdir,
            #     cancel_token=token,
            # ),
            WebFetchTool(),
            WebSearchTool(),
            TaskCreateTool(self.task_store),
            TaskListTool(self.task_store),
            TaskGetTool(self.task_store),
            TaskUpdateTool(self.task_store),
            SpawnAgentTool(
                llm=llm,
                workdir=self.workdir,
                task_store=self.task_store,
                sandbox=sandbox,
                mcp_manager=mcp_manager,
                bash_timeout_s=bash_timeout_s,
                run_python_timeout_s=run_python_timeout_s,
                max_iterations=max_iterations,
                on_event=on_event,
                cancel_token=token,
                ask_callback=ask_callback,
                permission_hook=self.permission_hook,
                tool_output_limiter=tool_output_limiter,
                defer_mcp_tools=defer_mcp_tools,
                defer_mcp_min_tokens=defer_mcp_min_tokens,
                max_tools=max_tools,
                parallel_tool_calls=parallel_tool_calls,
                max_parallel_tools=max_parallel_tools,
                tool_thread_cleanup=tool_thread_cleanup,
            ),
        ]
        if ask_callback is not None:
            tools.append(AskUserTool(ask_callback=ask_callback))
        if sandbox is not None:
            tools.append(
                RunPythonTool(
                    sandbox,
                    timeout_s=run_python_timeout_s,
                    cancel_token=token,
                    background=background,
                    **raw_output,
                )
            )
        # The browser is a skill: the model sees one catalog line, and its tools
        # stay deferred until the skill (or tool_search) loads them. Chromium
        # starts on the first browser call.
        self.browser_session: BrowserSession | None = None
        skill_tools: list = []
        if _browser_available(browser_config):
            self.browser_session = LocalBrowserSession(
                browser_config, workdir=self.workdir, cancel_token=token
            )
            skill_tools = browser_tools(self.browser_session)
            for tool in skill_tools:
                if isinstance(tool, BrowserScreenshotTool):
                    tool.model_sees_images = sees_images(llm)
            if self.permissions is not None:
                # BrowserSafetyHook asks (with the reason) for the risky calls;
                # the generic prompt would ask a second time, or for every read.
                # Allow-list rules still apply to them.
                self.permissions.self_approving_tools.update(t.name for t in skill_tools)
            skill = browser_skill()
            self.skill_catalog = SkillCatalog(
                {**self.skill_catalog.skills, skill.name: skill},
                list(self.skill_catalog.diagnostics),
            )
        activate_skill: ActivateSkillTool | None = None
        if self.skill_catalog.skills:
            activate_skill = ActivateSkillTool(
                self.skill_catalog, searchable=skill_search is not None
            )
            tools.append(activate_skill)
        if skill_search is not None:
            tools.append(SearchSkillsTool(skill_search))
        # MCP tools are either sent in full (default) or deferred behind
        # ``tool_search`` when their schemas are large enough to be worth it:
        # the model then sees only their names until it loads them.
        mcp_tools = list(mcp_manager.tools()) if mcp_manager is not None else []
        deferred: list = []
        if (
            mcp_tools
            and defer_mcp_tools
            and estimate_schema_tokens(mcp_tools) >= defer_mcp_min_tokens
        ):
            deferred.extend(mcp_tools)
        else:
            tools.extend(mcp_tools)
        # Schedule tools exist only when the host passes a store (they need
        # something that actually runs schedules). Subagents never get them.
        if schedule_store is not None:
            if defer_schedule_tools:
                deferred.extend(schedule_tools(schedule_store))
            else:
                tools.extend(schedule_tools(schedule_store))
        tool_search: ToolSearchTool | None = None
        if deferred:
            tool_search = ToolSearchTool()
            tools.append(tool_search)
        if memory_store is not None:
            tools.append(SearchMemoryTool(memory_store))
        if background is not None:
            tools.extend(background_tools(background))
        # File-based memory needs no dedicated tools: the main agent reads and
        # writes it with the ordinary read_file/write_file/edit_file/grep tools
        # above, following the Memory protocol in its system prompt.

        hooks = hook_manager or HookManager()
        if memory_extractor is not None:
            hooks.register(
                HookEvent.CHAT_END,
                _wrap_memory_extractor(memory_extractor),
            )
        # Before compaction, so it measures the history without stale images.
        hooks.register(HookEvent.PRE_LLM, ToolImagePruner())
        if self.browser_session is not None:
            hooks.register(HookEvent.PRE_LLM, BrowserSnapshotPruner())
            limits = getattr(self.browser_session, "limits", None)
            if limits is not None:
                hooks.register(HookEvent.CHAT_END, lambda _ctx: limits.new_turn())
        if compaction_hook is not None:
            hooks.register(HookEvent.PRE_LLM, compaction_hook)
        if self.permission_hook is not None:
            hooks.register(HookEvent.PRE_TOOL_USE, self.permission_hook)
        if self.browser_session is not None:
            # Last: a later hook's allow() would undo its deny.
            prompter = on_permission_request or (
                self.permissions.on_request if self.permissions is not None else None
            )
            hooks.register(
                HookEvent.PRE_TOOL_USE, BrowserSafetyHook(self.browser_session, prompter)
            )

        # Only the default prompt carries ``{session_dir}``/``{file_suffix}``
        # placeholders, so format it here; a caller-supplied ``system_prompt``
        # is used verbatim (it may legitimately contain literal braces).
        base_prompt = (
            system_prompt
            if system_prompt is not None
            else SYSTEM_PROMPT.format(session_dir=session_dir, file_suffix=file_suffix)
        )

        prompt = _with_skill_catalog(
            base_prompt, self.skill_catalog, searchable=skill_search is not None
        )
        index = deferred_index(deferred)
        if index:
            prompt = f"{prompt}\n\n---\n{index}"

        super().__init__(
            llm,
            prompt,
            tools,
            on_event=on_event,
            hook_manager=hooks,
            cancel_token=token,
            tool_output_limiter=tool_output_limiter,
            deferred_tools=[*deferred, *skill_tools],
        )
        if tool_search is not None:
            tool_search.agent = self
        if activate_skill is not None:
            activate_skill.agent = self
        if background is not None:
            self.notice_sources.append(background.take_notices)

        # Stream task-list changes as events so a host (CLI, terno-ai) can
        # render a live todo list. Only the top-level agent wires this: it
        # owns the store, and subagents share the same store object, so a
        # single observer already sees every mutation (subagents pass
        # ``wire_task_events=False`` to avoid clobbering the callback).
        if wire_task_events:
            self.task_store.set_on_change(self._emit_task_update)

    def _emit_task_update(self, tasks: list[Task]) -> None:
        self._emit(
            TaskListUpdate(
                agent=self.name, tasks=[t.to_dict() for t in tasks]
            )
        )

    # ----- Cancellation -------------------------------------------------- #

    def cancel(self) -> None:
        """Request the agent to abort its current turn ASAP.

        Safe to call from any thread or from a signal handler. The agent
        will return a partial `AgentRun` with ``cancelled=True``.
        """
        self.cancel_token.cancel()
        if self.mcp_manager is not None:
            # Free any future the agent is currently blocked on.
            bridge = getattr(self.mcp_manager, "_bridge", None)
            if bridge is not None:
                cancel_inflight = getattr(bridge, "cancel_inflight", None)
                if callable(cancel_inflight):
                    cancel_inflight()

    def reset_cancel(self) -> None:
        """Clear the cancel signal so the next ``run`` starts fresh."""
        self.cancel_token.clear()

    # ----- Browser lifecycle --------------------------------------------- #

    def clear_history(self) -> None:
        """Reset the conversation, and give the next browser call a fresh
        browser (no tabs, cookies or refs from the old conversation)."""
        flush = getattr(self.memory_extractor, "flush", None)
        if flush is not None:
            flush(wait=False)  # the old turns, in the background
        super().clear_history()
        if self.browser_session is not None:
            self.browser_session.reset()

    def flush_memory(self) -> None:
        """Session end: extract memories from turns the extractor hasn't seen yet."""
        flush = getattr(self.memory_extractor, "flush", None)
        if flush is not None:
            flush()

    def close_browser(self) -> None:
        """Shut Chromium down, if it was started. Safe to call more than once."""
        if self.browser_session is not None:
            self.browser_session.close()

    # ----- run with memory recall --------------------------------------- #

    def run(
        self,
        task: str,
        *,
        extra_context: str | None = None,
        content_parts: list[ContentPart] | None = None,
    ) -> AgentRun:
        if self.memory_retriever is not None:
            recalled = self.memory_retriever.fetch_relevant(task)
            if recalled:
                extra_context = (
                    recalled if not extra_context else f"{recalled}\n\n---\n{extra_context}"
                )
        # Inject the MEMORY.md index + folder paths so the agent knows what
        # memory exists and where to read/write it with the file tools.
        if self.memory_context is not None:
            block = self.memory_context.context_block()
            print(
                f"[memory] injecting memory context this turn "
                f"({len(block)} chars):\n{block}\n[memory] --- end context ---"
            )
            if block:
                extra_context = (
                    block if not extra_context else f"{block}\n\n---\n{extra_context}"
                )
        elif not self.quiet:
            print("[memory] no memory_context on this agent — nothing injected")
        if self.background is not None:
            try:
                block = self.background.context_block()
            except Exception as exc:
                _warn(f"could not list background tasks: {exc}")
                block = ""
            if block:
                extra_context = block if not extra_context else f"{extra_context}\n\n---\n{block}"
        if self.skill_search is not None:
            try:
                block = self.skill_search.context_block(task)
            except Exception as exc:
                _warn(f"could not search skills: {exc}")
                block = ""
            if block:
                extra_context = block if not extra_context else f"{extra_context}\n\n---\n{block}"
        if content_parts is not None:
            return super().run(task, extra_context=extra_context, content_parts=content_parts)
        return super().run(task, extra_context=extra_context)

    # ----- Construction helpers ----------------------------------------- #

    @classmethod
    def from_env(
        cls,
        *,
        on_event=None,
        ask_callback: AskCallback | None = None,
        on_memory_event: ExtractionCallback | None = None,
        permission_hook: PreToolUseHook | None = None,
        permission_policy: PermissionPolicy | None = None,
        permission_mode: PermissionMode | str | None = None,
        allow_rules: list | tuple | None = None,
        on_permission_request: PermissionCallback | None = None,
        workdir: Path | str | None = None,
        max_iterations: int | None = None,
        bash_timeout_s: int = 120,
        run_python_timeout_s: int = 30,
    ) -> TernoAgent:
        return cls.from_config(
            Config.from_env(),
            on_event=on_event,
            ask_callback=ask_callback,
            on_memory_event=on_memory_event,
            permission_hook=permission_hook,
            permission_policy=permission_policy,
            permission_mode=permission_mode,
            allow_rules=allow_rules,
            on_permission_request=on_permission_request,
            workdir=workdir,
            max_iterations=max_iterations,
            bash_timeout_s=bash_timeout_s,
            run_python_timeout_s=run_python_timeout_s,
        )

    @classmethod
    def from_config(
        cls,
        config: Config,
        *,
        on_event=None,
        ask_callback: AskCallback | None = None,
        on_memory_event: ExtractionCallback | None = None,
        permission_hook: PreToolUseHook | None = None,
        permission_policy: PermissionPolicy | None = None,
        permission_mode: PermissionMode | str | None = None,
        allow_rules: list | tuple | None = None,
        on_permission_request: PermissionCallback | None = None,
        workdir: Path | str | None = None,
        org_workdir: Path | str | None = None,
        max_iterations: int | None = None,
        bash_timeout_s: int = 120,
        run_python_timeout_s: int = 30,
        sandbox: Sandbox | None = None,
        task_store: TaskStore | None = None,
        extra_skills: list[Skill] | None = None,
        background: BackgroundTasks | None = None,
        schedule_store: ScheduleStore | None = None,
        tool_thread_cleanup=None,
    ) -> TernoAgent:
        """Build a :class:`TernoAgent` from a :class:`Config`.

        Pass ``tool_thread_cleanup`` to run a callable in each worker thread
        after a parallel tool call (e.g. ``django.db.connections.close_all``,
        so the thread's database connections don't pile up).

        Pass ``sandbox`` to inject a pre-built :class:`Sandbox` (e.g. a host
        that proxies ``run_python`` into an externally-managed container); when
        given it overrides the sandbox that would be built from ``config``.
        ``org_workdir`` is the already-resolved org-shared memory folder for the
        wiki-memory read tools and context block.

        Pass ``task_store`` to inject a persistence-backed store (e.g.
        terno-ai's database store); when omitted the agent uses a
        process-local :class:`InMemoryTaskStore`, so the SDK is fully
        functional standalone.

        Pass ``extra_skills`` to add host-built skills that are not read from
        disk; they are not filtered by ``skill_allowlist``.

        Pass ``background`` to supply the background task service (e.g. with a
        database store and the host's own runners). When omitted and
        ``config.background_tasks_enabled`` is set, one is built that runs
        tasks in the sandbox and keeps them in memory. Without a sandbox,
        background tasks are not offered.

        Pass ``schedule_store`` to offer the ``schedule_*`` tools (deferred
        behind ``tool_search``); without it the agent cannot schedule.
        """
        if not config.llm_api_key:
            raise ConfigError(
                "No LLM API key configured. Set ANTHROPIC_API_KEY or "
                "OPENAI_API_KEY (or TERNO_LLM_API_KEY); for the provisioner "
                "proxy (TERNO_LLM_PROVIDER=terno) set TERNO_API_KEY."
            )
        llm = create_llm_client(
            provider=config.llm_provider,
            model=config.llm_model,
            api_key=config.llm_api_key,
            provisioner_url=config.provisioner_url or None,
            app_version=config.app_version or None,
            request_source=config.request_source or None,
        )
        sandbox = sandbox if sandbox is not None else _init_sandbox(config)
        resolved_workdir = (Path(workdir) if workdir is not None else Path.cwd()).resolve()
        if background is None and config.background_tasks_enabled:
            background = _build_background(config, sandbox, workdir=resolved_workdir)

        mcp_manager: McpManager | None = None
        if config.mcp_enabled:
            session_factory = _select_mcp_session_factory(config, sandbox)
            # In require-sandbox mode with no usable sandbox, _select returns
            # None *and* we must NOT start the manager at all — a None factory
            # would otherwise default to the host stdio/HTTP path, which is
            # exactly what this mode forbids. Skip MCP entirely instead.
            skip_mcp = config.mcp_require_sandbox and session_factory is None
            if skip_mcp:
                _warn(
                    "mcp_require_sandbox is set but no sandbox is available to "
                    "host MCP; MCP tools are disabled for this session "
                    "(MCP is never started on the host in this mode)."
                )
            elif config.mcp_servers:
                mcp_manager = McpManager.start_from_dict(
                    config.mcp_servers, session_factory=session_factory,
                    on_tools_discovered=config.mcp_on_tools_discovered,
                )
            else:
                mcp_manager = McpManager.start_from_path(
                    config.mcp_config_path or None,
                    session_factory=session_factory,
                    on_tools_discovered=config.mcp_on_tools_discovered,
                )
            if mcp_manager is not None:
                atexit.register(mcp_manager.shutdown)

        memory_store, memory_retriever, memory_extractor = _build_memory(
            config,
            llm,
            workdir=resolved_workdir,
            on_memory_event=on_memory_event,
        )
        memory_context = _build_memory_context(
            config, workdir=resolved_workdir, org_workdir=org_workdir
        )
        skill_catalog = (
            discover_skills(
                resolved_workdir,
                include_builtin=config.skill_include_builtin,
                include_user=config.skill_include_user,
                include_project=config.skill_include_project,
                extra_roots=[Path(p) for p in config.skill_paths],
                allowlist=config.skill_allowlist,
                unique_ids=config.skill_search,
            )
            if config.skills_enabled
            else SkillCatalog()
        )
        for skill in extra_skills or ():
            skill_catalog.skills[skill.name] = skill
        skill_search = _build_skill_search(config, skill_catalog)

        summary_llm = llm
        if config.compaction_model and config.compaction_model != config.llm_model:
            summary_llm = create_llm_client(
                provider=config.llm_provider,
                model=config.compaction_model,
                api_key=config.llm_api_key,
                provisioner_url=config.provisioner_url or None,
                app_version=config.app_version or None,
                request_source=config.request_source or None,
            )
        compaction_hook: CompactionHook | None = None
        if config.compaction_enabled:
            compaction_hook = CompactionHook(
                llm=summary_llm,
                trigger_tokens=config.compaction_trigger_tokens,
                target_tokens=config.compaction_target_tokens,
                keep_steps=config.compaction_keep_steps,
                max_summary_tokens=config.compaction_summary_max_tokens,
            )
        return cls(
            llm,
            session_dir=config.session_dir,
            file_suffix=config.file_suffix,
            workdir=resolved_workdir,
            task_store=task_store,
            sandbox=sandbox,
            mcp_manager=mcp_manager,
            skill_catalog=skill_catalog,
            skill_search=skill_search,
            bash_timeout_s=bash_timeout_s,
            run_python_timeout_s=run_python_timeout_s,
            max_iterations=max_iterations,
            on_event=on_event,
            memory_store=memory_store,
            memory_retriever=memory_retriever,
            memory_extractor=memory_extractor,
            ask_callback=ask_callback,
            permission_hook=permission_hook,
            permission_policy=permission_policy,
            permission_mode=permission_mode,
            allow_rules=allow_rules,
            on_permission_request=on_permission_request,
            compaction_hook=compaction_hook,
            memory_context=memory_context,
            defer_mcp_tools=config.mcp_defer_tools,
            defer_mcp_min_tokens=config.mcp_defer_min_tokens,
            max_tools=config.max_tools,
            background=background,
            schedule_store=schedule_store,
            parallel_tool_calls=config.parallel_tool_calls,
            max_parallel_tools=config.max_parallel_tools,
            tool_thread_cleanup=tool_thread_cleanup,
            browser_config=config.browser,
            tool_output_limiter=_build_tool_output_limiter(
                config, workdir=resolved_workdir, sandbox=sandbox
            ),
        )

    # ----- Convenience --------------------------------------------------- #

    def ask(self, task: str) -> AgentRun:
        return self.run(task)


def _build_background(
    config: Config, sandbox: Sandbox | None, *, workdir: Path
) -> BackgroundTasks | None:
    # Never fall back to the host: long-running agent code only runs where
    # the caller chose to run code. Use sandbox="local" to run it locally.
    if sandbox is None:
        _warn(
            "background_tasks_enabled is set but there is no sandbox; "
            "background tasks are disabled for this session."
        )
        return None
    runner = SandboxBackgroundRunner(
        sandbox,
        root_dir=config.background_dir,
        cwd=str(workdir) if isinstance(sandbox, LocalSandbox) else "",
    )
    return BackgroundTasks(
        {SANDBOX_RUNNER: runner},
        max_running=config.background_max_running,
        max_runtime_s=config.background_max_runtime_s,
    )


def _build_tool_output_limiter(
    config: Config, *, workdir: Path, sandbox: Sandbox | None
) -> ToolOutputLimiter | None:
    if not config.tool_output_limit_enabled:
        return None
    save, output_dir = make_output_saver(
        config.tool_output_dir, workdir=workdir, sandbox=sandbox
    )
    return ToolOutputLimiter.build(
        save,
        max_chars=config.tool_output_max_chars,
        head_chars=config.tool_output_head_chars,
        tail_chars=config.tool_output_tail_chars,
        output_dir=output_dir,
        large_patterns=config.tool_output_large_patterns,
    )


def _build_embedder(config: Config, **options: Any) -> EmbeddingClient:
    if config.embedding_provider == "terno":
        if config.llm_provider != "terno":
            raise ConfigError("embedding_provider 'terno' needs llm_provider 'terno'.")
        return create_embedding_client(
            "terno",
            api_key=config.llm_api_key,
            provisioner_url=config.provisioner_url or None,
            app_version=config.app_version or None,
            request_source=config.request_source or None,
            **options,
        )
    embedding_key = config.embedding_api_key
    if not embedding_key and config.llm_provider == "openai":
        embedding_key = config.llm_api_key
    return create_embedding_client(
        provider=config.embedding_provider,
        api_key=embedding_key,
        model=config.embedding_model,
        **options,
    )


def _build_skill_search(config: Config, catalog: SkillCatalog) -> SkillSearch | None:
    library = {i: s for i, s in catalog.skills.items() if s.in_library}
    if not config.skill_search or not library:
        return None
    try:
        embedder = _build_embedder(config, timeout=_SKILL_SEARCH_TIMEOUT_S)
    except Exception as exc:
        _warn(f"skill search uses keywords only, could not build embedding client: {exc}")
        embedder = None
    model = re.sub(r"[^a-z0-9]+", "_", embedder.model.lower()) if embedder else "keywords"
    dimensions = embedder.dimensions if embedder else 0
    collection = f"{config.milvus_skill_collection}_{model}"
    scope = repr((config.skill_include_builtin, config.skill_paths, sorted(config.skill_allowlist)))
    digest = hashlib.sha256(scope.encode()).hexdigest()[:12]
    path = Path.home() / ".terno" / "skill_index" / f"{model}-{digest}.jsonl"

    def open_store() -> VectorStore:
        return create_vector_store(
            config.vector_backend,
            path=path,
            dimensions=dimensions,
            uri=config.milvus_uri,
            token=config.milvus_token,
            collection=collection,
        )

    location = (config.vector_backend, config.milvus_uri, collection, str(path))
    return SkillSearch(
        shared_index(location, library, open_store),
        embedder,
        top_k=config.skill_search_top_k,
    )


def _build_memory(
    config: Config,
    llm: LLMClient,
    *,
    workdir: Path,
    on_memory_event: ExtractionCallback | None = None,
) -> tuple[MemoryStore | None, MemoryRetriever | None, MemoryExtractor | None]:
    """Construct the memory pipeline if enabled in config.

    Returns ``(None, None, None)`` if memory is disabled or if the
    embedding client can't be constructed (e.g. ``openai`` not installed).
    Failure here must never block the agent — we just log to stderr and
    proceed without memory.
    """
    if not config.memory_enabled:
        return (None, None, None)
    try:
        embedder = _build_embedder(config)
    except Exception as exc:
        print(
            f"warning: memory disabled — could not build embedding client: {exc}",
            file=sys.stderr,
        )
        return (None, None, None)
    vector_store = None
    if config.vector_backend != "file":
        try:
            vector_store = create_vector_store(
                config.vector_backend,
                dimensions=embedder.dimensions,
                uri=config.milvus_uri,
                token=config.milvus_token,
                collection=config.milvus_collection,
            )
        except Exception as exc:
            print(
                f"warning: falling back to file vector store — could not build "
                f"{config.vector_backend!r} backend: {exc}",
                file=sys.stderr,
            )
    store = MemoryStore(workdir=workdir, embedder=embedder, vector_store=vector_store)
    retriever = MemoryRetriever(store=store, k=config.memory_top_k)
    extractor = MemoryExtractor(
        llm=llm,
        store=store,
        workdir=workdir,
        on_complete=on_memory_event,
        every=config.memory_extract_every,
    )
    return (store, retriever, extractor)


def _build_memory_context(
    config: Config,
    *,
    workdir: Path,
    org_workdir: Path | str | None = None,
) -> MemoryContextProvider | None:
    """Build the per-turn memory context provider if enabled in config.

    The main agent reads and writes memory inline with the ordinary file tools
    (terno-ai style); this provider only injects the MEMORY.md index(es) and
    folder paths into each turn. Returns ``None`` when disabled.
    """
    if not config.file_memory_enabled:
        print("[memory] file_memory_enabled=False → no memory context wired")
        return None
    # The caller (the app server, which authenticated the user) passes
    # already-resolved, already-authorized memory folders. When unset, fall
    # back to a local `memory` folder under the workdir so the SDK still works
    # standalone (CLI / tests) with no workspace configured.
    user_root = (
        Path(config.user_memory_root).expanduser().resolve()
        if config.user_memory_root
        else (workdir / "memory").resolve()
    )
    # An explicit ``org_workdir`` (already the org's ``.../memory`` folder) wins
    # over the config field; fall back to the config value, then to none.
    org_source = org_workdir or config.org_memory_root or None
    org_root = Path(org_source).expanduser().resolve() if org_source else None
    print(
        f"[memory] file memory ON → user_root={user_root} org_root={org_root} "
        f"session_id={config.session_id!r}"
    )
    return MemoryContextProvider(
        user_root, org_root=org_root, session_id=config.session_id
    )


def _with_skill_catalog(
    system_prompt: str, catalog: SkillCatalog, *, searchable: bool = False
) -> str:
    section = search_prompt_section(catalog) if searchable else catalog.prompt_section()
    if not section:
        return system_prompt
    return f"{system_prompt}\n\n---\n{section}"


def _resolve_permissions(
    *,
    permission_policy: PermissionPolicy | None,
    permission_hook: PreToolUseHook | None,
    permission_mode: PermissionMode | str | None,
    allow_rules: list | tuple | None,
    on_permission_request: PermissionCallback | None,
) -> PermissionPolicy | PreToolUseHook | None:
    """Reconcile the policy-related kwargs.

    Three input shapes are accepted; mixing them is an error so the
    caller can't silently override one with another:

      * Raw ``permission_hook`` — kept for back-compat with code that
        passed a hand-rolled ``PreToolUseHook``.
      * Explicit ``permission_policy`` — full control.
      * Convenience kwargs (``permission_mode`` / ``allow_rules`` /
        ``on_permission_request``) — built into a policy here.

    Returns the policy when a policy is in play, otherwise the raw hook
    (or ``None``). Callers use ``isinstance(result, PermissionPolicy)``
    to expose the policy on the agent for runtime mutation.
    """
    convenience_used = (
        permission_mode is not None
        or allow_rules is not None
        or on_permission_request is not None
    )
    sources = [permission_hook is not None, permission_policy is not None, convenience_used]
    if sum(sources) > 1:
        raise ConfigError(
            "Pass at most one of permission_hook=, permission_policy=, or the "
            "convenience kwargs (permission_mode/allow_rules/on_permission_request)."
        )
    if permission_policy is not None:
        return permission_policy
    if convenience_used:
        return PermissionPolicy.build(
            mode=permission_mode or PermissionMode.ALLOW_ALL,
            allow_rules=allow_rules or (),
            on_request=on_permission_request,
        )
    if permission_hook is not None:
        return permission_hook
    # No caller input: provide a default ALLOW_ALL policy so
    # ``agent.permissions`` is always available for runtime mutation.
    return PermissionPolicy()


def _browser_available(config: BrowserConfig | None) -> bool:
    """On, and a driver can run: both drivers need the Playwright client (the
    ``browser`` extra); with ``ws_endpoint`` set, the browser itself runs in
    the browser service, otherwise Chromium is launched on this machine."""
    if config is None or not config.enabled:
        return False
    return importlib.util.find_spec("playwright") is not None


def _wrap_memory_extractor(extractor: MemoryExtractor):
    """Adapt the trace-based MemoryExtractor.extract() to the hook signature."""

    def hook(ctx: HookContext) -> None:
        if ctx.run is not None and ctx.run.cancelled:
            return
        # Custom extractors with only ``extract`` still run after every turn.
        on_turn = getattr(extractor, "on_turn", None)
        (on_turn or extractor.extract)(ctx.history)

    return hook


def _sandbox_options(config: Config, kind: str) -> dict[str, object]:
    """Compose kwargs for ``create_sandbox`` for ``kind``.

    Free-form ``sandbox_options`` win on conflict so users can override
    the legacy ``sandbox_image`` field per-invocation. ``image`` is added
    only for the docker backend; plugin backends declare their own knobs
    via ``sandbox_options``.
    """
    opts: dict[str, object] = dict(config.sandbox_options)
    if kind == "docker":
        opts.setdefault("image", config.sandbox_image)
        opts.setdefault("persist", config.sandbox_persist)
        if config.sandbox_container_name:
            opts.setdefault("container_name", config.sandbox_container_name)
    return opts


def _select_mcp_session_factory(config: Config, sandbox: Sandbox | None):
    """Decide how MCP sessions are created: in-sandbox, host, or nothing.

    ``require_sandbox`` (multi-tenant hosts like terno-ai): MCP may run *only*
    inside the sandbox and never on the host — not even as a fallback. So when
    a sandbox is present we always return the in-sandbox factory (no capability
    probe, so a slow/failed probe can never silently route to the host); if the
    sandbox can't actually host MCP, that surfaces later as a per-server connect
    failure and the server is skipped — execution never leaks onto the host.
    When no sandbox is present we return ``None``, and the caller disables MCP
    entirely rather than falling back to the host.

    Otherwise (standalone SDK default): use the in-sandbox factory when the
    sandbox is probed capable, else ``None`` so :class:`McpManager` uses its
    default host stdio/HTTP session factory.
    """
    # In-sandbox MCP keeps its client alive between calls, so it needs a
    # stateful ``run_python``. A sandbox whose ``run_python`` starts a fresh
    # process per call exposes a stateful one as ``mcp_sandbox``.
    sandbox = getattr(sandbox, "mcp_sandbox", None) or sandbox
    if config.mcp_require_sandbox:
        if sandbox is None:
            return None
        return sandbox_mcp_session_factory(sandbox)
    if sandbox_mcp_supported(sandbox):
        return sandbox_mcp_session_factory(sandbox)
    return None


def _warn(message: str) -> None:
    print(f"warning: {message}", file=sys.stderr)


def _init_sandbox(config: Config) -> Sandbox | None:
    """Build the primary sandbox, falling back per ``config.sandbox_fallback``.

    Returns the working `Sandbox`, or ``None`` if neither the primary nor
    the fallback could initialize. Emits a single concise notice on
    successful fallback; the louder warning fires only when no sandbox is
    usable.
    """
    primary = config.sandbox
    if primary == "none":
        return None

    try:
        return create_sandbox(primary, **_sandbox_options(config, primary))
    except SandboxError as primary_exc:
        fallback = config.sandbox_fallback
        if not fallback or fallback in {"none", primary}:
            _warn_no_sandbox(primary, primary_exc, fallback_tried=None)
            return None
        try:
            sb = create_sandbox(fallback, **_sandbox_options(config, fallback))
        except SandboxError as fallback_exc:
            _warn_no_sandbox(primary, primary_exc, fallback_tried=(fallback, fallback_exc))
            return None
        print(
            f"notice: sandbox {primary!r} unavailable — falling back to "
            f"{fallback!r}. Set TERNO_SANDBOX={fallback} (or "
            "TERNO_SANDBOX_FALLBACK=none) to silence this notice.",
            file=sys.stderr,
        )
        return sb


def _warn_no_sandbox(
    primary: str,
    primary_exc: SandboxError,
    *,
    fallback_tried: tuple[str, SandboxError] | None,
) -> None:
    detail = f"sandbox {primary!r} unavailable ({primary_exc})"
    if fallback_tried is not None:
        fb_name, fb_exc = fallback_tried
        detail += f"; fallback {fb_name!r} also failed ({fb_exc})"
    print(
        f"warning: {detail}. run_python tool will be disabled. "
        "Set TERNO_SANDBOX=none to silence this warning.",
        file=sys.stderr,
    )
