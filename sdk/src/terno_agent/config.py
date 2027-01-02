"""Runtime configuration.

Precedence (highest first):
1. Explicit kwargs to `Config(...)`.
2. Process environment variables (TERNO_*, plus ANTHROPIC_API_KEY / OPENAI_API_KEY).
3. Variables loaded from a `.env` file in the current working directory or any
   parent directory (via python-dotenv). Existing process env wins over .env.
4. Defaults below.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path
from typing import Any

from dotenv import find_dotenv, load_dotenv

from terno_agent.core.exceptions import ConfigError


@cache
def _default_env_path() -> Path | None:
    """Search CWD and parents for a ``.env`` file (cached per process)."""
    found = find_dotenv(usecwd=True)
    return Path(found) if found else None


def load_env(
    path: str | os.PathLike[str] | None = None,
    *,
    override: bool = False,
) -> Path | None:
    """Load environment variables from a ``.env`` file.

    If ``path`` is omitted, search CWD and its parents. Returns the path that
    was loaded, or ``None`` if no file was found.

    Calling this repeatedly is safe: ``python-dotenv`` does not overwrite
    existing environment variables unless ``override=True`` is passed, and the
    parent-directory search is cached.
    """
    resolved = Path(path) if path is not None else _default_env_path()
    if resolved is None or not resolved.exists():
        return None
    load_dotenv(resolved, override=override)
    return resolved


DEFAULT_MODELS = {
    "anthropic": "claude-opus-4-7",
    "openai": "gpt-4o",
    "terno": "gpt-5.5",
}

_FALSE_VALUES = {"false", "0", "no", "off"}


def _non_negative_int(name: str, default: int = 0) -> int:
    raw = os.getenv(name, str(default)).strip() or str(default)
    try:
        value = int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a whole number, got {raw!r}.") from None
    if value < 0:
        raise ConfigError(f"{name} must not be negative, got {raw!r}.")
    return value


@dataclass(frozen=True, slots=True)
class BrowserConfig:
    """Settings for the browser tools (``TERNO_BROWSER_*``).

    ``enabled`` is the global kill switch (``TERNO_BROWSER_ENABLED``, on by
    default). On, the agent offers a ``browser`` skill; nothing starts until
    the model uses it.
    """

    enabled: bool = True
    headless: bool = True
    viewport_width: int = 1280
    viewport_height: int = 800
    navigation_timeout_s: float = 30.0
    # Relative paths resolve against the agent's workdir.
    downloads_dir: str = "downloads"
    # Empty = a fresh profile each session (no saved sign-ins).
    user_data_dir: str = ""
    # Where browser_screenshot saves images, on the host. Empty = .terno/screenshots
    # under the workdir; relative paths resolve against the workdir.
    screenshots_dir: str = ""
    # Caps per turn (the browser's counters reset when a turn ends); 0 = no cap.
    # Pages counts each page the browser lands on. A capped command fails with a
    # clear error. The defaults match terno-ai's.
    max_pages: int = 30
    max_session_s: float = 600
    # Called with the URL of each page the browser lands on (e.g. a host's audit
    # log), on the thread that ran the command. Exceptions are logged and ignored.
    on_page: Callable[[str], None] | None = field(default=None, compare=False, repr=False)
    # Called once before the browser first launches in a session; a ToolError
    # it raises stops the launch (a host's rate limit or browser slot).
    on_start: Callable[[], None] | None = field(default=None, compare=False, repr=False)
    # Called once the browser it started has closed (turn end, idle, lost).
    on_stop: Callable[[], None] | None = field(default=None, compare=False, repr=False)
    # Asks the user to sign in, for browser_request_login: called with the page's
    # origin and the fields wanted ("username", "password", "otp"); returns their
    # values, or None if the user cancelled. None here = interactive login is off.
    on_credentials_request: Callable[[str, list[str]], dict[str, str] | None] | None = field(
        default=None, compare=False, repr=False
    )
    # Lets the user drive the browser, for browser_request_takeover: called with
    # the reason and a TakeoverController; returns "done", or anything else if the
    # user cancelled. None here = the user can't take over.
    on_takeover_request: Callable[[str, Any], str | None] | None = field(
        default=None, compare=False, repr=False
    )
    # Close the browser after this many seconds without a browser call; the
    # next call starts a new one. 0 = keep it until the session closes.
    idle_timeout_s: float = 0
    # A shared Playwright server (``playwright run-server``) to connect to
    # instead of launching Chromium here, e.g. ws://browser:3000/. Same
    # Playwright version on both sides.
    ws_endpoint: str = ""
    # HTTP proxy the browser service sends all page traffic through.
    proxy: str = ""
    # Loopback and private networks are blocked unless this is set.
    allow_localhost: bool = False
    # Domains match themselves and their subdomains; empty allow list = any.
    allowed_domains: tuple[str, ...] = ()
    blocked_domains: tuple[str, ...] = ()
    # Empty = Playwright's bundled Chromium. "chrome" / "msedge" use the
    # installed browser (fresh profile unless user_data_dir is set); host only.
    channel: str = ""

    @classmethod
    def from_env(cls) -> BrowserConfig:
        width, height = _parse_viewport(os.getenv("TERNO_BROWSER_VIEWPORT", "1280x800"))
        timeout = float(os.getenv("TERNO_BROWSER_NAV_TIMEOUT_S", "30"))
        if timeout <= 0:
            raise ConfigError("TERNO_BROWSER_NAV_TIMEOUT_S must be positive.")
        return cls(
            enabled=os.getenv("TERNO_BROWSER_ENABLED", "true").lower() not in _FALSE_VALUES,
            headless=os.getenv("TERNO_BROWSER_HEADLESS", "true").lower() not in _FALSE_VALUES,
            viewport_width=width,
            viewport_height=height,
            navigation_timeout_s=timeout,
            downloads_dir=os.getenv("TERNO_BROWSER_DOWNLOADS_DIR", "downloads").strip()
            or "downloads",
            user_data_dir=os.getenv("TERNO_BROWSER_USER_DATA_DIR", "").strip(),
            screenshots_dir=os.getenv("TERNO_BROWSER_SCREENSHOTS_DIR", "").strip(),
            max_pages=_non_negative_int("TERNO_BROWSER_MAX_PAGES", 30),
            max_session_s=float(_non_negative_int("TERNO_BROWSER_MAX_SESSION_S", 600)),
            allow_localhost=os.getenv("TERNO_BROWSER_ALLOW_LOCALHOST", "false").lower()
            not in _FALSE_VALUES,
            allowed_domains=_parse_domains(os.getenv("TERNO_BROWSER_ALLOWED_DOMAINS", "")),
            blocked_domains=_parse_domains(os.getenv("TERNO_BROWSER_BLOCKED_DOMAINS", "")),
            channel=os.getenv("TERNO_BROWSER_CHANNEL", "").strip().lower(),
            idle_timeout_s=float(_non_negative_int("TERNO_BROWSER_IDLE_TIMEOUT_S")),
            ws_endpoint=os.getenv("TERNO_BROWSER_WS_ENDPOINT", "").strip(),
            proxy=os.getenv("TERNO_BROWSER_PROXY", "").strip(),
        )


def _parse_domains(raw: str) -> tuple[str, ...]:
    return tuple(d.strip().lower().lstrip(".") for d in raw.split(",") if d.strip())


def _parse_viewport(raw: str) -> tuple[int, int]:
    try:
        width, height = (int(part) for part in raw.lower().split("x"))
    except ValueError:
        raise ConfigError(
            f"TERNO_BROWSER_VIEWPORT must look like 1280x800, got {raw!r}."
        ) from None
    if width <= 0 or height <= 0:
        raise ConfigError(f"TERNO_BROWSER_VIEWPORT must be positive, got {raw!r}.")
    return width, height


@dataclass(slots=True)
class Config:
    llm_provider: str = "anthropic"
    llm_model: str = ""
    llm_api_key: str | None = None
    # ----- provisioner proxy (llm_provider="terno") ------------------------ #
    provisioner_url: str = ""
    app_version: str = ""
    request_source: str = ""
    database_url: str = ""
    sandbox: str = "docker"  # built-ins: docker | local | none; plus any plugin name
    sandbox_image: str = "python:3.12-slim"
    sandbox_options: dict[str, str] = field(default_factory=dict)
    # Backend to try when the primary sandbox fails to initialize. Empty
    # string or "none" disables fallback (the old strict behavior).
    sandbox_fallback: str = "local"
    # When True, the sandbox container is given a stable name and left
    # running after this session ends so the next session can attach to
    # it. Otherwise the container is killed + removed on Agent.close().
    sandbox_persist: bool = False
    # Override the auto-derived per-cwd container name. Only honored when
    # sandbox_persist is True.
    sandbox_container_name: str = ""
    max_rows: int = 200
    read_only_sql: bool = True
    mcp_enabled: bool = True
    mcp_config_path: str = ""
    # In-memory MCP server definitions, same shape as a `.mcp.json`
    # file (``{"mcpServers": {...}}``). When set, this takes precedence
    # over ``mcp_config_path`` so callers can inject server configs
    # without writing credentials to disk.
    mcp_servers: dict | None = None
    mcp_require_sandbox: bool = False
    # Send MCP tools as names only and let the model load schemas on demand
    # via ``tool_search``. Applied only when the MCP schemas are estimated at
    # >= ``mcp_defer_min_tokens``; below that, deferring costs more (an extra
    # LLM round trip) than it saves.
    mcp_defer_tools: bool = False
    mcp_defer_min_tokens: int = 3_000
    # Called as ``fn(server_name, tools)`` whenever a server's live tool list
    # is fetched (startup connect, or the first call of a lazily connected
    # server), with ``{"name", "description", "inputSchema"}`` dicts. Hosts
    # use it to refresh the ``cachedTools`` they pass in ``mcp_servers``.
    # Called from a worker thread with no running event loop.
    mcp_on_tools_discovered: object = None
    # Most tools one request may carry (providers reject more, e.g. OpenAI's
    # 128). Caps loading of deferred tools; ``None`` means no cap. Passed to
    # subagents, which may later run on a model with a different limit.
    max_tools: int | None = None
    # ----- background tasks ------------------------------------------------ #
    # Offer bash/run_python's run_in_background flag, background_output and
    # stop_background_task.
    # Needs a sandbox (docker, local, ...): with sandbox "none" they are off.
    # A host can instead pass its own ``background`` service to from_config.
    background_tasks_enabled: bool = False
    background_max_running: int = 3
    background_max_runtime_s: int = 3 * 3600
    background_dir: str = ""
    # Run independent tool calls of one LLM response at the same time (only
    # tools marked ``parallel_safe``), at most ``max_parallel_tools`` at once.
    # Also applies to subagents.
    parallel_tool_calls: bool = True
    max_parallel_tools: int = 4
    # ----- agent skills ---------------------------------------------------- #
    skills_enabled: bool = True
    skill_paths: list[str] = field(default_factory=list)
    # Whether discovery includes the SDK's own bundled builtin skills
    # (skills/builtin/*) and the user-home roots (~/.terno/skills etc).
    # A host embedding the SDK with its own curated skill set (via
    # skill_paths) can set these False to get *only* its own skills, without
    # the SDK's generic builtins mixed in.
    skill_include_builtin: bool = True
    skill_include_user: bool = True
    skill_include_project: bool = True
    # Optional allowlist of skill names. When non-empty, only these skills are
    # discovered/exposed to the model; every other skill is dropped. Empty means
    # "expose all discovered skills".
    skill_allowlist: list[str] = field(
        default_factory=lambda: ["data-visualization", "interactive-dashboard-builder", "predictive-analysis", "data-exploration"]
    )
    skill_search: bool = False
    skill_search_top_k: int = 5
    milvus_skill_collection: str = "terno_skills"
    # ----- memory ---------------------------------------------------------- #
    memory_enabled: bool = True
    memory_top_k: int = 5
    # Memory extraction runs every N turns and at session end (1 = every turn,
    # 0 = only at session end). Each run is an extra LLM call. The CLI uses 5.
    memory_extract_every: int = 1
    embedding_provider: str = "openai"
    embedding_model: str = "text-embedding-3-small"
    embedding_api_key: str | None = None
    vector_backend: str = "file"
    milvus_uri: str = ""
    milvus_token: str | None = None
    milvus_collection: str = "terno_memory"
    # File-based (terno-ai style) memory: the agent reads/writes MEMORY.md +
    # per-fact files with the ordinary file tools. Independent of the RAG
    # ``memory_enabled`` subsystem above and of the shelved wiki curator.
    file_memory_enabled: bool = True
    # ----- workspace memory location + org-admin gate ---------------------- #
    # Already-resolved, already-authorized memory folders. The caller (the app
    # server, which authenticated the user) computes these — e.g. via
    # ``wiki.paths.user_memory_dir`` / ``org_memory_dir`` — and passes them in.
    # The SDK never handles a raw username, so it can't be tricked into
    # touching another user's folder. When unset the SDK falls back to the
    # local workdir's ``memory`` folder.
    user_memory_root: str = ""
    org_memory_root: str = ""
    # Only org admins may write to the org-shared memory folder. The caller
    # sets this from the authenticated user's group membership.
    is_org_admin: bool = False
    # Stamped into memory frontmatter as ``originSessionId``.
    session_id: str = ""
    # ----- output-file naming (formatted into the system prompt) ----------- #
    # ``session_dir`` is this session's output subfolder (e.g. its creation
    # date "2026-08-05"); ``file_suffix`` is the suffix appended to generated
    # filenames. Both are substituted into the "# Files" rules of the default
    # system prompt via ``str.format``. The host (terno-ai) computes them; when
    # left empty the prompt still renders, just without a dated subfolder or
    # suffix.
    session_dir: str = ""
    file_suffix: str = ""
    # ----- compaction ------------------------------------------------------ #
    compaction_enabled: bool = True
    compaction_trigger_tokens: int = 40_000
    compaction_target_tokens: int = 15_000
    compaction_keep_steps: int = 5
    compaction_model: str = ""
    compaction_summary_max_tokens: int = 1_500
    # ----- tool output ------------------------------------------------------ #
    # Tool results over ``tool_output_max_chars`` reach the model as head +
    # tail; the full text is saved under ``tool_output_dir`` (a sandbox path
    # when absolute and outside the workdir, else a host path under it). See
    # ``core.tool_output``.
    tool_output_limit_enabled: bool = True
    tool_output_max_chars: int = 5000
    tool_output_head_chars: int = 1500
    tool_output_tail_chars: int = 1500
    tool_output_dir: str = ""
    # Regexes over a call's JSON arguments whose results get a larger budget.
    tool_output_large_patterns: tuple[str, ...] = ()
    # ----- attachments ------------------------------------------------------ #
    attachments_enabled: bool = True
    attachments_dir: str = ".terno/attachments"
    max_attachment_bytes: int = 512 * 1024 * 1024
    max_attachments_per_turn: int = 8
    attachment_image_mode: str = "auto"
    # ----- browser ---------------------------------------------------------- #
    browser: BrowserConfig = field(default_factory=BrowserConfig)
    extra: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.llm_model:
            self.llm_model = DEFAULT_MODELS.get(self.llm_provider, "")
        # Sandbox kind is validated by the sandbox registry at construction
        # time so plugin names work without core-side allowlisting.
        if self.attachment_image_mode not in {"auto", "native", "metadata"}:
            raise ConfigError(
                "Invalid attachment_image_mode "
                f"{self.attachment_image_mode!r}. Must be one of: auto, native, metadata."
            )
        if self.background_tasks_enabled and (
            self.background_max_running <= 0 or self.background_max_runtime_s <= 0
        ):
            raise ConfigError(
                "background_max_running and background_max_runtime_s must be positive."
            )

    @classmethod
    def from_env(cls) -> Config:
        load_env()
        provider = os.getenv("TERNO_LLM_PROVIDER", "anthropic").lower()
        model = os.getenv("TERNO_LLM_MODEL") or DEFAULT_MODELS.get(provider, "")
        api_key = os.getenv("TERNO_LLM_API_KEY")
        if not api_key:
            if provider == "anthropic":
                api_key = os.getenv("ANTHROPIC_API_KEY")
            elif provider == "openai":
                api_key = os.getenv("OPENAI_API_KEY")
        embedding_api_key = os.getenv("TERNO_EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY")
        memory_enabled_raw = os.getenv("TERNO_MEMORY_ENABLED", "true").lower()
        file_memory_enabled_raw = os.getenv("TERNO_FILE_MEMORY_ENABLED", "true").lower()
        skills_enabled_raw = os.getenv("TERNO_SKILLS_ENABLED", "true").lower()
        skill_include_builtin_raw = os.getenv("TERNO_SKILL_INCLUDE_BUILTIN", "true").lower()
        skill_include_user_raw = os.getenv("TERNO_SKILL_INCLUDE_USER", "true").lower()
        attachments_enabled_raw = os.getenv("TERNO_ATTACHMENTS_ENABLED", "true").lower()
        skill_paths_raw = os.getenv("TERNO_SKILL_PATHS", "")
        skill_allowlist_raw = os.getenv(
            "TERNO_SKILL_ALLOWLIST", "data-visualization,interactive-dashboard-builder,predictive-analysis,data-exploration"
        )
        return cls(
            llm_provider=provider,
            llm_model=model,
            llm_api_key=api_key,
            provisioner_url=os.getenv("PROVISIONER_URL", "").strip(),
            app_version=os.getenv("APP_VERSION", "").strip(),
            request_source=os.getenv("REQUEST_SOURCE", "").strip(),
            database_url=os.getenv("TERNO_DATABASE_URL", ""),
            sandbox=_normalize_sandbox(os.getenv("TERNO_SANDBOX", "docker")),
            sandbox_image=os.getenv("TERNO_SANDBOX_IMAGE", "python:3.12-slim"),
            sandbox_options=_parse_sandbox_options(os.getenv("TERNO_SANDBOX_OPTIONS", "")),
            sandbox_fallback=_normalize_sandbox(os.getenv("TERNO_SANDBOX_FALLBACK", "local")),
            sandbox_persist=os.getenv("TERNO_SANDBOX_PERSIST", "false").lower()
            not in {"false", "0", "no", "off", ""},
            sandbox_container_name=os.getenv("TERNO_SANDBOX_CONTAINER_NAME", "").strip(),
            max_rows=int(os.getenv("TERNO_MAX_ROWS", "200")),
            read_only_sql=os.getenv("TERNO_READ_ONLY_SQL", "true").lower() != "false",
            mcp_enabled=os.getenv("TERNO_MCP_ENABLED", "true").lower() != "false",
            mcp_config_path=os.getenv("TERNO_MCP_CONFIG", ""),
            mcp_defer_tools=os.getenv("TERNO_MCP_DEFER_TOOLS", "false").lower()
            not in {"false", "0", "no", "off", ""},
            mcp_defer_min_tokens=int(os.getenv("TERNO_MCP_DEFER_MIN_TOKENS", "3000")),
            max_tools=int(os.environ["TERNO_MAX_TOOLS"]) if os.getenv("TERNO_MAX_TOOLS") else None,
            background_tasks_enabled=os.getenv("TERNO_BACKGROUND_TASKS", "false").lower()
            not in {"false", "0", "no", "off", ""},
            background_max_running=int(os.getenv("TERNO_BACKGROUND_MAX_RUNNING", "3")),
            background_max_runtime_s=int(os.getenv("TERNO_BACKGROUND_MAX_RUNTIME_S", "10800")),
            background_dir=os.getenv("TERNO_BACKGROUND_DIR", "").strip(),
            parallel_tool_calls=os.getenv("TERNO_PARALLEL_TOOL_CALLS", "true").lower()
            not in {"false", "0", "no", "off"},
            max_parallel_tools=int(os.getenv("TERNO_MAX_PARALLEL_TOOLS", "4")),
            skills_enabled=skills_enabled_raw not in {"false", "0", "no", "off"},
            skill_paths=[
                path.strip()
                for path in skill_paths_raw.split(os.pathsep)
                if path.strip()
            ],
            skill_include_builtin=skill_include_builtin_raw
            not in {"false", "0", "no", "off"},
            skill_include_user=skill_include_user_raw
            not in {"false", "0", "no", "off"},
            skill_include_project=os.getenv("TERNO_SKILL_INCLUDE_PROJECT", "true").lower()
            not in {"false", "0", "no", "off"},
            skill_allowlist=[
                name.strip()
                for name in skill_allowlist_raw.split(",")
                if name.strip()
            ],
            skill_search=os.getenv("TERNO_SKILL_SEARCH", "false").lower()
            not in {"false", "0", "no", "off", ""},
            skill_search_top_k=int(os.getenv("TERNO_SKILL_SEARCH_TOP_K", "5")),
            milvus_skill_collection=os.getenv("TERNO_MILVUS_SKILL_COLLECTION", "terno_skills"),
            memory_enabled=memory_enabled_raw not in {"false", "0", "no", "off"},
            file_memory_enabled=file_memory_enabled_raw
            not in {"false", "0", "no", "off"},
            user_memory_root=os.getenv("TERNO_USER_MEMORY_ROOT", "").strip(),
            org_memory_root=os.getenv("TERNO_ORG_MEMORY_ROOT", "").strip(),
            is_org_admin=os.getenv("TERNO_IS_ORG_ADMIN", "false").lower()
            not in {"false", "0", "no", "off", ""},
            session_id=os.getenv("TERNO_SESSION_ID", "").strip(),
            memory_top_k=int(os.getenv("TERNO_MEMORY_TOP_K", "5")),
            memory_extract_every=_non_negative_int("TERNO_MEMORY_EXTRACT_EVERY", 1),
            embedding_provider=os.getenv("TERNO_EMBEDDING_PROVIDER", "openai").lower(),
            embedding_model=os.getenv("TERNO_EMBEDDING_MODEL", "text-embedding-3-small"),
            embedding_api_key=embedding_api_key,
            vector_backend=os.getenv("TERNO_VECTOR_BACKEND", "file").lower(),
            milvus_uri=os.getenv("TERNO_MILVUS_URI", ""),
            milvus_token=os.getenv("TERNO_MILVUS_TOKEN") or None,
            milvus_collection=os.getenv("TERNO_MILVUS_COLLECTION", "terno_memory"),
            compaction_enabled=os.getenv("TERNO_COMPACTION_ENABLED", "true").lower()
            not in {"false", "0", "no", "off"},
            compaction_trigger_tokens=int(
                os.getenv("TERNO_COMPACTION_TRIGGER_TOKENS", "20000")
            ),
            compaction_target_tokens=int(
                os.getenv("TERNO_COMPACTION_TARGET_TOKENS", "8000")
            ),
            compaction_keep_steps=int(os.getenv("TERNO_COMPACTION_KEEP_STEPS", "3")),
            compaction_model=os.getenv("TERNO_COMPACTION_MODEL", "").strip(),
            tool_output_limit_enabled=os.getenv("TERNO_TOOL_OUTPUT_LIMIT_ENABLED", "true").lower()
            not in {"false", "0", "no", "off"},
            tool_output_max_chars=int(os.getenv("TERNO_TOOL_OUTPUT_MAX_CHARS", "5000")),
            tool_output_dir=os.getenv("TERNO_TOOL_OUTPUT_DIR", "").strip(),
            browser=BrowserConfig.from_env(),
            attachments_enabled=attachments_enabled_raw not in {"false", "0", "no", "off"},
            attachments_dir=os.getenv("TERNO_ATTACHMENTS_DIR", ".terno/attachments"),
            max_attachment_bytes=int(
                os.getenv("TERNO_MAX_ATTACHMENT_BYTES", str(512 * 1024 * 1024))
            ),
            max_attachments_per_turn=int(os.getenv("TERNO_MAX_ATTACHMENTS_PER_TURN", "8")),
            attachment_image_mode=os.getenv("TERNO_ATTACHMENT_IMAGE_MODE", "auto").lower(),
        )

    @classmethod
    def for_benchmark(
        cls,
        base: Config | None = None,
        *,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        sandbox: str = "none",
        sandbox_fallback: str = "none",
        memory_enabled: bool = False,
        mcp_enabled: bool = False,
        attachments_enabled: bool = False,
        skills_enabled: bool = False,
    ) -> Config:
        """Return a config with benchmark-host side effects disabled.

        Benchmark harnesses usually provide their own task isolation and
        lifecycle. This helper keeps provider credentials and model settings
        from ``base``/env, but disables persistent memory, MCP servers,
        attachment storage, project/user skills, and Terno's internal sandbox
        unless the caller explicitly opts back in.
        """
        cfg = replace(base) if base is not None else cls.from_env()
        previous_provider = cfg.llm_provider
        if provider is not None:
            cfg.llm_provider = provider
        if model is not None:
            cfg.llm_model = model
        elif provider is not None and cfg.llm_model == DEFAULT_MODELS.get(previous_provider, ""):
            cfg.llm_model = DEFAULT_MODELS.get(cfg.llm_provider, "")
        elif not cfg.llm_model:
            cfg.llm_model = DEFAULT_MODELS.get(cfg.llm_provider, "")
        if api_key is not None:
            cfg.llm_api_key = api_key

        cfg.sandbox = _normalize_sandbox(sandbox)
        cfg.sandbox_fallback = _normalize_sandbox(sandbox_fallback)
        cfg.memory_enabled = memory_enabled
        cfg.mcp_enabled = mcp_enabled
        cfg.attachments_enabled = attachments_enabled
        cfg.skills_enabled = skills_enabled
        return cfg

    def display(self) -> str:
        masked = "***" if self.llm_api_key else "(unset)"
        embedding_masked = "***" if self.embedding_api_key else "(unset)"
        return (
            f"llm_provider       = {self.llm_provider}\n"
            f"llm_model          = {self.llm_model}\n"
            f"llm_api_key        = {masked}\n"
            f"provisioner_url    = {self.provisioner_url or '(unset)'}\n"
            f"database_url       = {self.database_url or '(unset)'}\n"
            f"sandbox            = {self.sandbox}\n"
            f"sandbox_image      = {self.sandbox_image}\n"
            f"sandbox_options    = "
            f"{', '.join(f'{k}={v}' for k, v in self.sandbox_options.items()) or '(none)'}\n"
            f"sandbox_fallback   = {self.sandbox_fallback or '(disabled)'}\n"
            f"sandbox_persist    = {self.sandbox_persist}\n"
            f"sandbox_container_name = {self.sandbox_container_name or '(auto-derived per cwd)'}\n"
            f"max_rows           = {self.max_rows}\n"
            f"read_only_sql      = {self.read_only_sql}\n"
            f"mcp_enabled        = {self.mcp_enabled}\n"
            f"mcp_config_path    = {self.mcp_config_path or '(auto-discover)'}\n"
            f"skills_enabled     = {self.skills_enabled}\n"
            f"skill_paths        = {os.pathsep.join(self.skill_paths) or '(auto-discover)'}\n"
            f"skill_include_builtin = {self.skill_include_builtin}\n"
            f"skill_include_user = {self.skill_include_user}\n"
            f"skill_include_project = {self.skill_include_project}\n"
            f"skill_search       = {self.skill_search}\n"
            f"skill_search_top_k = {self.skill_search_top_k}\n"
            f"skill_allowlist    = {', '.join(self.skill_allowlist) or '(all)'}\n"
            f"memory_enabled     = {self.memory_enabled}\n"
            f"memory_top_k       = {self.memory_top_k}\n"
            f"embedding_provider = {self.embedding_provider}\n"
            f"embedding_model    = {self.embedding_model}\n"
            f"embedding_api_key  = {embedding_masked}\n"
            f"vector_backend     = {self.vector_backend}\n"
            f"milvus_uri         = {self.milvus_uri or '(unset)'}\n"
            f"milvus_collection  = {self.milvus_collection}\n"
            f"compaction_enabled = {self.compaction_enabled}\n"
            f"compaction_trigger_tokens = {self.compaction_trigger_tokens}\n"
            f"compaction_target_tokens  = {self.compaction_target_tokens}\n"
            f"compaction_keep_steps     = {self.compaction_keep_steps}\n"
            f"compaction_model   = {self.compaction_model or '(llm_model)'}\n"
            f"attachments_enabled = {self.attachments_enabled}\n"
            f"attachments_dir     = {self.attachments_dir}\n"
            f"max_attachment_bytes = {self.max_attachment_bytes}\n"
            f"max_attachments_per_turn = {self.max_attachments_per_turn}\n"
            f"attachment_image_mode = {self.attachment_image_mode}\n"
        )


def _normalize_sandbox(raw: str) -> str:
    """Lowercase a registry-style sandbox name but keep import strings intact.

    ``"module.Path:Class"`` is case-sensitive (Python attribute lookup), so
    only registered short names go through ``str.lower()``.
    """
    raw = raw.strip()
    if ":" in raw:
        return raw
    return raw.lower()


def _parse_sandbox_options(raw: str) -> dict[str, str]:
    """Parse ``key=val,key=val`` env strings into a dict.

    Whitespace around keys/values is stripped. Empty entries are
    skipped. Entries without ``=`` raise `ConfigError`.
    """
    out: dict[str, str] = {}
    if not raw:
        return out
    for piece in raw.split(","):
        piece = piece.strip()
        if not piece:
            continue
        if "=" not in piece:
            raise ConfigError(
                f"TERNO_SANDBOX_OPTIONS entry {piece!r} must be 'key=value'"
            )
        key, _, value = piece.partition("=")
        out[key.strip()] = value.strip()
    return out
