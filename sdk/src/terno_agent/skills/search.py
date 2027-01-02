from __future__ import annotations

import hashlib
import html
import logging
import math
import re
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Mapping
from threading import Lock, Thread
from typing import TYPE_CHECKING, Any

from terno_agent.core.exceptions import ToolError
from terno_agent.core.tool import ToolSchema
from terno_agent.skills.manager import Skill, SkillCatalog

if TYPE_CHECKING:
    from terno_agent.rag.embeddings import EmbeddingClient
    from terno_agent.rag.vector_store import VectorStore

logger = logging.getLogger(__name__)

SEARCH_SKILLS_NAME = "search_skills"

_BATCH_SIZE = 32
_RETRY_AFTER_S = 60.0
_MAX_QUERY_CHARS = 4000
_MAX_DESCRIPTION_CHARS = 1024
_MAX_HITS = 1000
_MAX_SHARED_INDEXES = 8
_WORD = re.compile(r"[a-z0-9]{2,}")

_PROMPT = """\
# Agent Skills

Skills are specialist instructions for particular kinds of work. A skill gives a tested method, \
which is more reliable than general knowledge. Each user message comes with the skills closest to \
its words. They are only candidates, often none of them fits, and it is up to you whether to use \
one.

Before doing any specialist work, check them first, even if you could do the work from your own \
knowledge, and do it at the start, before exploring data, giving advice or asking for missing \
details. Call `activate_skill` only when a skill truly helps with the user's immediate goal, and \
then follow it. If several do the same job, activate only the best one.

If the work is specialist and none of the candidates clearly fits, or a part of the task is not \
covered, call `search_skills` with a better query before starting that work. First work out the \
user's immediate goal: what the next step should achieve. Use the earlier conversation only to \
understand that goal, not as the goal itself. Write the query as that goal and the kind of work it \
needs, not as a rephrasing of the last message. Search once for each different part of the task. \
Otherwise carry on without a skill.

Answering a plain question from the data is ordinary work, not specialist work: counting, totals, \
averages, lists, rankings, filtering, showing rows or looking up a record. Do it directly with \
your usual tools, without a skill. Small talk and small follow-up changes do not need a skill \
either."""


def search_prompt_section(catalog: SkillCatalog) -> str:
    listed = SkillCatalog({k: s for k, s in catalog.skills.items() if not s.in_library})
    if not listed.skills:
        return _PROMPT
    return (
        f"{_PROMPT}\n\nThe skills below are always available and are not part of the search. "
        f"Call `activate_skill` with the name when one matches the task.\n\n"
        f"{listed.listing()}"
    )


class SkillIndex:
    def __init__(self, skills: Mapping[str, Skill], open_store: Callable[[], VectorStore]) -> None:
        self.skills = dict(skills)
        self._open_store = open_store
        self._store: VectorStore | None = None
        self._rows = {_row_key(skill_id, s): skill_id for skill_id, s in self.skills.items()}
        self._foreign_rows = 0
        self._ready = False
        self._retry_at = 0.0
        self._thread: Thread | None = None
        self._lock = Lock()
        self._keywords: _KeywordRanker | None = None

    @property
    def ready(self) -> bool:
        return self._ready

    def start(self, embedder: EmbeddingClient) -> None:
        with self._lock:
            running = self._thread is not None and self._thread.is_alive()
            if self._ready or running or time.monotonic() < self._retry_at:
                return
            self._thread = Thread(
                target=self._sync, args=(embedder,), name="skill-index", daemon=True
            )
            self._thread.start()

    def wait(self, timeout: float | None = None) -> bool:
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return self._ready

    def search(self, query: str, *, k: int, embedder: EmbeddingClient | None) -> list[Skill]:
        query = _shorten(query)
        if not query:
            return []
        if embedder is not None:
            self.start(embedder)
            if self._ready and self._store is not None:
                try:
                    return self._search_vectors(query, k, embedder, self._store)
                except Exception as exc:
                    logger.warning("skill search fell back to keywords: %s", exc)
        return self._search_keywords(query, k)

    def _search_vectors(
        self, query: str, k: int, embedder: EmbeddingClient, store: VectorStore
    ) -> list[Skill]:
        vector = embedder.embed([query])[0]
        hits = store.query(vector, min(k + self._foreign_rows, _MAX_HITS))
        ids = [self._rows[hit.key] for hit in hits if hit.key in self._rows]
        return [self.skills[i] for i in ids[:k]]

    def _search_keywords(self, query: str, k: int) -> list[Skill]:
        if self._keywords is None:
            self._keywords = _KeywordRanker({i: _skill_text(s) for i, s in self.skills.items()})
        return [self.skills[i] for i in self._keywords.rank(query)[:k]]

    def _sync(self, embedder: EmbeddingClient) -> None:
        started = time.monotonic()
        try:
            store = self._open_store()
            existing = set(store.keys())
            missing = [(row, i) for row, i in self._rows.items() if row not in existing]
            for start in range(0, len(missing), _BATCH_SIZE):
                batch = missing[start : start + _BATCH_SIZE]
                texts = [_skill_text(self.skills[i]) for _, i in batch]
                vectors = embedder.embed(texts)
                store.upsert_many(
                    [
                        (row, text, vector, {"id": i})
                        for (row, i), text, vector in zip(batch, texts, vectors, strict=True)
                    ]
                )
            foreign = existing - self._rows.keys()
            outdated = [row for row in foreign if row.rpartition("#")[0] in self.skills]
            for row in outdated:
                store.delete(row)
            self._foreign_rows = len(foreign) - len(outdated)
            self._store = store
            self._ready = True
            logger.info(
                "skill index ready: %d skills, %d embedded, %.1fs",
                len(self.skills),
                len(missing),
                time.monotonic() - started,
            )
        except Exception as exc:
            self._retry_at = time.monotonic() + _RETRY_AFTER_S
            logger.warning("skill index not ready, using keywords: %s", exc)


_shared: OrderedDict[tuple, SkillIndex] = OrderedDict()
_shared_lock = Lock()


def shared_index(
    location: tuple, skills: Mapping[str, Skill], open_store: Callable[[], VectorStore]
) -> SkillIndex:
    content = "\n".join(sorted(_row_key(i, s) for i, s in skills.items()))
    key = (*location, hashlib.sha256(content.encode()).hexdigest())
    with _shared_lock:
        index = _shared.get(key)
        if index is None:
            index = _shared[key] = SkillIndex(skills, open_store)
        _shared.move_to_end(key)
        while len(_shared) > _MAX_SHARED_INDEXES:
            _shared.popitem(last=False)
        return index


class SkillSearch:
    def __init__(
        self, index: SkillIndex, embedder: EmbeddingClient | None, *, top_k: int = 5
    ) -> None:
        self.index = index
        self.embedder = embedder
        self.top_k = max(1, top_k)
        if embedder is not None:
            index.start(embedder)

    def search(self, query: str) -> list[Skill]:
        return self.index.search(query, k=self.top_k, embedder=self.embedder)

    def context_block(self, message: str) -> str:
        found = self.search(message)
        if not found:
            return ""
        logger.info("closest skills: %s", ", ".join(s.id for s in found))
        return (
            "<closest_skills>\n"
            "Found automatically from the words of this message. Ignore them if they do not fit.\n"
            f"{_render(found)}\n"
            "</closest_skills>"
        )


class SearchSkillsTool:
    parallel_safe = True

    def __init__(self, search: SkillSearch) -> None:
        self.search = search

    @property
    def schema(self) -> ToolSchema:
        return ToolSchema(
            name=SEARCH_SKILLS_NAME,
            description=(
                "Find Agent Skills by meaning. Returns the closest skills with their ids "
                "and descriptions. Describe the capability needed, not the user's data."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The immediate goal and the kind of work it needs.",
                    }
                },
                "required": ["query"],
            },
        )

    def run(self, **kwargs: Any) -> str:
        query = str(kwargs.get("query") or "").strip()
        if not query:
            raise ToolError("search_skills requires a 'query'.")
        found = self.search.search(query)
        logger.info("search_skills: query=%r found=%s", query, [s.id for s in found])
        if not found:
            return "No skills found. Carry on without a skill."
        return _render(found)


class _KeywordRanker:
    def __init__(self, texts: Mapping[str, str]) -> None:
        self._docs = {key: Counter(_WORD.findall(text.lower())) for key, text in texts.items()}
        self._sizes = {key: sum(words.values()) for key, words in self._docs.items()}
        self._mean_size = sum(self._sizes.values()) / max(1, len(self._sizes)) or 1.0
        self._doc_counts = Counter(word for words in self._docs.values() for word in words)

    def rank(self, query: str) -> list[str]:
        scores: dict[str, float] = {}
        for word in set(_WORD.findall(query.lower())):
            count = self._doc_counts.get(word, 0)
            if not count:
                continue
            weight = math.log(1 + (len(self._docs) - count + 0.5) / (count + 0.5))
            for key, words in self._docs.items():
                n = words.get(word, 0)
                if n:
                    size = 0.25 + 0.75 * self._sizes[key] / self._mean_size
                    scores[key] = scores.get(key, 0.0) + weight * n * 2.5 / (n + 1.5 * size)
        return sorted(scores, key=lambda key: (-scores[key], key))


def _skill_text(skill: Skill) -> str:
    return f"{skill.name}: {skill.description}"


def _row_key(skill_id: str, skill: Skill) -> str:
    digest = hashlib.sha256(_skill_text(skill).encode()).hexdigest()[:16]
    return f"{skill_id}#{digest}"


def _shorten(text: str) -> str:
    text = text.strip()
    if len(text) <= _MAX_QUERY_CHARS:
        return text
    half = _MAX_QUERY_CHARS // 2
    return f"{text[:half]}\n{text[-half:]}"


def _render(skills: list[Skill]) -> str:
    lines = []
    for skill in skills:
        description = " ".join(skill.description.split())
        if len(description) > _MAX_DESCRIPTION_CHARS:
            description = f"{description[:_MAX_DESCRIPTION_CHARS]}…"
        lines.append(f"- {skill.id}: {html.escape(description, quote=False)}")
    return "\n".join(lines)


__all__ = [
    "SEARCH_SKILLS_NAME",
    "SearchSkillsTool",
    "SkillIndex",
    "SkillSearch",
    "search_prompt_section",
    "shared_index",
]
