"""Tests for memory.store and memory.extractor."""

from __future__ import annotations

import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from terno_agent.memory.store import MemoryStore, _slugify
from terno_agent.memory.types import MemoryEntry, MemoryType
from terno_agent.rag.embeddings import EmbeddingError


# ── _slugify ────────────────────────────────────────────────────────── #

def test_slugify_basic():
    assert _slugify("Hello World") == "hello-world"


def test_slugify_empty():
    assert _slugify("   ") == "memory"


def test_slugify_special_chars():
    assert _slugify("foo@bar#baz") == "foo-bar-baz"


def test_slugify_long():
    assert len(_slugify("a" * 200)) <= 64


# ── _parse_markdown ─────────────────────────────────────────────────── #

def test_parse_markdown_no_frontmatter(tmp_path):
    store = MemoryStore(workdir=tmp_path)
    assert store._parse_markdown("no frontmatter here") is None


def test_parse_markdown_single_delimiter(tmp_path):
    store = MemoryStore(workdir=tmp_path)
    # Only one `---` → split("---", 2) raises ValueError → returns None
    assert store._parse_markdown("---\nfoo bar\n") is None


def test_parse_markdown_comment_lines_in_frontmatter(tmp_path):
    store = MemoryStore(workdir=tmp_path)
    text = (
        "---\n"
        "# This is a comment\n"
        "name: test-mem\n"
        "description: a test\n"
        "metadata:\n"
        "  type: user\n"
        "---\n\n"
        "body text"
    )
    entry = store._parse_markdown(text)
    assert entry is not None
    assert entry.name == "test-mem"
    assert entry.type == MemoryType.USER


def test_parse_markdown_missing_name(tmp_path):
    store = MemoryStore(workdir=tmp_path)
    text = "---\ndescription: desc\nmetadata:\n  type: user\n---\nbody"
    assert store._parse_markdown(text) is None


def test_parse_markdown_bad_type(tmp_path):
    store = MemoryStore(workdir=tmp_path)
    text = "---\nname: foo\ndescription: desc\nmetadata:\n  type: invalid\n---\nbody"
    assert store._parse_markdown(text) is None


# ── save / read / delete / list_all ──────────────────────────────── #

def _make_entry(name="test-mem", body="body"):
    return MemoryEntry(
        name=name, description="desc", type=MemoryType.USER, body=body,
    )


def test_save_and_read(tmp_path):
    store = MemoryStore(workdir=tmp_path)
    entry = _make_entry()
    path = store.save(entry)
    assert path.exists()
    loaded = store.read("test-mem")
    assert loaded is not None
    assert loaded.name == "test-mem"


def test_save_slugifies_bad_name(tmp_path):
    store = MemoryStore(workdir=tmp_path)
    entry = _make_entry(name="Bad Name!!!")
    path = store.save(entry)
    assert "bad-name" in path.name


def test_save_with_embedder(tmp_path):
    embedder = MagicMock()
    embedder.embed.return_value = [[0.1, 0.2, 0.3]]
    store = MemoryStore(workdir=tmp_path, embedder=embedder)
    entry = _make_entry()
    store.save(entry)
    embedder.embed.assert_called_once()
    # Vector should have been upserted
    assert store.vector_store is not None


def test_save_with_embedder_error(tmp_path):
    embedder = MagicMock()
    embedder.embed.side_effect = EmbeddingError("fail")
    store = MemoryStore(workdir=tmp_path, embedder=embedder)
    entry = _make_entry()
    path = store.save(entry)
    assert path.exists()


def test_save_with_embedder_empty_vector(tmp_path):
    embedder = MagicMock()
    embedder.embed.return_value = [[]]
    store = MemoryStore(workdir=tmp_path, embedder=embedder)
    entry = _make_entry()
    path = store.save(entry)
    assert path.exists()


def test_delete_existing(tmp_path):
    store = MemoryStore(workdir=tmp_path)
    store.save(_make_entry())
    assert store.delete("test-mem") is True


def test_delete_nonexistent(tmp_path):
    store = MemoryStore(workdir=tmp_path)
    assert store.delete("nope") is False


def test_read_nonexistent(tmp_path):
    store = MemoryStore(workdir=tmp_path)
    assert store.read("nope") is None


def test_read_oserror(tmp_path):
    store = MemoryStore(workdir=tmp_path)
    store.save(_make_entry())
    with patch.object(Path, "read_text", side_effect=OSError("boom")):
        assert store.read("test-mem") is None


def test_list_all_empty(tmp_path):
    store = MemoryStore(workdir=tmp_path)
    assert store.list_all() == []


def test_list_all_with_filter(tmp_path):
    store = MemoryStore(workdir=tmp_path)
    store.save(_make_entry("mem-a"))
    store.save(MemoryEntry(name="mem-b", description="d", type=MemoryType.FEEDBACK, body="b"))
    all_entries = store.list_all()
    assert len(all_entries) == 2
    user_only = store.list_all(type_=MemoryType.USER)
    assert len(user_only) == 1
    assert user_only[0].name == "mem-a"


def test_list_all_skips_unreadable(tmp_path):
    store = MemoryStore(workdir=tmp_path)
    store.save(_make_entry())
    # Write a corrupt file
    (store.dir / "bad.md").write_text("not a valid memory file")
    entries = store.list_all()
    assert len(entries) == 1


def test_list_all_oserror_skip(tmp_path):
    store = MemoryStore(workdir=tmp_path)
    store.save(_make_entry())
    original_glob = Path.glob

    def patched_glob(self_path, pattern):
        results = list(original_glob(self_path, pattern))
        bad = tmp_path / ".terno" / "memory" / "broken.md"
        bad.write_text("placeholder")
        results.append(bad)
        return results

    with patch.object(Path, "glob", patched_glob):
        with patch.object(Path, "read_text", side_effect=OSError("boom")):
            entries = store.list_all()
    assert entries == []


def test_list_all_nonexistent_dir(tmp_path):
    store = MemoryStore(workdir=tmp_path)
    import shutil
    shutil.rmtree(store.dir)
    assert store.list_all() == []


# ── search ───────────────────────────────────────────────────────── #

def test_search_no_embedder(tmp_path):
    store = MemoryStore(workdir=tmp_path)
    assert store.search("hello") == []


def test_search_empty_query(tmp_path):
    embedder = MagicMock()
    store = MemoryStore(workdir=tmp_path, embedder=embedder)
    assert store.search("   ") == []
    embedder.embed.assert_not_called()


def test_search_embed_error(tmp_path):
    embedder = MagicMock()
    embedder.embed.side_effect = EmbeddingError("fail")
    store = MemoryStore(workdir=tmp_path, embedder=embedder)
    assert store.search("hello") == []


def test_search_empty_vectors(tmp_path):
    embedder = MagicMock()
    embedder.embed.return_value = []
    store = MemoryStore(workdir=tmp_path, embedder=embedder)
    assert store.search("hello") == []


# ── introspection ────────────────────────────────────────────────── #

def test_dir_property(tmp_path):
    store = MemoryStore(workdir=tmp_path)
    assert store.dir == tmp_path.resolve() / ".terno" / "memory"


def test_vector_store_property(tmp_path):
    store = MemoryStore(workdir=tmp_path)
    assert store.vector_store is not None


def test_describe(tmp_path):
    store = MemoryStore(workdir=tmp_path)
    d = store.describe()
    assert "dir" in d
    assert "count" in d


# ── _rewrite_index ───────────────────────────────────────────────── #

def test_rewrite_index_creates_index(tmp_path):
    store = MemoryStore(workdir=tmp_path)
    store.save(_make_entry("first"))
    index = store.dir / "MEMORY.md"
    assert index.exists()
    content = index.read_text()
    assert "first" in content


def test_rewrite_index_removes_index_when_empty(tmp_path):
    store = MemoryStore(workdir=tmp_path)
    store.save(_make_entry())
    store.delete("test-mem")
    index = store.dir / "MEMORY.md"
    assert not index.exists()


# ══════════════════════════════════════════════════════════════════════
# memory.extractor
# ══════════════════════════════════════════════════════════════════════

from terno_agent.memory.extractor import (
    ExtractionResult,
    MemoryExtractor,
    _format_trace,
    _format_user_content,
    _make_counter,
)
from terno_agent.core.events import ToolResultEvent
from terno_agent.core.messages import (
    AssistantMessage,
    AttachmentManifestPart,
    FilePart,
    ImagePart,
    SystemMessage,
    TextPart,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    UserMessage,
)


# ── ExtractionResult ────────────────────────────────────────────── #

def test_extraction_result_changed():
    r = ExtractionResult()
    assert not r.changed
    r.saved = 1
    assert r.changed


def test_extraction_result_deleted_counts():
    r = ExtractionResult()
    r.deleted = 2
    assert r.changed


# ── _make_counter ────────────────────────────────────────────────── #

def test_counter_save_event():
    result = ExtractionResult()
    counter = _make_counter(result)
    event = ToolResultEvent(
        agent="extractor",
        result=ToolResult(call_id="c1", content='{"path": "/mem/foo.md"}'),
    )
    counter(event)
    assert result.saved == 1


def test_counter_delete_event():
    result = ExtractionResult()
    counter = _make_counter(result)
    event = ToolResultEvent(
        agent="extractor",
        result=ToolResult(call_id="c1", content="deleted"),
    )
    counter(event)
    assert result.deleted == 1


def test_counter_ignores_errors():
    result = ExtractionResult()
    counter = _make_counter(result)
    event = ToolResultEvent(
        agent="extractor",
        result=ToolResult(call_id="c1", content="deleted", is_error=True),
    )
    counter(event)
    assert result.deleted == 0


def test_counter_ignores_non_tool_events():
    result = ExtractionResult()
    counter = _make_counter(result)
    from terno_agent.core.events import IterationStart
    counter(IterationStart(agent="x", iteration=1))
    assert result.saved == 0 and result.deleted == 0


# ── _format_trace ────────────────────────────────────────────────── #

def test_format_trace_user_text():
    trace = [UserMessage(content="hello")]
    out = _format_trace(trace)
    assert "USER:" in out
    assert "hello" in out


def test_format_trace_skips_system():
    trace = [SystemMessage(content="secret")]
    out = _format_trace(trace)
    assert out == ""


def test_format_trace_assistant_with_tool_calls():
    trace = [
        AssistantMessage(
            content="thinking",
            tool_calls=[ToolCall(id="c1", name="read_file", arguments={})],
        )
    ]
    out = _format_trace(trace)
    assert "ASSISTANT:" in out
    assert "read_file" in out


def test_format_trace_assistant_empty_content():
    trace = [AssistantMessage(content="", tool_calls=[])]
    out = _format_trace(trace)
    # Empty assistant content should not produce ASSISTANT: line
    assert "ASSISTANT:" not in out


def test_format_trace_skips_tool_result_message():
    trace = [ToolResultMessage(results=[ToolResult(call_id="c1", content="ok")])]
    out = _format_trace(trace)
    assert out == ""


# ── _format_user_content ──────────────────────────────────────────── #

def test_format_user_content_string():
    assert _format_user_content("hello") == "hello"


def test_format_user_content_text_parts():
    parts = [TextPart(text="a"), TextPart(text="b")]
    out = _format_user_content(parts)
    assert "a" in out and "b" in out


def test_format_user_content_attachment_manifest():
    parts = [AttachmentManifestPart(text="manifest text")]
    out = _format_user_content(parts)
    assert "manifest text" in out


def test_format_user_content_image_part():
    parts = [ImagePart(attachment_id="img1", filename="pic.png", mime_type="image/png", path=Path("/img.png"))]
    out = _format_user_content(parts)
    assert "image attachment" in out
    assert "img1" in out


def test_format_user_content_file_part():
    parts = [FilePart(attachment_id="f1", filename="data.csv", mime_type="text/csv", size_bytes=100, sha256="abc", text="csv data")]
    out = _format_user_content(parts)
    assert "file attachment" in out
    assert "f1" in out


# ── MemoryExtractor.extract ──────────────────────────────────────── #

def test_extractor_empty_trace():
    llm = MagicMock()
    store = MagicMock()
    extractor = MemoryExtractor(
        llm=llm, store=store, workdir=Path("/tmp"), wait=True,
    )
    callback = MagicMock()
    extractor.on_complete = callback
    extractor.extract([SystemMessage(content="x")])
    callback.assert_called_once()
    result = callback.call_args[0][0]
    assert result.saved == 0
    assert result.deleted == 0


def test_extractor_threaded():
    llm = MagicMock()
    store = MagicMock()
    extractor = MemoryExtractor(
        llm=llm, store=store, workdir=Path("/tmp"), wait=False,
    )
    done = threading.Event()

    def on_complete(result):
        done.set()

    extractor.on_complete = on_complete
    # Empty trace → quick return
    extractor.extract([SystemMessage(content="x")])
    done.wait(timeout=5)
    assert done.is_set()


def test_format_user_content_mixed():
    parts = [
        TextPart(text="hello"),
        ImagePart(attachment_id="i1", filename="a.jpg", mime_type="image/jpeg", path=Path("/a.jpg")),
        AttachmentManifestPart(text="manifest"),
        FilePart(attachment_id="f1", filename="b.csv", mime_type="text/csv", size_bytes=50, sha256="def", text="data"),
    ]
    out = _format_user_content(parts)
    assert "hello" in out
    assert "image attachment" in out
    assert "manifest" in out
    assert "file attachment" in out


def test_format_trace_user_with_parts():
    trace = [UserMessage(content=[TextPart(text="structured")])]
    out = _format_trace(trace)
    assert "structured" in out
