"""Tests for tools/web.py — WebFetchTool, WebSearchTool, and helpers."""

from __future__ import annotations

import gzip
import zlib
from unittest.mock import MagicMock, patch

import pytest

from terno_agent.core.exceptions import ToolError
from terno_agent.tools.web import (
    WebFetchTool,
    WebSearchTool,
    _decompress,
    _fetch,
    _html_to_text,
    _parse_ddg,
    _resolve_ddg_href,
)


# ----- _decompress ----------------------------------------------------------- #


def test_decompress_identity():
    assert _decompress(b"hello", "") == b"hello"
    assert _decompress(b"hello", "identity") == b"hello"


def test_decompress_gzip():
    raw = gzip.compress(b"hello world")
    assert _decompress(raw, "gzip") == b"hello world"


def test_decompress_deflate_zlib():
    raw = zlib.compress(b"hello world")
    assert _decompress(raw, "deflate") == b"hello world"


def test_decompress_deflate_raw():
    compress = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    raw = compress.compress(b"hello world") + compress.flush()
    assert _decompress(raw, "deflate") == b"hello world"


def test_decompress_unknown_passthrough():
    assert _decompress(b"raw bytes", "br") == b"raw bytes"


# ----- _html_to_text --------------------------------------------------------- #


def test_html_to_text_simple():
    html = "<p>Hello</p><p>World</p>"
    text = _html_to_text(html)
    assert "Hello" in text
    assert "World" in text


def test_html_to_text_strips_script():
    html = "<div>visible</div><script>alert(1)</script><div>also visible</div>"
    text = _html_to_text(html)
    assert "visible" in text
    assert "alert" not in text


def test_html_to_text_strips_style():
    html = "<style>body{color:red}</style><p>content</p>"
    text = _html_to_text(html)
    assert "content" in text
    assert "color" not in text


def test_html_to_text_nested_skip():
    html = "<noscript><div>hidden</div></noscript><p>visible</p>"
    text = _html_to_text(html)
    assert "hidden" not in text
    assert "visible" in text


def test_html_to_text_pathological_input():
    html = "<p>safe" + "<" * 1000
    text = _html_to_text(html)
    assert isinstance(text, str)


def test_html_to_text_collapses_whitespace():
    html = "<p>  lots   of   spaces  </p>"
    text = _html_to_text(html)
    assert "  " not in text.replace("\n", " ").strip() or text.strip() == "lots of spaces"


# ----- _resolve_ddg_href ----------------------------------------------------- #


def test_resolve_ddg_uddg():
    href = "/l/?uddg=https%3A%2F%2Fexample.com%2Fpage&rut=abc"
    assert _resolve_ddg_href(href) == "https://example.com/page"


def test_resolve_ddg_direct_https():
    assert _resolve_ddg_href("https://example.com") == "https://example.com"


def test_resolve_ddg_protocol_relative():
    assert _resolve_ddg_href("//example.com/path") == "https://example.com/path"


def test_resolve_ddg_relative_returns_empty():
    assert _resolve_ddg_href("/relative/path") == ""


def test_resolve_ddg_no_uddg_in_l_path():
    assert _resolve_ddg_href("/l/?other=value") == ""


# ----- _parse_ddg ------------------------------------------------------------- #


def test_parse_ddg_extracts_results():
    html = (
        '<a class="result__a" href="/l/?uddg=https%3A%2F%2Fexample.com">Title</a>'
        '<a class="result__snippet">Snippet text</a>'
        '<a class="result__a" href="https://other.com">Other</a>'
        '<a class="result__snippet">Other snippet</a>'
    )
    results = _parse_ddg(html, limit=10)
    assert len(results) == 2
    assert results[0]["title"] == "Title"
    assert results[0]["url"] == "https://example.com"
    assert results[0]["snippet"] == "Snippet text"


def test_parse_ddg_respects_limit():
    html = (
        '<a class="result__a" href="https://a.com">A</a>'
        '<a class="result__snippet">S1</a>'
        '<a class="result__a" href="https://b.com">B</a>'
        '<a class="result__snippet">S2</a>'
    )
    results = _parse_ddg(html, limit=1)
    assert len(results) == 1


def test_parse_ddg_skips_unresolvable():
    html = '<a class="result__a" href="/relative/only">Bad</a>'
    results = _parse_ddg(html, limit=10)
    assert len(results) == 0


# ----- _fetch ---------------------------------------------------------------- #


def test_fetch_non_http_raises():
    with pytest.raises(ToolError, match="http\\(s\\)"):
        _fetch("ftp://example.com/file")


def test_fetch_no_scheme_raises():
    with pytest.raises(ToolError, match="http\\(s\\)"):
        _fetch("not-a-url")


def test_fetch_http_error():
    with patch("terno_agent.tools.web.urlopen") as mock_urlopen:
        from urllib.error import HTTPError
        mock_urlopen.side_effect = HTTPError(
            "http://example.com", 404, "Not Found", {}, None
        )
        with pytest.raises(ToolError, match="HTTP 404"):
            _fetch("http://example.com")


def test_fetch_url_error():
    with patch("terno_agent.tools.web.urlopen") as mock_urlopen:
        from urllib.error import URLError
        mock_urlopen.side_effect = URLError("DNS failed")
        with pytest.raises(ToolError, match="could not reach"):
            _fetch("http://example.com")


def test_fetch_timeout():
    with patch("terno_agent.tools.web.urlopen") as mock_urlopen:
        mock_urlopen.side_effect = TimeoutError("timed out")
        with pytest.raises(ToolError, match="timed out"):
            _fetch("http://example.com")


def test_fetch_oserror():
    with patch("terno_agent.tools.web.urlopen") as mock_urlopen:
        mock_urlopen.side_effect = OSError("network broke")
        with pytest.raises(ToolError, match="network error"):
            _fetch("http://example.com")


def test_fetch_success_with_encoding():
    body = gzip.compress(b"<p>hello</p>")
    mock_resp = MagicMock()
    mock_resp.__enter__ = lambda s: s
    mock_resp.__exit__ = lambda s, *a: None
    mock_resp.read.return_value = body
    mock_resp.headers = {"Content-Type": "text/html", "Content-Encoding": "gzip"}
    with patch("terno_agent.tools.web.urlopen", return_value=mock_resp):
        text, ctype = _fetch("http://example.com")
        assert "hello" in text
        assert "html" in ctype


def test_fetch_truncation():
    mock_resp = MagicMock()
    mock_resp.__enter__ = lambda s: s
    mock_resp.__exit__ = lambda s, *a: None
    mock_resp.read.return_value = b"x" * 2_000_002
    mock_resp.headers = {"Content-Type": "text/plain", "Content-Encoding": ""}
    with patch("terno_agent.tools.web.urlopen", return_value=mock_resp):
        text, _ = _fetch("http://example.com")
        assert "truncated" in text


def test_fetch_decompress_error():
    mock_resp = MagicMock()
    mock_resp.__enter__ = lambda s: s
    mock_resp.__exit__ = lambda s, *a: None
    mock_resp.read.return_value = b"not gzip data"
    mock_resp.headers = {"Content-Type": "text/html", "Content-Encoding": "gzip"}
    with patch("terno_agent.tools.web.urlopen", return_value=mock_resp):
        with pytest.raises(ToolError, match="failed to decode"):
            _fetch("http://example.com")


# ----- WebFetchTool ---------------------------------------------------------- #


def test_web_fetch_schema():
    tool = WebFetchTool()
    s = tool.schema
    assert s.name == "web_fetch"
    assert "url" in s.parameters["properties"]
    assert "url" in s.parameters["required"]


def test_web_fetch_empty_url():
    tool = WebFetchTool()
    with pytest.raises(ToolError, match="requires a 'url'"):
        tool.run(url="")


def test_web_fetch_negative_max_chars():
    tool = WebFetchTool()
    with pytest.raises(ToolError, match="max_chars must be positive"):
        tool.run(url="http://example.com", max_chars=-1)


def test_web_fetch_html_stripped():
    with patch("terno_agent.tools.web._fetch") as mock_fetch:
        mock_fetch.return_value = ("<p>Hello World</p>", "text/html; charset=utf-8")
        tool = WebFetchTool()
        result = tool.run(url="http://example.com")
        assert "Hello World" in result


def test_web_fetch_non_html_passthrough():
    with patch("terno_agent.tools.web._fetch") as mock_fetch:
        mock_fetch.return_value = ('{"key": "value"}', "application/json")
        tool = WebFetchTool()
        result = tool.run(url="http://example.com/api")
        assert '"key"' in result


def test_web_fetch_text_truncation():
    with patch("terno_agent.tools.web._fetch") as mock_fetch:
        mock_fetch.return_value = ("A" * 200, "text/plain")
        tool = WebFetchTool()
        result = tool.run(url="http://example.com", max_chars=50)
        assert "truncated" in result
        assert len(result.split("\n")[0]) == 50


# ----- WebSearchTool --------------------------------------------------------- #


def test_web_search_schema():
    tool = WebSearchTool()
    s = tool.schema
    assert s.name == "web_search"
    assert "query" in s.parameters["properties"]
    assert "query" in s.parameters["required"]


def test_web_search_empty_query():
    tool = WebSearchTool()
    with pytest.raises(ToolError, match="non-empty"):
        tool.run(query="")


def test_web_search_no_results():
    with patch("terno_agent.tools.web._fetch") as mock_fetch:
        mock_fetch.return_value = ("<html><body>No results</body></html>", "text/html")
        tool = WebSearchTool()
        result = tool.run(query="xyznonexistent")
        assert "no results" in result


def test_web_search_with_results():
    html = (
        '<a class="result__a" href="https://example.com">Example</a>'
        '<a class="result__snippet">A snippet</a>'
    )
    with patch("terno_agent.tools.web._fetch") as mock_fetch:
        mock_fetch.return_value = (html, "text/html")
        tool = WebSearchTool()
        result = tool.run(query="test")
        assert "Example" in result
        assert "example.com" in result
        assert "A snippet" in result


def test_web_search_limit_clamped():
    html = (
        '<a class="result__a" href="https://a.com">A</a><a class="result__snippet">S</a>'
        '<a class="result__a" href="https://b.com">B</a><a class="result__snippet">S</a>'
    )
    with patch("terno_agent.tools.web._fetch") as mock_fetch:
        mock_fetch.return_value = (html, "text/html")
        tool = WebSearchTool()
        result = tool.run(query="test", limit=1)
        assert "1." in result
        assert "2." not in result
