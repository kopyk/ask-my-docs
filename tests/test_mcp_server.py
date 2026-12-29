"""Tests for mcp_server.py, using the MCP SDK's own client.

Two kinds of connection are tested:
  - in memory: Client(server) talks to the server object directly, no subprocess
  - stdio: the client starts `python mcp_server.py` as a subprocess and talks
    to it over stdin/stdout, the way Claude Code and Claude Desktop do

All of them are skipped when the mcp package isn't installed
(pip install -r requirements-mcp.txt). None of them need an API key.
"""

import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp", reason="pip install -r requirements-mcp.txt to run the MCP server tests")

from mcp import Client, StdioServerParameters  # noqa: E402  (imported after the skip check)

import ask  # noqa: E402
import mcp_server  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
FIXTURE_DOCS = REPO / "eval" / "fixtures" / "docs"

# The SDK is async, so these tests are async too. pytest runs them through the
# anyio plugin (installed with the SDK) on the asyncio backend.
pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def server():
    """A server built on the frozen docs. Each test opens its own in-memory connection to it."""
    return mcp_server.create_server(FIXTURE_DOCS)


async def test_lists_the_search_docs_tool(server):
    async with Client(server, raise_exceptions=True) as client:
        tools = (await client.list_tools()).tools

    assert [tool.name for tool in tools] == ["search_docs"]
    assert tools[0].description.startswith("Find the documentation sections most relevant to a question.")
    # The type hints of search_docs() became its input schema.
    assert tools[0].input_schema["required"] == ["question"]
    assert tools[0].input_schema["properties"]["question"]["type"] == "string"
    # Newer versions of the mcp package leave out the generated "title", so check only what matters.
    top_k = tools[0].input_schema["properties"]["top_k"]
    assert top_k["type"] == "integer"
    assert top_k["default"] == 4


async def test_search_docs_returns_sections_with_their_source_paths(server):
    async with Client(server, raise_exceptions=True) as client:
        result = await client.call_tool("search_docs", {"question": "What is the recall in fog?", "top_k": 2})

    assert result.is_error is False
    hits = result.structured_content["result"]
    assert len(hits) == 2
    # Same answer the README and the eval expect for Q09.
    assert hits[0]["source"] == "samples/model-card.md"
    assert hits[0]["heading"] == "## 2. Performance"
    assert "fog" in hits[0]["text"].lower()
    assert 0 < hits[1]["score"] <= hits[0]["score"] <= 1
    # The model also gets each hit as a text block.
    assert [block.type for block in result.content] == ["text", "text"]
    assert "samples/model-card.md" in result.content[0].text


async def test_search_docs_defaults_to_four_sections_and_matches_ask_py(server):
    question = "What should I check about my own lanes before I gank?"
    async with Client(server, raise_exceptions=True) as client:
        result = await client.call_tool("search_docs", {"question": question})

    hits = result.structured_content["result"]
    assert len(hits) == 4
    # The tool is the same retrieval ask.py uses, just with paths made relative.
    expected = ask.find_relevant(ask.load_sections(FIXTURE_DOCS), question, k=4)
    assert [hit["source"] for hit in hits] == [Path(src).relative_to(FIXTURE_DOCS).as_posix() for src, _ in expected]
    assert [hit["text"] for hit in hits] == [text for _, text in expected]


async def test_search_docs_returns_an_empty_list_when_nothing_matches(server):
    async with Client(server, raise_exceptions=True) as client:
        result = await client.call_tool("search_docs", {"question": "zzz qqq"})

    assert result.is_error is False
    assert result.structured_content == {"result": []}


async def test_search_docs_rejects_top_k_below_one(server):
    async with Client(server, raise_exceptions=True) as client:
        result = await client.call_tool("search_docs", {"question": "recall in fog", "top_k": 0})

    # A ToolError is reported to the model as an error result, not as a crash.
    assert result.is_error is True
    assert "top_k must be 1 or more" in result.content[0].text


def test_create_server_rejects_a_folder_without_markdown(tmp_path):
    with pytest.raises(SystemExit, match="No Markdown files found"):
        mcp_server.create_server(tmp_path)


@pytest.mark.parametrize("args", [[], [str(FIXTURE_DOCS)]], ids=["default docs", "docs argument"])
async def test_server_works_over_stdio_as_a_subprocess(args):
    # This is exactly what Claude Code or Claude Desktop does with the config in the README.
    params = StdioServerParameters(command=sys.executable, args=[str(REPO / "mcp_server.py"), *args])

    async with Client(params) as client:
        tools = (await client.list_tools()).tools
        result = await client.call_tool("search_docs", {"question": "What is the recall in fog?", "top_k": 1})

    assert [tool.name for tool in tools] == ["search_docs"]
    assert result.is_error is False
    assert result.structured_content["result"][0]["source"] == "samples/model-card.md"
