"""ask-my-docs as an MCP server, so Claude Code or Claude Desktop can search your docs.

MCP (the Model Context Protocol) is a standard way to give an AI app tools.
This server offers one tool, search_docs, which runs the same retrieval as
ask.py (load_sections + find_relevant) and returns the best-matching sections
with their file paths. It only searches: it never calls the Claude API, so it
needs no API key. The app that connects to it reads the sections and writes
the answer itself.

Usage:
  python mcp_server.py path/to/docs    # speaks MCP over stdin/stdout; the app starts it for you
  python mcp_server.py                 # searches the frozen docs in eval/fixtures/docs

Install the MCP SDK first:  pip install -r requirements-mcp.txt
README.md shows how to register the server with Claude Code or Claude Desktop.
"""

import argparse
from pathlib import Path

# The MCP SDK builds the tool's output schema with pydantic, which needs this
# TypedDict (not typing.TypedDict) on Python 3.10 and 3.11. The SDK installs it.
from typing_extensions import TypedDict

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from ask import TOP_K, find_relevant, load_sections, score_weighted, word_weights, words

DEFAULT_DOCS = Path(__file__).resolve().parent / "eval" / "fixtures" / "docs"


class Section(TypedDict):
    """One search hit. The SDK turns these type hints into the tool's output schema."""

    source: str   # path relative to the docs folder, like "samples/model-card.md"
    heading: str  # the section's first line, usually its Markdown heading
    text: str     # the whole section
    score: float  # 0 to 1: the share of the question's word weight found in the section


def create_server(folder):
    """Build an MCP server whose search_docs tool searches the Markdown files in folder."""
    folder = Path(folder)
    sections = load_sections(folder)
    if not sections:
        raise SystemExit(f"No Markdown files found in {folder}")
    weights = word_weights(sections)  # compute once, reuse for every search

    server = MCPServer(
        "ask-my-docs",
        instructions=(
            f"Searches {len(sections)} sections of Markdown documentation in {folder}. "
            "Call search_docs with the user's question, then answer from the sections it "
            "returns and cite their source paths. Say so if they don't cover the question."
        ),
    )

    # The decorator registers the function as a tool. Its name, docstring and
    # type hints become the tool's name, description and input schema.
    @server.tool()
    def search_docs(question: str, top_k: int = TOP_K) -> list[Section]:
        """Find the documentation sections most relevant to a question.

        Returns up to top_k sections, best match first, each with its source
        path, heading, full text and a 0-to-1 relevance score. Returns an
        empty list when no section shares a word with the question.
        """
        if top_k < 1:
            raise ToolError("top_k must be 1 or more")  # ToolError's message is shown to the model
        question_words = set(words(question))
        hits = []
        for source, text in find_relevant(sections, question, k=top_k, weights=weights):
            hits.append(Section(
                source=Path(source).relative_to(folder).as_posix(),
                heading=text.splitlines()[0],
                text=text,
                score=round(score_weighted(words(text), question_words, weights), 3),
            ))
        return hits

    return server


def main():
    parser = argparse.ArgumentParser(description="Run ask-my-docs as an MCP server over stdio.")
    parser.add_argument("folder", nargs="?", default=DEFAULT_DOCS,
                        help="folder of Markdown docs (default: the frozen snapshot in eval/fixtures/docs)")
    args = parser.parse_args()
    # run() speaks MCP over stdin/stdout by default, so nothing else may print to stdout.
    create_server(args.folder).run()


if __name__ == "__main__":
    main()
