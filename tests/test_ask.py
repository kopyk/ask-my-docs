"""Unit tests for ask.py.

None of these tests call the Claude API or need an API key: the parts that
would talk to Claude are replaced with small stand-ins (see fake_claude()).
Run them with `pytest` from the repo root.
"""

import math
import sys

import anthropic
import pytest

import ask


@pytest.fixture
def docs(tmp_path):
    """A tiny docs folder: two Markdown files, one of them in a subfolder."""
    (tmp_path / "intro.md").write_text(
        "# Intro\nWelcome to the jungle.\n\n## Camps\nGromp respawns after two minutes.\n",
        encoding="utf-8",
    )
    (tmp_path / "samples").mkdir()
    (tmp_path / "samples" / "api.md").write_text(
        "# API\nSend requests.\n\n## Errors\nToo many requests gives a 429 error.\n",
        encoding="utf-8",
    )
    (tmp_path / "notes.txt").write_text("Not Markdown, so it should be ignored.\n", encoding="utf-8")
    return tmp_path


# --- load_sections ---------------------------------------------------------

def test_load_sections_splits_files_at_headings(docs):
    sections = ask.load_sections(docs)

    # Two files with two headings each give four sections, files in sorted order.
    assert [source for source, _ in sections] == [
        str(docs / "intro.md"), str(docs / "intro.md"),
        str(docs / "samples" / "api.md"), str(docs / "samples" / "api.md"),
    ]
    assert [text.splitlines()[0] for _, text in sections] == ["# Intro", "## Camps", "# API", "## Errors"]
    # Each section keeps its body and has no leading or trailing blank lines.
    assert sections[1][1] == "## Camps\nGromp respawns after two minutes."


def test_load_sections_keeps_text_before_the_first_heading(tmp_path):
    (tmp_path / "a.md").write_text("\n\nPreamble line.\n\n# Heading\nBody.\n\n\n", encoding="utf-8")

    assert [text for _, text in ask.load_sections(tmp_path)] == ["Preamble line.", "# Heading\nBody."]


def test_load_sections_ignores_non_markdown_and_empty_folders(docs, tmp_path):
    assert all(source.endswith(".md") for source, _ in ask.load_sections(docs))
    assert ask.load_sections(tmp_path / "samples") != []
    (tmp_path / "empty").mkdir()
    assert ask.load_sections(tmp_path / "empty") == []


# --- words and weights -----------------------------------------------------

def test_words_lowercases_and_drops_stopwords_and_punctuation():
    assert ask.words("How long until Gromp comes back?") == ["long", "until", "gromp", "comes", "back"]
    assert ask.words("Returns a 413 error.") == ["returns", "413", "error"]
    assert ask.words("What is the") == []


def test_word_weights_are_log_n_over_df():
    sections = [("a", "gromp camp"), ("b", "camp"), ("c", "camp red red")]
    weights = ask.word_weights(sections)

    assert weights["camp"] == 0            # in every section: log(3 / 3) = 0, tells us nothing
    assert weights["gromp"] == math.log(3)  # in one of three sections
    assert weights["red"] == math.log(3)    # counted once per section, even though it appears twice


# --- scoring ---------------------------------------------------------------

def test_score_share_is_the_share_of_question_words_found():
    assert ask.score_share(["gromp", "camp"], {"gromp", "red"}) == 0.5
    assert ask.score_share(["gromp", "camp"], {"gromp"}) == 1.0
    assert ask.score_share(["gromp", "gromp"], {"gromp", "red"}) == 0.5  # repeats don't count twice
    assert ask.score_share(["gromp"], set()) == 0.0


def test_score_weighted_counts_rare_words_more():
    weights = {"gromp": 2.0, "after": 0.5}  # "gromp" is rare, "after" is common

    assert ask.score_weighted(["gromp"], {"gromp", "after"}, weights) == 2.0 / 2.5
    assert ask.score_weighted(["after"], {"gromp", "after"}, weights) == 0.5 / 2.5
    # A question word that appears in no section has no weight, so it's left out.
    assert ask.score_weighted(["gromp"], {"gromp", "zzz"}, weights) == 1.0
    assert ask.score_weighted(["gromp"], {"zzz"}, weights) == 0.0


def test_weighting_changes_which_section_wins():
    # "after" is in three of four sections, "gromp" in only one.
    sections = [("a", "gromp camp"), ("b", "after after"), ("c", "after"), ("d", "after")]

    # share: every section matches one of the two question words, so they tie
    # and the shortest section wins.
    assert ask.find_relevant(sections, "gromp after", k=1, score_fn=ask.score_share) == [("c", "after")]
    # weighted: the rare word "gromp" is worth far more than "after".
    assert ask.find_relevant(sections, "gromp after", k=1, score_fn=ask.score_weighted) == [("a", "gromp camp")]


# --- find_relevant ---------------------------------------------------------

def test_find_relevant_returns_the_best_k_sections(docs):
    sections = ask.load_sections(docs)

    top = ask.find_relevant(sections, "How long until Gromp comes back?", k=1)
    assert top == [(str(docs / "intro.md"), "## Camps\nGromp respawns after two minutes.")]

    # Sections that contain none of the question words are never returned,
    # so asking for more than that just returns what matched.
    assert len(ask.find_relevant(sections, "Gromp respawns", k=10)) == 1
    assert ask.find_relevant(sections, "zzz qqq", k=4) == []


def test_find_relevant_breaks_ties_by_shorter_section():
    # The third section is there so "gromp" isn't in every section (that would give it weight 0).
    sections = [("long", "gromp is big and strong"), ("short", "gromp"), ("other", "camp")]

    assert ask.find_relevant(sections, "gromp", k=2) == [("short", "gromp"), ("long", "gromp is big and strong")]


def test_find_relevant_ignores_words_found_in_every_section():
    # A word in every section has weight 0, so it can't pick one section over another.
    sections = [("a", "gromp camp"), ("b", "gromp")]

    assert ask.find_relevant(sections, "gromp", k=2) == []


def test_find_relevant_accepts_precomputed_weights(docs):
    sections = ask.load_sections(docs)
    weights = ask.word_weights(sections)

    assert ask.find_relevant(sections, "429 error", weights=weights) == ask.find_relevant(sections, "429 error")


# --- build_prompt ----------------------------------------------------------

def test_build_prompt_wraps_each_section_and_ends_with_the_question():
    relevant = [("docs/a.md", "# A\ntext"), ("docs/b.md", "# B")]

    assert ask.build_prompt("Why?", relevant) == (
        '<section source="docs/a.md">\n# A\ntext\n</section>\n\n'
        '<section source="docs/b.md">\n# B\n</section>\n\n'
        "Question: Why?"
    )


# --- ask_claude, with the Anthropic client replaced ------------------------

class FakeBlock:
    """One block of a Claude response, like a text block or a tool-use block."""

    def __init__(self, type, text=None):
        self.type = type
        self.text = text


class FakeResponse:
    def __init__(self, content, stop_reason="end_turn"):
        self.content = content
        self.stop_reason = stop_reason


def fake_claude(monkeypatch, response=None, error=None):
    """Replace anthropic.Anthropic with a stand-in, so no request leaves the machine.

    The stand-in returns `response` (or raises `error`) and records the keyword
    arguments of each create() call in the returned list, so tests can check
    what would have been sent.
    """
    calls = []

    class FakeMessages:
        def create(self, **kwargs):
            calls.append(kwargs)
            if error is not None:
                raise error
            return response

    class FakeBeta:
        messages = FakeMessages()

    class FakeAnthropic:
        def __init__(self, *args, **kwargs):
            self.beta = FakeBeta()

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)  # prove no key is needed
    monkeypatch.setattr(ask.anthropic, "Anthropic", FakeAnthropic)
    return calls


def test_ask_claude_joins_text_blocks_and_skips_other_blocks(monkeypatch):
    calls = fake_claude(monkeypatch, FakeResponse([
        FakeBlock("text", "Gromp respawns "),
        FakeBlock("tool_use"),
        FakeBlock("text", "after two minutes."),
    ]))

    assert ask.ask_claude("the prompt") == "Gromp respawns after two minutes."
    # The prompt went in as the user message, with the system prompt and model from ask.py.
    assert calls[0]["messages"] == [{"role": "user", "content": "the prompt"}]
    assert calls[0]["system"] == ask.SYSTEM_PROMPT
    assert calls[0]["model"] == ask.MODEL


def test_ask_claude_reports_a_refusal(monkeypatch):
    fake_claude(monkeypatch, FakeResponse([FakeBlock("text", "ignored")], stop_reason="refusal"))

    assert ask.ask_claude("the prompt") == "Claude declined to answer this question."


# --- main(): command line, retrieval output and error messages ------------

def run_main(monkeypatch, *argv):
    """Run ask.main() as if `python ask.py <argv...>` had been typed."""
    monkeypatch.setattr(sys, "argv", ["ask.py", *argv])
    ask.main()


def test_main_rejects_top_k_below_one(docs, monkeypatch, capsys):
    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, "--top-k", "0", str(docs), "hi")

    assert exit_info.value.code == 2  # argparse's usage-error status
    assert "--top-k must be 1 or more" in capsys.readouterr().err


def test_main_exits_when_no_section_matches(docs, monkeypatch, capsys):
    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, str(docs), "zzz qqq")

    assert exit_info.value.code == 1
    assert capsys.readouterr().out == "No sections match your question. Try different words.\n"


def test_main_exits_when_the_folder_has_no_markdown(tmp_path, monkeypatch, capsys):
    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, str(tmp_path), "hi")

    assert exit_info.value.code == 1
    assert capsys.readouterr().out == f"No Markdown files found in {tmp_path}\n"


def test_main_lists_sources_then_prints_the_answer(docs, monkeypatch, capsys):
    calls = fake_claude(monkeypatch, FakeResponse([FakeBlock("text", "Two minutes.\n\nSources: intro.md")]))

    run_main(monkeypatch, "--top-k", "1", str(docs), "How long until Gromp comes back?")

    assert capsys.readouterr().out == (
        "Searched 4 sections. Sending the top 1 to Claude:\n"
        f"  - {docs / 'intro.md'}: ## Camps\n"
        "\n"
        "Two minutes.\n\nSources: intro.md\n"
    )
    # The retrieved section was in the prompt Claude would have received.
    assert "Gromp respawns after two minutes." in calls[0]["messages"][0]["content"]


def make_error(error_class):
    """Build an anthropic error without the HTTP response its real constructor needs.

    `except anthropic.AuthenticationError` still catches it, because the
    stand-in is a subclass of the real error.
    """
    class StandInError(error_class):
        def __init__(self):
            Exception.__init__(self, "stand-in error for tests")

    return StandInError()


@pytest.mark.parametrize("error_class, message", [
    (anthropic.AuthenticationError, "Your API key is missing or invalid. Set ANTHROPIC_API_KEY and try again."),
    (anthropic.RateLimitError, "Rate limit reached. Wait a minute and try again."),
    (anthropic.APIConnectionError, "Couldn't reach the Claude API. Check your internet connection."),
])
def test_main_prints_a_friendly_message_for_api_errors(docs, monkeypatch, capsys, error_class, message):
    fake_claude(monkeypatch, error=make_error(error_class))

    run_main(monkeypatch, str(docs), "How long until Gromp comes back?")  # does not raise

    out = capsys.readouterr().out
    assert out.startswith("Searched 4 sections. Sending the top 1 to Claude:\n")  # only one section mentions Gromp
    assert out.endswith(f"\n{message}\n")
