"""Unit tests for `ask.py --provider xai`.

None of these tests call the xAI API or need an API key: openai.OpenAI is
replaced with a stand-in (see fake_xai()). The responses are built with the
SDK's own Response class, in the shape xAI's documentation shows. All of them
are skipped when the openai package isn't installed
(pip install -r requirements-xai.txt).
"""

import sys

import pytest

openai = pytest.importorskip("openai", reason="pip install -r requirements-xai.txt to run the xAI tests")

from openai.types.responses import Response  # noqa: E402  (imported after the skip check)

import ask  # noqa: E402

QUESTION = "How long until Gromp comes back?"


@pytest.fixture
def docs(tmp_path):
    """A tiny docs folder with one file and two sections."""
    (tmp_path / "intro.md").write_text(
        "# Intro\nWelcome to the jungle.\n\n## Camps\nGromp respawns after two minutes.\n",
        encoding="utf-8",
    )
    return tmp_path


def make_response(*texts):
    """A Responses API reply: a reasoning item, then a message with one output_text part per text."""
    return Response.model_construct(output=[
        {"type": "reasoning", "id": "rs_1", "summary": [], "status": "completed"},
        {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
         "content": [{"type": "output_text", "text": text, "annotations": []} for text in texts]},
    ])


def fake_xai(monkeypatch, response=None, error=None):
    """Replace openai.OpenAI with a stand-in, so no request leaves the machine.

    The stand-in returns `response` (or raises `error`). The returned dict
    records the arguments each client was created with, and those of each
    responses.create() call.
    """
    seen = {"clients": [], "requests": []}

    class FakeResponses:
        def create(self, **kwargs):
            seen["requests"].append(kwargs)
            if error is not None:
                raise error
            return response

    class FakeOpenAI:
        def __init__(self, **kwargs):
            seen["clients"].append(kwargs)
            self.responses = FakeResponses()

    monkeypatch.setenv("XAI_API_KEY", "test-key")
    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    return seen


def make_error(error_class):
    """Build an openai error without the HTTP response its real constructor needs."""
    class StandInError(error_class):
        def __init__(self):
            Exception.__init__(self, "stand-in error for tests")

    return StandInError()


def run_main(monkeypatch, *argv):
    """Run ask.main() as if `python ask.py <argv...>` had been typed."""
    monkeypatch.setattr(sys, "argv", ["ask.py", *argv])
    ask.main()


# --- choosing the provider -------------------------------------------------

@pytest.mark.parametrize("flags, expected", [
    ([], "Claude"),
    (["--provider", "claude"], "Claude"),
    (["--provider", "xai"], "Grok"),
])
def test_provider_flag_chooses_who_answers(docs, monkeypatch, capsys, flags, expected):
    monkeypatch.setattr(ask, "ask_claude", lambda prompt: "answer from Claude")
    monkeypatch.setattr(ask, "ask_xai", lambda prompt: "answer from Grok")

    run_main(monkeypatch, *flags, str(docs), QUESTION)

    assert capsys.readouterr().out == (
        f"Searched 2 sections. Sending the top 1 to {expected}:\n"
        f"  - {docs / 'intro.md'}: ## Camps\n"
        "\n"
        f"answer from {expected}\n"
    )


def test_main_rejects_an_unknown_provider(docs, monkeypatch, capsys):
    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, "--provider", "other", str(docs), "hi")

    assert exit_info.value.code == 2  # argparse's usage-error status
    assert "invalid choice: 'other'" in capsys.readouterr().err


# --- the request and the answer --------------------------------------------

def test_ask_xai_sends_the_documented_request(monkeypatch):
    seen = fake_xai(monkeypatch, make_response("Two minutes."))

    ask.ask_xai("the prompt")

    assert seen["clients"] == [{"api_key": "test-key", "base_url": "https://api.grok.com/v1"}]
    assert seen["requests"] == [{
        "model": "grok-4.7",
        "input": [
            {"role": "system", "content": ask.SYSTEM_PROMPT},
            {"role": "user", "content": "the prompt"},
        ],
        "store": False,
    }]


def test_ask_xai_joins_text_parts_and_skips_reasoning(monkeypatch):
    fake_xai(monkeypatch, make_response("Gromp respawns ", "after two minutes."))

    assert ask.ask_xai("the prompt") == "Gromp respawns after two minutes."


def test_ask_xai_says_so_when_there_is_no_text(monkeypatch):
    fake_xai(monkeypatch, make_response())

    assert ask.ask_xai("the prompt") == "Grok returned no answer."


# --- error messages --------------------------------------------------------

@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_missing_key_never_falls_back_to_the_openai_key(monkeypatch, value):
    seen = fake_xai(monkeypatch, make_response("should not be asked"))
    monkeypatch.setenv("OPENAI_API_KEY", "a-key-for-another-service")
    if value is None:
        monkeypatch.delenv("XAI_API_KEY")
    else:
        monkeypatch.setenv("XAI_API_KEY", value)

    assert ask.ask_xai("the prompt") == "Your xAI API key is missing. Set XAI_API_KEY and try again."
    assert seen == {"clients": [], "requests": []}  # stopped before creating a client


def test_missing_package_says_what_to_install(monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    monkeypatch.setitem(sys.modules, "openai", None)  # makes `import openai` raise ImportError

    assert ask.ask_xai("the prompt") == (
        "The xAI provider needs the openai package. Run: pip install -r requirements-xai.txt"
    )


REJECTED = ("The xAI API rejected the request. Check that XAI_API_KEY is correct and has access. "
            "Details: stand-in error for tests")


@pytest.mark.parametrize("error_class, message", [
    (openai.AuthenticationError, "Your xAI API key is invalid. Check XAI_API_KEY and try again."),
    (openai.BadRequestError, REJECTED),
    (openai.PermissionDeniedError, REJECTED),
    (openai.RateLimitError, "Rate limit reached. Wait a minute and try again."),
    (openai.APIConnectionError, "Couldn't reach the xAI API. Check your internet connection."),
])
def test_main_prints_a_friendly_message_for_xai_errors(docs, monkeypatch, capsys, error_class, message):
    fake_xai(monkeypatch, error=make_error(error_class))

    run_main(monkeypatch, "--provider", "xai", str(docs), QUESTION)  # does not raise

    out = capsys.readouterr().out
    assert out.startswith("Searched 2 sections. Sending the top 1 to Grok:\n")
    assert out.endswith(f"\n{message}\n")
