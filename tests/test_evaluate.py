"""Tests for evaluate.py, including a check that the README's results table reproduces.

The retrieval eval never calls Claude, so these tests need no API key.
"""

import json
import sys
from pathlib import Path

import pytest

import evaluate
from ask import find_relevant, load_sections, score_share, score_weighted, word_weights, words

REPO = Path(__file__).resolve().parent.parent
FIXTURE_DOCS = REPO / "eval" / "fixtures" / "docs"
QUESTIONS = REPO / "eval" / "questions.json"


# --- the frozen snapshot ---------------------------------------------------

def test_fixture_docs_match_the_numbers_in_the_readme():
    # The README says the questions were written against 14 files and 124 sections,
    # and that "gromp" appears in only 2 of them.
    assert len(sorted(FIXTURE_DOCS.rglob("*.md"))) == 14
    sections = load_sections(FIXTURE_DOCS)
    assert len(sections) == 124
    assert sum(1 for _, text in sections if "gromp" in words(text)) == 2


def test_evaluate_defaults_point_at_the_frozen_snapshot():
    assert evaluate.DEFAULT_DOCS == FIXTURE_DOCS
    assert evaluate.DEFAULT_QUESTIONS == QUESTIONS


# --- the documented results ------------------------------------------------

def passed_count(k, score_fn):
    """Run the eval on the frozen docs and return how many questions passed."""
    sections = load_sections(FIXTURE_DOCS)
    questions = evaluate.load_questions(QUESTIONS)
    results = evaluate.run_eval(sections, questions, FIXTURE_DOCS, k, score_fn)
    return sum(1 for r in results if r["passed"])


def test_eval_reaches_documented_recall():
    # README: the weighted scorer (the default) gets Recall@4: 10/10.
    assert passed_count(4, score_weighted) == 10


@pytest.mark.parametrize("scorer_name, score_fn, k, expected", [
    # The comparison table in the README, cell by cell.
    ("count", evaluate.score_count, 2, 9), ("count", evaluate.score_count, 4, 10), ("count", evaluate.score_count, 8, 10),
    ("share", score_share, 2, 9), ("share", score_share, 4, 9), ("share", score_share, 8, 9),
    ("weighted", score_weighted, 2, 9), ("weighted", score_weighted, 4, 10), ("weighted", score_weighted, 8, 10),
])
def test_readme_comparison_table_reproduces(scorer_name, score_fn, k, expected):
    assert passed_count(k, score_fn) == expected, f"{scorer_name} recall@{k} changed"


def test_readme_explanation_of_q01():
    # README: Q01 shares only "gromp" with the right section; "share" misses it,
    # and "weighted" finds it at k=4 but not k=2 because "until" is rarer than "gromp".
    sections = load_sections(FIXTURE_DOCS)
    weights = word_weights(sections)
    question = "How long until Gromp comes back after I kill it?"

    assert weights["until"] > weights["gromp"]
    found = lambda k, fn: any(src.endswith("foundations.md") for src, _ in find_relevant(sections, question, k=k, score_fn=fn))
    assert not found(4, score_share)
    assert not found(2, score_weighted)
    assert found(4, score_weighted)


# --- the pieces ------------------------------------------------------------

def test_score_count_counts_every_occurrence():
    assert evaluate.score_count(["gromp", "gromp", "camp"], {"gromp"}) == 2
    assert evaluate.score_count(["camp"], {"gromp"}) == 0


def test_load_questions_reads_the_json_list(tmp_path):
    path = tmp_path / "q.json"
    path.write_text(json.dumps([{"id": "Q1", "question": "Why?", "expected_source": "a.md"}]), encoding="utf-8")

    assert evaluate.load_questions(path) == [{"id": "Q1", "question": "Why?", "expected_source": "a.md"}]


def test_run_eval_records_sources_relative_to_the_docs_folder(tmp_path):
    (tmp_path / "samples").mkdir()
    (tmp_path / "samples" / "api.md").write_text("## Errors\nToo many requests gives a 429 error.\n", encoding="utf-8")
    (tmp_path / "intro.md").write_text("## Camps\nGromp respawns after two minutes.\n", encoding="utf-8")
    questions = [
        {"id": "Q1", "question": "Which error means too many requests?", "expected_source": "samples/api.md"},
        {"id": "Q2", "question": "When does Gromp respawn?", "expected_source": "samples/api.md"},
    ]

    results = evaluate.run_eval(load_sections(tmp_path), questions, tmp_path, 1, score_weighted)

    assert results[0] == {"id": "Q1", "question": questions[0]["question"], "expected": "samples/api.md",
                          "sources": ["samples/api.md"], "passed": True}
    assert results[1]["sources"] == ["intro.md"]
    assert results[1]["passed"] is False


def test_recall_and_recall_line():
    results = [{"passed": True}, {"passed": False}, {"passed": True}, {"passed": True}]

    assert evaluate.recall(results) == 0.75
    assert evaluate.recall_line(results, 4) == "Recall@4: 3/4 (75%)"


def test_print_comparison_lists_questions_where_scorers_disagree(capsys):
    same = [{"id": "Q1", "question": "A?", "passed": True}, {"id": "Q2", "question": "B?", "passed": False}]
    different = [{"id": "Q1", "question": "A?", "passed": True}, {"id": "Q2", "question": "B?", "passed": True}]

    evaluate.print_comparison([("count (raw)", same), ("weighted (rare)", different)], 2)
    out = capsys.readouterr().out
    assert "count (raw)                        Recall@2: 1/2 (50%)" in out
    assert "Q2  FAIL  PASS  B?" in out

    evaluate.print_comparison([("count (raw)", same), ("weighted (rare)", same)], 2)
    assert "None: every scorer got the same questions right." in capsys.readouterr().out


# --- main(): the command line ----------------------------------------------

def run_main(monkeypatch, *argv):
    """Run evaluate.main() as if `python evaluate.py <argv...>` had been typed."""
    monkeypatch.setattr(sys, "argv", ["evaluate.py", *argv])
    evaluate.main()


def test_main_passes_when_recall_meets_min_recall(monkeypatch, capsys):
    run_main(monkeypatch, "--top-k", "4", "--min-recall", "1.0")  # no SystemExit

    assert "Recall@4: 10/10 (100%)" in capsys.readouterr().out


def test_main_exits_1_when_recall_is_below_min_recall(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, "--top-k", "2", "--min-recall", "1.0")

    assert exit_info.value.code == 1
    assert "FAIL: recall@2 is 9/10 (0.9), below the --min-recall threshold of 1.0." in capsys.readouterr().out


def test_main_passes_when_recall_equals_min_recall(monkeypatch, capsys):
    run_main(monkeypatch, "--top-k", "2", "--min-recall", "0.9")  # 9/10 is not below 0.9

    assert "Recall@2: 9/10 (90%)" in capsys.readouterr().out


def test_main_failure_message_shows_the_threshold_as_given(monkeypatch, capsys):
    # Both numbers used to be rounded to whole percents, which printed "90%, below ... 90%" here.
    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, "--top-k", "2", "--min-recall", "0.901")

    assert exit_info.value.code == 1
    assert "FAIL: recall@2 is 9/10 (0.9), below the --min-recall threshold of 0.901." in capsys.readouterr().out


def test_main_min_recall_applies_to_the_weighted_scorer_with_compare(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, "--top-k", "2", "--compare", "--min-recall", "1.0")

    assert exit_info.value.code == 1
    assert "weighted (rare words count more)   Recall@2: 9/10 (90%)" in capsys.readouterr().out


@pytest.mark.parametrize("argv, message", [
    (["--top-k", "0"], "--top-k must be 1 or more"),
    (["--min-recall", "1.5"], "--min-recall must be between 0 and 1"),
    (["--min-recall", "-0.1"], "--min-recall must be between 0 and 1"),
])
def test_main_rejects_bad_arguments(monkeypatch, capsys, argv, message):
    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, *argv)

    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err
