"""Check how often ask.py finds the right file for a set of test questions.

Each test question names the file that holds its answer. A question passes
if that file is among the top-k sections that find_relevant() returns.
This only tests retrieval, so it doesn't call Claude and needs no API key.

Usage:
  python evaluate.py                       # uses the frozen docs in eval/fixtures/docs
  python evaluate.py --top-k 2 --compare
  python evaluate.py --docs path/to/other/docs --questions path/to/questions.json
"""

import argparse
import json
import sys
from pathlib import Path

from ask import TOP_K, find_relevant, load_sections, score_share, score_weighted, word_weights

# Default paths are relative to this file, not the current folder, so the eval
# gives the same result no matter where you run it from (including CI).
HERE = Path(__file__).resolve().parent
# A frozen copy of the docs the test questions were written against.
# See eval/fixtures/README.md for where it came from and why it's frozen.
DEFAULT_DOCS = HERE / "eval" / "fixtures" / "docs"
DEFAULT_QUESTIONS = HERE / "eval" / "questions.json"


def score_count(section_words, question_words, weights=None):
    """The first scorer: count every question word in the section, repeats included.

    Kept here only so --compare can show the difference. Long sections win
    with this scorer just because they contain more words. It ignores weights.
    """
    return sum(1 for w in section_words if w in question_words)


def load_questions(path):
    """Read the list of test questions from a JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_eval(sections, questions, docs, k, score_fn):
    """Retrieve sections for each question and record whether the right file came back."""
    weights = word_weights(sections)  # compute once, reuse for every question
    results = []
    for q in questions:
        relevant = find_relevant(sections, q["question"], k=k, score_fn=score_fn, weights=weights)
        # Show files relative to the docs folder, like "samples/model-card.md".
        sources = [Path(source).relative_to(docs).as_posix() for source, _ in relevant]
        results.append({
            "id": q["id"],
            "question": q["question"],
            "expected": q["expected_source"],
            "sources": sources,
            "passed": q["expected_source"] in sources,
        })
    return results


def passed_count(results):
    """Return how many questions passed."""
    return sum(1 for r in results if r["passed"])


def recall(results):
    """Return the share of questions that passed, from 0.0 (none) to 1.0 (all)."""
    return passed_count(results) / len(results)


def recall_line(results, k):
    """Summarize results as "Recall@4: 8/10 (80%)"."""
    return f"Recall@{k}: {passed_count(results)}/{len(results)} ({recall(results):.0%})"


def print_report(results, k):
    """Print PASS/FAIL for each question, then the overall recall."""
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        print(f"{status}  {r['id']}  {r['question']}")
        print(f"      expected: {r['expected']}")
        print(f"      top {k}:    {', '.join(r['sources']) or '(no matches)'}")
    print()
    print(recall_line(results, k))
    print(f"(Only {len(results)} questions, so treat this as a rough check, not a precise score.)")


def print_comparison(runs, k):
    """Show each scorer's recall, then any question whose result differs between scorers.

    runs is a list of (scorer name, results) pairs.
    """
    for name, results in runs:
        print(f"{name:<34} {recall_line(results, k)}")
    print()
    names = "  ".join(name.split()[0] for name, _ in runs)
    print(f"Questions with different results ({names}):")
    changed = False
    for i, q in enumerate(runs[0][1]):
        statuses = ["PASS" if results[i]["passed"] else "FAIL" for _, results in runs]
        if len(set(statuses)) > 1:
            changed = True
            print(f"  {q['id']}  {'  '.join(statuses)}  {q['question']}")
    if not changed:
        print("  None: every scorer got the same questions right.")
    print(f"\n(Only {len(runs[0][1])} questions, so treat this as a rough check, not a precise score.)")


def main():
    parser = argparse.ArgumentParser(description="Measure how often retrieval finds the right file.")
    parser.add_argument("--docs", default=DEFAULT_DOCS,
                        help="folder of Markdown docs (default: the frozen snapshot in eval/fixtures/docs)")
    parser.add_argument("--questions", default=DEFAULT_QUESTIONS,
                        help="JSON file of test questions (default: eval/questions.json)")
    parser.add_argument("--top-k", type=int, default=TOP_K, help=f"sections to retrieve (default {TOP_K})")
    parser.add_argument("--compare", action="store_true", help="compare the count, share and weighted scorers")
    parser.add_argument("--min-recall", type=float, default=None,
                        help="exit with status 1 if recall@k is below this share, from 0 to 1 "
                             "(for example 1.0 in CI, so a retrieval regression fails the build)")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be 1 or more")
    if args.min_recall is not None and not 0 <= args.min_recall <= 1:
        parser.error("--min-recall must be between 0 and 1")

    sections = load_sections(args.docs)
    questions = load_questions(args.questions)

    if args.compare:
        runs = [
            ("count (raw word count)", run_eval(sections, questions, args.docs, args.top_k, score_count)),
            ("share (share of words)", run_eval(sections, questions, args.docs, args.top_k, score_share)),
            ("weighted (rare words count more)",
             run_eval(sections, questions, args.docs, args.top_k, score_weighted)),
        ]
        print_comparison(runs, args.top_k)
        results = runs[-1][1]  # the weighted scorer is the one ask.py uses, so it's the one we check
    else:
        results = run_eval(sections, questions, args.docs, args.top_k, score_weighted)
        print_report(results, args.top_k)

    # Let a CI job fail the build when retrieval gets worse.
    if args.min_recall is not None and recall(results) < args.min_recall:
        # Show the count and the threshold as given, not rounded percentages: with both rounded,
        # --min-recall 0.901 against 9/10 printed "90%, below the threshold of 90%".
        print(f"\nFAIL: recall@{args.top_k} is {passed_count(results)}/{len(results)} "
              f"({recall(results):g}), below the --min-recall threshold of {args.min_recall!r}.")
        sys.exit(1)


if __name__ == "__main__":
    main()
