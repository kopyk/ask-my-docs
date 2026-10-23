"""Check how often ask.py finds the right file for a set of test questions.

Each test question names the file that holds its answer. A question passes
if that file is among the top-k sections that find_relevant() returns.
This only tests retrieval, so it doesn't call Claude and needs no API key.

Usage:
  python evaluate.py --docs ../jungle-framework/docs
  python evaluate.py --docs ../jungle-framework/docs --top-k 2 --compare
"""

import argparse
import json
from pathlib import Path

from ask import TOP_K, find_relevant, load_sections, score_share, score_weighted, word_weights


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


def recall_line(results, k):
    """Summarize results as "Recall@4: 8/10 (80%)"."""
    passed = sum(1 for r in results if r["passed"])
    return f"Recall@{k}: {passed}/{len(results)} ({passed / len(results):.0%})"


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
    parser.add_argument("--docs", required=True, help="folder of Markdown docs")
    parser.add_argument("--questions", default="eval/questions.json", help="JSON file of test questions")
    parser.add_argument("--top-k", type=int, default=TOP_K, help=f"sections to retrieve (default {TOP_K})")
    parser.add_argument("--compare", action="store_true", help="compare the count, share and weighted scorers")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be 1 or more")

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
    else:
        print_report(run_eval(sections, questions, args.docs, args.top_k, score_weighted), args.top_k)


if __name__ == "__main__":
    main()
