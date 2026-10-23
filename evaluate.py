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

from ask import TOP_K, find_relevant, load_sections, score_share


def score_count(section_words, question_words):
    """The old scorer: count every question word in the section, repeats included.

    Kept here only so --compare can show the difference. Long sections win
    with this scorer just because they contain more words.
    """
    return sum(1 for w in section_words if w in question_words)


def load_questions(path):
    """Read the list of test questions from a JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_eval(sections, questions, docs, k, score_fn):
    """Retrieve sections for each question and record whether the right file came back."""
    results = []
    for q in questions:
        relevant = find_relevant(sections, q["question"], k=k, score_fn=score_fn)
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


def print_comparison(old, new, k):
    """Show the old and new recall side by side, and which questions changed."""
    print(f"Old scorer (raw word count):     {recall_line(old, k)}")
    print(f"New scorer (share of words):     {recall_line(new, k)}")
    print()
    changes = [(o, n) for o, n in zip(old, new) if o["passed"] != n["passed"]]
    if not changes:
        print("No question changed between PASS and FAIL.")
    for o, n in changes:
        before = "PASS" if o["passed"] else "FAIL"
        after = "PASS" if n["passed"] else "FAIL"
        print(f"{n['id']}  {before} -> {after}  {n['question']}")
    print(f"\n(Only {len(new)} questions, so treat this as a rough check, not a precise score.)")


def main():
    parser = argparse.ArgumentParser(description="Measure how often retrieval finds the right file.")
    parser.add_argument("--docs", required=True, help="folder of Markdown docs")
    parser.add_argument("--questions", default="eval/questions.json", help="JSON file of test questions")
    parser.add_argument("--top-k", type=int, default=TOP_K, help=f"sections to retrieve (default {TOP_K})")
    parser.add_argument("--compare", action="store_true", help="compare the old scorer with the new one")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be 1 or more")

    sections = load_sections(args.docs)
    questions = load_questions(args.questions)

    if args.compare:
        old = run_eval(sections, questions, args.docs, args.top_k, score_count)
        new = run_eval(sections, questions, args.docs, args.top_k, score_share)
        print_comparison(old, new, args.top_k)
    else:
        print_report(run_eval(sections, questions, args.docs, args.top_k, score_share), args.top_k)


if __name__ == "__main__":
    main()
