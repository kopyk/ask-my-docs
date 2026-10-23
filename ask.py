"""ask-my-docs: answer questions about a folder of Markdown files using Claude.

How it works (retrieval-augmented generation, or RAG):
  1. Split every Markdown file into sections at its headings.
  2. Score each section by the share of question words it contains.
  3. Send the best-matching sections to Claude with the question.
  4. Claude answers using only those sections and cites the files it used.

Usage:
  python ask.py ./docs "What should I do before I gank a lane?"
  python ask.py --top-k 2 ./docs "What is the recall in fog?"
"""

import argparse
import re
import sys
from pathlib import Path

import anthropic

MODEL = "claude-opus-5-5"
TOP_K = 4  # how many sections to send to Claude

# Common words that don't help find the right section.
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "how", "i", "in", "is", "it", "my", "of", "on", "or", "should",
    "that", "the", "this", "to", "what", "when", "where", "which", "who", "why",
    "with", "you", "your",
}

SYSTEM_PROMPT = """You answer questions about a documentation set.
Use only the documentation sections provided. If they don't contain the answer,
say that the documentation doesn't cover it. Do not guess.
End your answer with a "Sources:" line listing the files you used."""


def load_sections(folder):
    """Return a list of (source, text) pairs, one per Markdown section."""
    sections = []
    for path in sorted(Path(folder).rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        # Split before every heading line (#, ##, ###, ...).
        for chunk in re.split(r"\n(?=#{1,6} )", text):
            if chunk.strip():
                sections.append((str(path), chunk.strip()))
    return sections


def words(text):
    """Lowercase words with stopwords removed."""
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def score_share(section_words, question_words):
    """Return the share of the question's words that appear in the section.

    1.0 means every question word is in the section; 0.5 means half are.
    Counting each word once keeps long sections from winning just by being long.
    """
    if not question_words:
        return 0.0
    found = set(section_words) & set(question_words)
    return len(found) / len(set(question_words))


def find_relevant(sections, question, k=TOP_K, score_fn=score_share):
    """Return the k sections that score highest for the question."""
    question_words = set(words(question))
    scored = []
    for source, text in sections:
        score = score_fn(words(text), question_words)
        if score > 0:
            scored.append((score, source, text))
    # Highest score first. When two scores tie, the shorter section goes first.
    scored.sort(key=lambda item: (-item[0], len(item[2])))
    return [(source, text) for _, source, text in scored[:k]]


def build_prompt(question, relevant):
    """Put the retrieved sections and the question into one message."""
    parts = []
    for source, text in relevant:
        parts.append(f'<section source="{source}">\n{text}\n</section>')
    return "\n\n".join(parts) + f"\n\nQuestion: {question}"


def ask_claude(prompt):
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
        output_config={"effort": "medium"},
        # If a safety check declines the request, retry it on Anthropic's
        # recommended fallback model instead of failing.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if response.stop_reason == "refusal":
        return "Claude declined to answer this question."
    return "".join(block.text for block in response.content if block.type == "text")


def main():
    parser = argparse.ArgumentParser(description="Ask a question about a folder of Markdown docs.")
    parser.add_argument("folder", help="folder of Markdown docs")
    parser.add_argument("question", help="your question, in quotes")
    parser.add_argument("--top-k", type=int, default=TOP_K,
                        help=f"how many sections to send to Claude (default {TOP_K})")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be 1 or more")
    folder, question = args.folder, args.question

    sections = load_sections(folder)
    if not sections:
        print(f"No Markdown files found in {folder}")
        sys.exit(1)

    relevant = find_relevant(sections, question, k=args.top_k)
    if not relevant:
        print("No sections match your question. Try different words.")
        sys.exit(1)

    print(f"Searched {len(sections)} sections. Sending the top {len(relevant)} to Claude:")
    for source, text in relevant:
        print(f"  - {source}: {text.splitlines()[0][:70]}")
    print()

    try:
        print(ask_claude(build_prompt(question, relevant)))
    except anthropic.AuthenticationError:
        print("Your API key is missing or invalid. Set ANTHROPIC_API_KEY and try again.")
    except anthropic.RateLimitError:
        print("Rate limit reached. Wait a minute and try again.")
    except anthropic.APIConnectionError:
        print("Couldn't reach the Claude API. Check your internet connection.")


if __name__ == "__main__":
    main()
