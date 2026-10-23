"""ask-my-docs: answer questions about a folder of Markdown files using Claude.

How it works (retrieval-augmented generation, or RAG):
  1. Split every Markdown file into sections at its headings.
  2. Score each section by how many question words it contains.
  3. Send the best-matching sections to Claude with the question.
  4. Claude answers using only those sections and cites the files it used.

Usage:
  python ask.py ./docs "What should I do before I gank a lane?"
"""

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


def find_relevant(sections, question, k=TOP_K):
    """Return the k sections that share the most words with the question."""
    question_words = set(words(question))
    scored = []
    for source, text in sections:
        section_words = words(text)
        score = sum(1 for w in section_words if w in question_words)
        if score > 0:
            scored.append((score, source, text))
    scored.sort(key=lambda item: item[0], reverse=True)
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
    if len(sys.argv) != 3:
        print('Usage: python ask.py <docs-folder> "<question>"')
        sys.exit(1)
    folder, question = sys.argv[1], sys.argv[2]

    sections = load_sections(folder)
    if not sections:
        print(f"No Markdown files found in {folder}")
        sys.exit(1)

    relevant = find_relevant(sections, question)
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
