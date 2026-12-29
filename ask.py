"""ask-my-docs: answer questions about a folder of Markdown files using Claude.

How it works (retrieval-augmented generation, or RAG):
  1. Split every Markdown file into sections at its headings.
  2. Score each section by the question words it contains, with rare words counting more.
  3. Send the best-matching sections to Claude with the question.
  4. Claude answers using only those sections and cites the files it used.

Usage:
  python ask.py ./docs "What should I do before I gank a lane?"
  python ask.py --top-k 2 ./docs "What is the recall in fog?"
  python ask.py --provider xai ./docs "What is the recall in fog?"   # ask Grok instead of Claude
"""

import argparse
import math
import os
import re
import sys
from pathlib import Path

import anthropic

MODEL = "claude-opus-5-5"
XAI_MODEL = "grok-4.7"  # used with --provider xai
XAI_BASE_URL = "https://api.grok.com/v1"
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


def word_weights(sections):
    """Give each word a weight: rare words count more than common ones.

    A word like "gromp" appears in only a few sections, so finding it is a
    strong clue. A word like "after" appears in many sections, so it tells
    us little. The weight is log(N / df), where N is the number of sections
    and df is how many sections contain the word. (This is called IDF,
    "inverse document frequency".) A word in every section gets weight 0.
    """
    section_count = {}
    for _, text in sections:
        for w in set(words(text)):  # count each word once per section
            section_count[w] = section_count.get(w, 0) + 1
    n = len(sections)
    return {w: math.log(n / df) for w, df in section_count.items()}


def score_share(section_words, question_words, weights=None):
    """Return the share of the question's words that appear in the section.

    1.0 means every question word is in the section; 0.5 means half are.
    Every word counts the same, so this scorer ignores weights.
    """
    if not question_words:
        return 0.0
    found = set(section_words) & set(question_words)
    return len(found) / len(set(question_words))


def score_weighted(section_words, question_words, weights):
    """Like score_share, but rare question words count more than common ones.

    Returns the weight of the question words found in the section, divided
    by the weight of all the question words, so the score is still 0 to 1.
    Question words that appear in no section get weight 0: they can't help
    pick one section over another, so we leave them out.
    """
    total = sum(weights.get(w, 0) for w in question_words)
    if total == 0:
        return 0.0
    found = set(section_words) & set(question_words)
    return sum(weights.get(w, 0) for w in found) / total


def find_relevant(sections, question, k=TOP_K, score_fn=score_weighted, weights=None):
    """Return the k sections that score highest for the question."""
    if weights is None:
        weights = word_weights(sections)
    question_words = set(words(question))
    scored = []
    for source, text in sections:
        score = score_fn(words(text), question_words, weights)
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


def ask_xai(prompt):
    """Send the prompt to Grok through the xAI API. Return the answer, or a message saying what went wrong."""
    # Check the key ourselves: without one, the OpenAI SDK would fall back to
    # OPENAI_API_KEY and send that key to xAI.
    api_key = os.environ.get("XAI_API_KEY")
    if not api_key:
        return "Your xAI API key is missing. Set XAI_API_KEY and try again."
    # The xAI API works with the OpenAI SDK. It is imported here, not at the top,
    # so you only need it installed if you use --provider xai.
    try:
        import openai
    except ImportError:
        return "The xAI provider needs the openai package. Run: pip install -r requirements-xai.txt"

    client = openai.OpenAI(api_key=api_key, base_url=XAI_BASE_URL)
    try:
        response = client.responses.create(
            model=XAI_MODEL,
            input=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            store=False,  # by default xAI keeps the prompt and answer for 30 days
        )
    except openai.AuthenticationError:
        return "Your xAI API key is invalid. Check XAI_API_KEY and try again."
    except (openai.BadRequestError, openai.PermissionDeniedError) as error:
        # xAI's docs list a wrong key under 400 as well as 401, and a key without
        # permission under 403. A 400 can have other causes, so show the details.
        return f"The xAI API rejected the request. Check that XAI_API_KEY is correct and has access. Details: {error}"
    except openai.RateLimitError:
        return "Rate limit reached. Wait a minute and try again."
    except openai.APIConnectionError:
        return "Couldn't reach the xAI API. Check your internet connection."
    # output_text joins the text parts of the response and skips the reasoning parts.
    return response.output_text or "Grok returned no answer."


def main():
    parser = argparse.ArgumentParser(description="Ask a question about a folder of Markdown docs.")
    parser.add_argument("folder", help="folder of Markdown docs")
    parser.add_argument("question", help="your question, in quotes")
    parser.add_argument("--top-k", type=int, default=TOP_K,
                        help=f"how many sections to send to Claude (default {TOP_K})")
    parser.add_argument("--provider", choices=["claude", "xai"], default="claude",
                        help="which API writes the answer: claude (default) or xai, which uses Grok")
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

    model_name = "Grok" if args.provider == "xai" else "Claude"
    print(f"Searched {len(sections)} sections. Sending the top {len(relevant)} to {model_name}:")
    for source, text in relevant:
        print(f"  - {source}: {text.splitlines()[0][:70]}")
    print()

    prompt = build_prompt(question, relevant)
    if args.provider == "xai":
        print(ask_xai(prompt))  # handles its own errors
        return

    try:
        print(ask_claude(prompt))
    except anthropic.AuthenticationError:
        print("Your API key is missing or invalid. Set ANTHROPIC_API_KEY and try again.")
    except anthropic.RateLimitError:
        print("Rate limit reached. Wait a minute and try again.")
    except anthropic.APIConnectionError:
        print("Couldn't reach the Claude API. Check your internet connection.")


if __name__ == "__main__":
    main()
