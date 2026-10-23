# ask-my-docs

Ask questions about a folder of Markdown documentation and get answers from Claude, with sources.

```text
$ python ask.py ../jungle-framework/docs "What should I check before I gank a lane?"
Searched 96 sections. Sending the top 4 to Claude:
  - ../jungle-framework/docs/decision-rules.md: ### Read Your Own Lane States First
  ...
```

This is a small example of **retrieval-augmented generation (RAG)**: instead of asking a model
to answer from memory, you first find the relevant parts of your own documents and give the model only those.
Grounding answers in source text makes them more accurate and easier to check.

## How it works

1. **Load.** `load_sections()` reads every `.md` file and splits it into sections at each heading.
2. **Retrieve.** `find_relevant()` scores each section by how many words it shares with the question
   (ignoring common words like "the" and "how") and keeps the top 4.
3. **Generate.** `ask_claude()` sends those sections and the question to Claude. The system prompt tells
   Claude to answer only from the sections, say so when they don't cover the question, and list its sources.

## Setup

**Requirements:** Python 3.10 or later and an [Anthropic API key](https://console.anthropic.com/).

1. Create a virtual environment and install the SDK:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate      # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Set your API key:

   ```bash
   export ANTHROPIC_API_KEY="your-key-here"     # Windows PowerShell: $env:ANTHROPIC_API_KEY="your-key-here"
   ```

3. Ask a question:

   ```bash
   python ask.py path/to/docs "Your question here"
   ```

## Limitations

- **Keyword matching only.** Retrieval matches exact words, so a question about "attacking early"
  won't find a section that only says "invade." Real systems use *embeddings*, which match by meaning.
- **Longer sections score higher**, because they contain more words that can match.
- **Markdown only.** PDFs and other formats aren't read.

## Ideas for next steps

- Score sections by the share of question words they contain instead of the raw count.
- Add a `--top-k` option to control how many sections are sent.
- Write a small evaluation: 10 questions with known answers, and check how many the tool gets right.
