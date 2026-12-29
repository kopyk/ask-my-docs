# ask-my-docs

[![CI](https://github.com/kopyk/ask-my-docs/actions/workflows/ci.yml/badge.svg)](https://github.com/kopyk/ask-my-docs/actions/workflows/ci.yml)

Ask questions about a folder of Markdown documentation and get answers from Claude, with sources.

```text
$ python ask.py eval/fixtures/docs "What should I check before I gank a lane?"
Searched 124 sections. Sending the top 4 to Claude:
  - eval/fixtures/docs/samples/rag-tutorial.md: ## Step 5: Run it
  - eval/fixtures/docs/decision-rules.md: ### Read Your Own Lane States First
  - eval/fixtures/docs/glossary.md: ## Pathing & Clearing
  - eval/fixtures/docs/common-mistakes.md: ## 4. Forcing Ganks After a Failed Attempt
  ...
```

This is a small example of **retrieval-augmented generation (RAG)**: instead of asking a model
to answer from memory, you first find the relevant parts of your own documents and give the model only those.
Grounding answers in source text makes them more accurate and easier to check.

## How it works

1. **Load.** `load_sections()` reads every `.md` file and splits it into sections at each heading.
2. **Retrieve.** `find_relevant()` scores each section by which of the question's words it contains
   (ignoring common words like "the" and "how"). Rare words count more: "gromp" appears in only 2 of
   124 sections, so finding it is a strong clue, while "after" appears in many sections and tells you little.
   `word_weights()` gives each word the weight log(N / df), where N is the number of sections and df is
   how many contain the word (this is called *IDF*). A section's score is the weight of the question words
   it contains divided by the weight of all the question words, so it runs from 0 to 1.
   Each word counts once, so long sections don't win just by being long. It keeps the top 4;
   when two sections tie, the shorter one goes first.
3. **Generate.** `ask_claude()` sends those sections and the question to Claude. The system prompt tells
   Claude to answer only from the sections, say so when they don't cover the question, and list its sources.

## Setup

**Requirements:** Python 3.10 or later and an [Anthropic API key](https://platform.claude.com/settings/keys).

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

   To send more or fewer sections to Claude (the default is 4), use `--top-k`:

   ```bash
   python ask.py --top-k 2 path/to/docs "What is the recall in fog?"
   ```

## Use the xAI API instead of Claude

Claude is the default. To have Grok write the answer through the [xAI API](https://docs.x.ai), install
the extra requirement, set your xAI key and pass `--provider xai`:

```bash
pip install -r requirements-xai.txt    # the OpenAI SDK plus the core requirements
export XAI_API_KEY="your-key-here"     # Windows PowerShell: $env:XAI_API_KEY="your-key-here"
python ask.py --provider xai path/to/docs "What is the recall in fog?"
```

Retrieval, the prompt and the system prompt are the same for both; only the last step changes.
`ask_xai()` calls xAI's Responses API through the OpenAI SDK, which xAI's docs show pointed at their
base URL. The model is `grok-4.7`; to use another, change `XAI_MODEL` at the top of `ask.py`. The
request sets `store=False`, because xAI otherwise keeps the prompt and answer for 30 days.

**Not yet run against the live API.** The tests cover this path with a stubbed client, written from
xAI's documentation, so they check the request the code builds and how it handles responses and errors,
not that xAI accepts it.

## Evaluate retrieval

`evaluate.py` checks whether retrieval finds the right file for 10 test questions in
`eval/questions.json`, each paired with the file that holds its answer:

```bash
python evaluate.py
python evaluate.py --top-k 2 --compare
```

By default it searches `eval/fixtures/docs`, a frozen copy of the 14 Markdown files (124 sections) the
questions were written against. The copy lives in this repo so the numbers below reproduce exactly;
see [`eval/fixtures/README.md`](eval/fixtures/README.md) for where it came from. Use `--docs` to
evaluate a different folder and `--questions` to use your own question file.

It prints PASS or FAIL for each question and a **recall@k** score: the share of questions whose
answer file was among the top k sections retrieved. `--compare` runs three scorers side by side and lists
the questions where they disagree:

- **count:** how many times question words appear in the section (the first version; favors long sections)
- **share:** the share of question words the section contains, each word counting the same
- **weighted:** like share, but rare words count more (the current default)

Results on the frozen docs in `eval/fixtures/docs`, from `python evaluate.py --compare` at
`--top-k 2`, `4` and `8`:

| Scorer | Recall@2 | Recall@4 | Recall@8 |
|--------|----------|----------|----------|
| count | 9/10 | 10/10 | 10/10 |
| share | 9/10 | 9/10 | 9/10 |
| weighted | 9/10 | 10/10 | 10/10 |

The one question that differs is Q01, "How long until Gromp comes back after I kill it?", which is
worded differently from the docs on purpose: it shares only the word "gromp" with the right section.
`share` misses it because "after" and "kill" count as much as "gromp". `weighted` finds it at k=4,
but not at k=2: "until" appears in only one section, so it counts even more than "gromp".

`--min-recall` makes the script exit with status 1 when recall@k is below a share you choose, so a
CI job can fail the build if a change makes retrieval worse:

```bash
python evaluate.py --top-k 4 --min-recall 1.0
```

The evaluation doesn't call Claude, so you don't need an API key, but the `anthropic` package must be
installed (step 1 of Setup). Ten questions is a small sample, so treat the score as a rough check.

## Use it from Claude Code or Claude Desktop (MCP)

`mcp_server.py` offers the same retrieval as a tool that Claude Code or Claude Desktop can call.
MCP (the Model Context Protocol) is a standard way to give an AI app tools. The tool,
`search_docs(question, top_k=4)`, returns the best-matching sections with their source paths, and the
app reads them and writes the answer itself. The server only searches, so it needs no API key, but it
imports `ask.py`, so `requirements-mcp.txt` pulls in the core requirements as well as the MCP SDK.

```bash
pip install -r requirements-mcp.txt    # the MCP SDK plus the core requirements
python mcp_server.py path/to/docs    # speaks MCP over stdin/stdout; normally the app starts it for you
```

Claude Code, from the folder of the project you want to use it in:

```bash
claude mcp add ask-my-docs -- /path/to/ask-my-docs/.venv/bin/python /path/to/ask-my-docs/mcp_server.py /path/to/docs
```

Claude Desktop, in `claude_desktop_config.json` (Settings > Developer > Edit Config):

```json
{
  "mcpServers": {
    "ask-my-docs": {
      "command": "/path/to/ask-my-docs/.venv/bin/python",
      "args": ["/path/to/ask-my-docs/mcp_server.py", "/path/to/docs"]
    }
  }
}
```

Replace the `/path/to/...` placeholders with real paths (on Windows the interpreter is
`.venv\Scripts\python.exe`). Then ask Claude something like "Use ask-my-docs to find what the docs say
about recall in fog." `tests/test_mcp_server.py` checks the tool through the SDK's own client, both in
memory and by starting `python mcp_server.py` as a subprocess over stdio, the way the apps do.

## Tests and evaluation

The tests run without an API key or network access: the Claude and xAI calls are replaced with
stand-ins.

```bash
pip install -r requirements-dev.txt
pytest
```

`tests/test_ask.py` covers loading, scoring, retrieval, prompt building, the command-line checks and the
mocked Claude call (refusals, joining text blocks, friendly error messages). `tests/test_xai.py` covers
`--provider xai` (choosing the provider, the request, reading the answer, each error message) and is
skipped if the `openai` package isn't installed. `tests/test_evaluate.py`
checks `evaluate.py` itself, including that it reproduces the results table above, cell by cell, against
the frozen docs.

Every push and pull request runs the tests and `python evaluate.py --top-k 4 --min-recall 1.0` on
Python 3.10 and 3.13 through GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)).
The badge at the top of this page shows the latest result.

## Limitations

- **Keyword matching only.** Retrieval matches exact words, so a question about "attacking early"
  won't find a section that only says "invade." Real systems use *embeddings*, which match by meaning.
- **Markdown only.** PDFs and other formats aren't read.

## Ideas for next steps

- Use embeddings to match by meaning, so "comes back" can find "respawn", then rerun `evaluate.py`.
- Evaluate answer quality, not just retrieval: grade Claude's answers with a rubric like
  [this eval rubric](https://ai.jordanyan.com/docs/ai/eval-rubric).
