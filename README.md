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
2. **Retrieve.** `find_relevant()` scores each section by the share of the question's words it contains
   (ignoring common words like "the" and "how"), so a section with 3 of 4 question words scores 0.75.
   Each word counts once, so long sections don't win just by being long. It keeps the top 4;
   when two sections tie, the shorter one goes first.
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

   To send more or fewer sections to Claude (the default is 4), use `--top-k`:

   ```bash
   python ask.py --top-k 2 path/to/docs "What is the recall in fog?"
   ```

## Evaluate retrieval

`evaluate.py` checks whether retrieval finds the right file for 10 test questions in
`eval/questions.json`, each paired with the file that holds its answer:

```bash
python evaluate.py --docs ../jungle-framework/docs
python evaluate.py --docs ../jungle-framework/docs --top-k 2 --compare
```

It prints PASS or FAIL for each question and a **recall@k** score: the share of questions whose
answer file was among the top k sections retrieved. `--compare` also runs the old word-count scorer
so you can see which questions changed.

The evaluation doesn't call Claude, so you don't need an API key, but the `anthropic` package must be
installed (step 1 of Setup). Ten questions is a small sample, so treat the score as a rough check.

## Limitations

- **Keyword matching only.** Retrieval matches exact words, so a question about "attacking early"
  won't find a section that only says "invade." Real systems use *embeddings*, which match by meaning.
- **Markdown only.** PDFs and other formats aren't read.

## Ideas for next steps

- Give rare words more weight than common ones (a technique called TF-IDF), so a specific word like
  "Gromp" counts for more than a general word like "after".
- Evaluate answer quality, not just retrieval: grade Claude's answers with a rubric like
  [this eval rubric](https://docs.jordanyan.com/docs/samples/eval-rubric).
