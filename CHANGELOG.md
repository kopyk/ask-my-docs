# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). The version
numbers were assigned from the commit history; the dates are the commit dates.

## [Unreleased]

### Added

- `eval/fixtures/docs`: a frozen copy of the 14 Markdown files (124 sections) the eval questions were
  written against, restored from the `jungle-framework` docs at commit `0435be5`. The eval used to
  read the live docs folder, and recall@4 had fallen from 10/10 to 4/10 after that site moved its
  `samples/` pages; against the snapshot the README's results table reproduces exactly.
- `evaluate.py --min-recall`: exit with status 1 when recall@k is below a threshold between 0 and 1,
  so CI catches retrieval regressions.
- `tests/`: a pytest suite covering section loading, word weighting, both scorers, retrieval, prompt
  building, the command-line checks, `ask_claude()` with the Anthropic client replaced by a stand-in
  (refusals, joining text blocks, friendly error messages), and `evaluate.py`, including a check that
  the README's results table reproduces cell by cell. No test needs an API key or the network.
- GitHub Actions CI (`.github/workflows/ci.yml`): on every push and pull request, run the tests and
  `python evaluate.py --top-k 4 --min-recall 1.0` on Python 3.10 and 3.13. Status badge in the README.
- `mcp_server.py`: an MCP server (official Python SDK 2.x, at least 2.1) with one tool,
  `search_docs(question, top_k=4)`, that returns the best-matching sections with their source paths.
  Retrieval only, no API key. Tested with the SDK's client in memory and over stdio as a subprocess.
  The SDK lives in `requirements-mcp.txt`, which also includes `requirements.txt` because the server
  imports `ask.py`; the core requirements stay SDK-free.
- `ask.py --provider xai`: send the question and sections to Grok (`grok-4.7`) through the xAI API
  instead of Claude, which stays the default. Reads `XAI_API_KEY` and has messages for a missing or
  invalid key, a rejected request, the rate limit and connection failures. It uses the OpenAI SDK, in
  `requirements-xai.txt`; the core requirements don't change. Tested with a stubbed client only, not
  yet against the live API. CI installs the new file so the tests in `tests/test_xai.py` run.
- `requirements-dev.txt`, `pytest.ini`, `eval/fixtures/README.md` and this changelog.

### Changed

- `evaluate.py`: `--docs` is no longer required; it and `--questions` default to
  `eval/fixtures/docs` and `eval/questions.json`, relative to the script, so the eval runs from any
  folder. `--compare` with `--min-recall` checks the weighted scorer, the one `ask.py` uses.
- README: the example output and results table come from runs against the frozen fixtures; new
  sections on the MCP server and on tests and CI.

## [0.3.0] - 2026-10-23

### Changed

- Rare words count more when scoring sections. `word_weights()` gives each word the weight
  log(N / df) (inverse document frequency) and the new `score_weighted()` is the default scorer.
  Question words that appear in no section get weight 0.
- `evaluate.py --compare` reports the count, share and weighted scorers side by side and lists the
  questions where they disagree.
- README: explain weighted scoring, add the comparison table and refresh the example output; links
  point to ai.jordanyan.com and the current Claude Console.

## [0.2.0] - 2026-10-23

### Added

- `ask.py --top-k` to choose how many sections go to Claude (default 4), with argparse replacing the
  bare `sys.argv` check.
- `evaluate.py`: measures recall@k over `eval/questions.json` (10 test questions, each with the file
  that holds its answer). `--compare` runs the old raw-count scorer next to the new one.

### Changed

- Sections are scored by the share of distinct question words they contain, with ties going to the
  shorter section, instead of a raw count of matching words that let long sections win.

## [0.1.0] - 2026-10-23

### Added

- `ask.py`: split every Markdown file in a folder into sections at its headings, keep the four sections
  that contain the most question words (common words like "the" ignored), and send them to Claude with
  a system prompt that asks for an answer grounded in those sections and a "Sources:" line.
- README with setup instructions, limitations and next steps.

[Unreleased]: https://github.com/kopyk/ask-my-docs/compare/b979225...HEAD
[0.3.0]: https://github.com/kopyk/ask-my-docs/compare/6d41260...b979225
[0.2.0]: https://github.com/kopyk/ask-my-docs/compare/752d2e2...6d41260
[0.1.0]: https://github.com/kopyk/ask-my-docs/commit/752d2e2
