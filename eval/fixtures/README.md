# Frozen eval fixtures

`docs/` is a **frozen snapshot** of the documentation that the retrieval
evaluation (`evaluate.py` and `eval/questions.json`) was built against.
Keep it as it is: the point of a snapshot is that `python evaluate.py`
prints the same numbers today, next year, and on someone else's machine.

## Where it came from

The 14 Markdown files are copies of the `docs/` folder of the
`jungle-framework` repository at commit `0435be5` (2026-10-23), with their
relative paths preserved (so `samples/model-card.md` is still
`samples/model-card.md`). They were restored from git history with:

```bash
git -C ../jungle-framework ls-tree -r --name-only 0435be5 docs   # list the files
git -C ../jungle-framework show 0435be5:docs/samples/model-card.md > eval/fixtures/docs/samples/model-card.md
```

## Why a snapshot

The eval originally read the live `../jungle-framework/docs` folder. When the
`samples/` pages were later moved out of that site, 6 of the 10 test questions
lost their answer file and recall@4 fell from 10/10 to 4/10, even though
nothing in `ask.py` had changed. A snapshot in this repo means the eval tests
the retrieval code, not whatever the docs happen to be today.

## If you change the snapshot

Any change to these files can change the numbers in the README's results
table and the `test_eval_reaches_documented_recall` test. If you add or edit
docs, rerun `python evaluate.py --compare` at `--top-k 2`, `4` and `8`, update
the table from the real output, and update the test.
