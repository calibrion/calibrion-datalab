# calibrion

**Calibrion Data Lab.** Assess, repair, adapt, and build training datasets before you train.

Models are programmed by their data, and nobody debugs the data before they run it.
`calibrion` is the open-source library for doing exactly that, from a laptop, with your
own LLM keys.

```bash
pip install calibrion            # zero dependencies
pip install "calibrion[all]"     # + Hugging Face datasets, embeddings, LLM judges
```

```python
from calibrion import Dataset

ds = Dataset.from_hf("allenai/tulu-3-sft-mixture", split="train", limit=50_000)

report = ds.quality()                 # duplicates, empties, truncation, outliers, LLM jury
print(report.to_markdown())

fixed, log = ds.repair(report)        # new dataset + a log of every change
subset = fixed.adapt(query="customer support for a bank", k=5_000)
subset.to_jsonl("bank-support.jsonl")
```

Or from the shell:

```bash
calibrion quality train.jsonl
calibrion repair train.jsonl --report train.report.json
calibrion adapt train.jsonl --query "customer support for a bank" -k 5000
```

## Four modules

| Module | What it does | Component |
|---|---|---|
| `quality` | finds defects and returns a `Report` | `Check` |
| `repair` | acts on a report and returns a new `Dataset` plus a `RepairLog` | `Fix` |
| `adapt` | keeps the part of a large dataset that matches your domain | `Selector` |
| `build` | turns raw material into rows that arrive with a quality report | `Source`, `Generator` |

See [DESIGN.md](DESIGN.md) for the architecture, the full list of planned checks and
fixes, and the build order.

## Status

Pre-alpha. The core objects, the local backend, the tier 1 checks, the drop and dedupe
fixes, and the keyword selector work today. Embedding checks, the LLM jury, and the
generators are next. Everything in this repository is Apache 2.0.

## Development

```bash
uv sync --group dev
uv run pytest
uv run ruff check src tests
```
