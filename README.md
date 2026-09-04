# calibrion

**Calibrion Data Lab.** Assess, repair, adapt, and build training datasets before you train models.

Models are programmed by their data, and few debug the data before they run it. `calibrion` providers the right tools and methods to audit, analyze repair, your dataset before you use it for training or as evaluation benchmark.

```bash
pip install calibrion
pip install "calibrion[all]"     # + embeddings and LLM judges
```

```python
from calibrion import Dataset

ds = Dataset.from_hf("allenai/tulu-3-sft-mixture", split="train", limit=50_000)
# or Dataset.from_file("train.parquet"), from_list(rows), from_pandas(df)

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

## Versioning and releases

Versions follow [Semantic Versioning](https://semver.org) with
[PEP 440](https://peps.python.org/pep-0440/) syntax for pre-releases. Before 1.0,
minor bumps may break the API.

```bash
uv version --bump patch      # 0.2.0 -> 0.2.1   bug fixes
uv version --bump minor      # 0.2.0 -> 0.3.0   new checks, fixes, selectors
uv version --bump major      # 0.2.0 -> 1.0.0   breaking changes (after 1.0)
uv version 0.3.0a1           # explicit pre-release
```

A pushed tag matching the version (`v0.3.0`) publishes to PyPI. Full steps in
[RELEASING.md](RELEASING.md).
