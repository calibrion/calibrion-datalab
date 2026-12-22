# Calibrion Data Lab

[![PyPI](https://img.shields.io/pypi/v/calibrion-datalab?include_prereleases&label=pypi)](https://pypi.org/project/calibrion-datalab/)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)](pyproject.toml)
[![CI](https://github.com/calibrion/calibrion-datalab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/calibrion/calibrion-datalab/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Blog](https://img.shields.io/badge/blog-calibrion.ai-0a7c53)](https://www.calibrion.ai/blog)

Methods for measuring the quality of training data, and the studies we ran with them.

Models are programmed by their data. This repository is where we work out, on public
datasets, which measurements actually tell good training data from bad. Each study is
published with the code that produced its numbers, so anyone can rerun it or apply the
same method to their own data.

## What is here

```
src/calibrion_datalab/   the package: the methods, as plain functions
studies/                 one folder per study, each using the package
```

| Study | Dataset | Question | Write-up |
|---|---|---|---|
| [helpsteer3](studies/helpsteer3) | `nvidia/HelpSteer3` | How far do the annotators agree on the preference they gave? | In preparation |

## Use a method on your own data

```bash
pip install --pre calibrion-datalab
```

`--pre` is needed while the only release is a development version. For the code as it is
on `main`: `pip install "git+https://github.com/calibrion/calibrion-datalab"`.

```python
from calibrion_datalab.agreement import fleiss_kappa, row_agreement

# One row is the labels its raters gave.
row_agreement([2, 2, 2])    # 1.0   all three agree
row_agreement([1, 1, 2])    # 0.33  one pair of three agrees
row_agreement([1, 2, 3])    # 0.0   no pair agrees

result = fleiss_kappa(rows)             # rows: a list of such lists
result.kappa, result.rows, result.raters
```

| Module | What it measures | State |
|---|---|---|
| `agreement` | Agreement between raters on categorical labels, per row and per dataset (Fleiss' kappa) | Used in the HelpSteer3 study |

## Run a study

```bash
git clone https://github.com/calibrion/calibrion-datalab
cd calibrion-datalab
uv run --group studies studies/helpsteer3/study.py --stats
```

A study downloads its dataset from Hugging Face at a pinned revision and keeps it in its
own `data/` folder, which is not committed. To add a study, see
[studies/README.md](studies/README.md).

## An earlier design, kept but not extended

The package also holds a `Dataset` object with `quality`, `repair` and `adapt`
operations and a `calibrion-datalab` command, written in September 2026 before any study
existed. Its checks are structural: empty fields, exact duplicates, a response equal to
its prompt, length outliers, truncated responses. It works and is tested, and
`Dataset.from_hf` / `Dataset.from_file` are handy loaders. We are not adding to it: a
method now enters the package when a study has used it. [DESIGN.md](DESIGN.md) describes
that design.

## Development

```bash
uv sync --group dev
uv run pytest
uv run ruff check src tests
```

Releases are described in [RELEASING.md](RELEASING.md). Everything in this repository is
Apache 2.0.

## Citing

If you use a method or a study from this repository, please cite it. GitHub's "Cite this
repository" button, on the right of the repository page, gives the reference in BibTeX and
APA from [CITATION.cff](CITATION.cff).
