# Calibrion Data Lab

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
| [helpsteer3](studies/helpsteer3) | `nvidia/HelpSteer3` | How far do the annotators agree on the preference they gave? | [Training on the pairs annotators are certain about](https://www.calibrion.ai/blog/helpsteer3-training-on-the-pairs-annotators-are-certain-about) |

## Use a method on your own data

Not on PyPI yet. Install from GitHub:

```bash
pip install "git+https://github.com/calibrion/calibrion-datalab"
```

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
