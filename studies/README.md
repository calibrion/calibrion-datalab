# Studies

One folder per study. A study asks one question of one public dataset and answers it with
numbers anyone can reproduce.

## What a study contains

| File | What |
|---|---|
| `README.md` | The question, the dataset and its licence, how to run it, the main numbers, and a link to the write-up |
| `study.py` (or a notebook) | The analysis. It imports its methods from `calibrion_datalab` |

## Rules

1. **No data in the repository.** Download the dataset from Hugging Face in the code, at a
   pinned `revision`, into the study's own `data/` folder. That folder and `figures/` are
   ignored by git.
2. **Methods live in the package.** If a study needs a measure that is not in
   `src/calibrion_datalab`, add it there with a test, and import it. A study file holds
   what is particular to its dataset: loading, the columns, the tables and plots.
3. **Numbers in the README come from the code.** Say which command prints them.
4. **State the dataset's licence**, and do not publish a derived dataset the licence does
   not allow.

## Adding one

Copy `helpsteer3/` as a starting point, rename it after the dataset, and open a pull
request. If you would like to run a study with us, open an issue describing the dataset and
the question.

Studies are not part of the published package: only `src/calibrion_datalab` is built. What
they need beyond the package is the `studies` dependency group in `pyproject.toml`.
