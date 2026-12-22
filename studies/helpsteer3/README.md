# HelpSteer3: how far do the annotators agree?

**Dataset.** [`nvidia/HelpSteer3`](https://huggingface.co/datasets/nvidia/HelpSteer3),
CC BY 4.0, pinned at revision `f6d14577`. Each row is a prompt with two responses, scored
by up to three annotators on a 7-point scale from -3 (response 1 is much better) to 3
(response 2 is much better). The individual scores are in `individual_preference`. NVIDIA
trains on `overall_preference`, their rounded mean.

**Question.** If the seven points are read as labels, how often do the annotators of a pair
give the same one, and what is left when only the pairs they agree on are kept?

**Write-up.** [Training on the pairs annotators are certain about](https://www.calibrion.ai/blog/helpsteer3-training-on-the-pairs-annotators-are-certain-about)

## Run it

```bash
uv run --group studies studies/helpsteer3/study.py --stats
```

The first run downloads the train split into `data/` beside the script; later runs read
that copy. `--split validation` analyses the validation split, `--plot-type both` draws
the histogram and the density plot into `figures/`.

## Method

Per row, `calibrion_datalab.agreement.row_agreement`: the share of annotator pairs that
gave the same label. With three annotators it is 1 (all the same), 1/3 (two the same) or
0 (all different). Over the dataset, `fleiss_kappa` on the rows with three annotators.

Rows whose annotators disagree on which response won are dropped first, as NVIDIA does:
they are exactly the rows where `overall_preference` is 0.

## Main numbers (train split, printed by `--stats`)

| | Rows |
|---|---|
| Raw | 38,459 |
| Annotators disagree on the winner, dropped | 2,160 (5.6%) |
| Kept | 36,299 |

| Row agreement | Rows | Share of kept |
|---|---|---|
| 0 (all different, or one annotator) | 3,598 | 9.9% |
| 1/3 (two agree) | 16,189 | 44.6% |
| 1 (all agree) | 16,512 | 45.5% |

| Agreement on | Rows with three annotators | Fleiss' kappa |
|---|---|---|
| Which response won, raw | 37,241 | 0.925 |
| The 7 labels, raw | 37,241 | 0.514 |
| The 7 labels, kept rows | 35,159 | 0.534 |

| Release | Rule | Rows | Kappa |
|---|---|---|---|
| NVIDIA's training set | winner agreed | 36,299 | 0.534 |
| Mild | row agreement of 1/3 or more | 32,701 | 0.598 |
| Strict | row agreement of 1 | 16,512 | 1.000 |

Annotators nearly always agree on which response is better, and much less on by how much.
