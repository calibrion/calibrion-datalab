"""HelpSteer3: how far do its annotators agree on the preference they gave?

Each pair of responses was scored by up to three annotators on a 7-point scale. NVIDIA trains
on the rounded mean of those scores. This study treats the seven points as labels and asks,
row by row, whether the annotators gave the same one.

    uv run --group studies studies/helpsteer3/study.py --stats

The write-up: https://www.calibrion.ai/blog/helpsteer3-training-on-the-pairs-annotators-are-certain-about
"""

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from datasets import load_dataset, load_from_disk

from calibrion_datalab.agreement import fleiss_kappa, row_agreement

REPO = "nvidia/HelpSteer3"
# The dataset as it stood when the study was run. Pinned so the numbers can be reproduced.
REVISION = "f6d145777bcbde96137596340fab89793acd1031"
DATA_DIR = Path(__file__).resolve().parent / "data"
COLORS = {"baseline": "#2a78d6", "weighted": "#eb6834"}


def load_split(split="train", data_dir=DATA_DIR):
    """Download a split once, then load the saved copy offline."""
    data_dir = Path(data_dir)
    saved_path = data_dir / f"helpsteer3-{split}"
    if saved_path.exists():
        print(f"Loading the saved copy from {saved_path}")
        return load_from_disk(str(saved_path))

    print(f"Downloading {REPO} ({split}) at revision {REVISION[:8]} from Hugging Face")
    dataset = load_dataset(REPO, split=split, revision=REVISION)
    data_dir.mkdir(parents=True, exist_ok=True)
    # Publish only a complete snapshot so interrupted writes can be retried.
    with TemporaryDirectory(prefix=".helpsteer3-", dir=data_dir) as temporary_dir:
        snapshot_path = Path(temporary_dir) / "snapshot"
        dataset.save_to_disk(str(snapshot_path))
        snapshot_path.rename(saved_path)
    print(f"Saved to {saved_path}")
    return dataset


def same_side(scores):
    """True when every rater picked the same response (or there is only one rater)."""
    return len({int(np.sign(s)) for s in scores}) <= 1


def label_kappa(score_lists):
    """Fleiss' kappa on the 7 labels, over the rows with the most common rater count."""
    result = fleiss_kappa(score_lists)
    return result.kappa, result.observed, result.expected, result.rows


def side_kappa(score_lists):
    """Fleiss' kappa on the side alone (response 1 or response 2), on 3-rater rows."""
    result = fleiss_kappa([[int(np.sign(v)) for v in s] for s in score_lists], raters=3)
    return result.kappa, result.observed, result.expected, result.rows


def build_frame(dataset):
    df = dataset.to_pandas()
    df["scores"] = [
        [int(item["score"]) for item in row if "score" in item]
        for row in df["individual_preference"]
    ]
    df["n_raters"] = df["scores"].apply(len)
    df["preference_mean"] = df["scores"].apply(lambda x: np.mean(x) if x else 0.0)
    df["agreement"] = df["scores"].apply(row_agreement)
    df["same_side"] = df["scores"].apply(same_side)
    df["pref_k"] = df["preference_mean"] * df["agreement"]
    return df


def drop_side_splits(df):
    """NVIDIA drops every row whose raters disagree on the winner. So do we."""
    return df[df["same_side"]].copy()


def print_stats(raw, df):
    n_raw, n = len(raw), len(df)
    pct = lambda k: f"{k} ({100 * k / n:.1f}%)"
    split = raw[~raw["same_side"]]
    nv_dropped = raw[raw["overall_preference"] == 0]
    print(f"\nRaw rows: {n_raw}   raters per row: {dict(Counter(raw['n_raters']))}")
    print(f"Side-split rows: {len(split)} ({100 * len(split) / n_raw:.1f}%)   "
          f"NVIDIA-dropped rows: {len(nv_dropped)}   "
          f"identical sets: {set(split.index) == set(nv_dropped.index)}")
    print(f"Vote values used: {sorted(Counter(v for s in raw['scores'] for v in s).items())}")
    print(f"Kept rows (side splits dropped): {n}   raters per row: {dict(Counter(df['n_raters']))}")

    print("\nGlobal Fleiss' kappa (3-rater rows)")
    print("| data | agreement on | rows | P_bar | P_e | kappa |")
    print("|---|---|---|---|---|---|")
    for data_name, data, fn, on in [
        ("raw train split", raw, label_kappa, "the 7 labels"),
        ("raw train split", raw, side_kappa, "the side only"),
        ("side splits dropped", df, label_kappa, "the 7 labels"),
    ]:
        k, pb, pe, rows = fn(data["scores"].tolist())
        print(f"| {data_name} | {on} | {rows} | {pb:.3f} | {pe:.3f} | {k:.3f} |")

    print("\nRow agreement distribution")
    print("| P_i | rows |")
    print("|---|---|")
    for value in (0.0, 1 / 3, 1.0):
        print(f"| {value:.2f} | {pct(int(np.isclose(df['agreement'], value).sum()))} |")

    zero = df["agreement"] == 0
    print(f"\nP_i = 0 rows: {pct(int(zero.sum()))}   of which single-rater: {int((zero & (df['n_raters'] == 1)).sum())}"
          f"   two-rater: {int((zero & (df['n_raters'] == 2)).sum())}")
    patterns = Counter(tuple(sorted(s)) for s in df["scores"])
    print(f"top P_i = 0 patterns: {Counter(tuple(sorted(s)) for s in df.loc[zero, 'scores']).most_common(6)}")
    print("Worked-example pattern counts:")
    for pattern in [(2, 2, 2), (1, 1, 2), (1, 2, 3), (3, 3, 3), (-3, -2, -1)]:
        print(f"  {pattern}: {patterns.get(pattern, 0)}")

    print("\nReleases (kappa recomputed on the kept 3-rater rows)")
    print("| release | rule | rows | share | P_bar | P_e | kappa |")
    print("|---|---|---|---|---|---|---|")
    for name, rule, mask in [
        ("NVIDIA's training set", "side splits dropped", df["agreement"] >= 0),
        ("mild", "P_i >= 1/3", df["agreement"] >= 1 / 3),
        ("strict", "P_i = 1", df["agreement"] == 1),
    ]:
        kept = df[mask]
        kappa, p_bar, p_e, _ = label_kappa(kept["scores"].tolist())
        print(f"| {name} | {rule} | {len(kept)} | {100 * len(kept) / n:.1f}% | {p_bar:.3f} | {p_e:.3f} | {kappa:.3f} |")

    print("\nNVIDIA label (|overall_preference|) on the kept rows")
    label = df["overall_preference"].abs()
    for value in (1, 2, 3):
        print(f"| {value} | {pct(int((label == value).sum()))} |")

    print("\nNVIDIA label by P_i (all kept rows)")
    table = pd.crosstab(label, df["agreement"].round(2), margins=True)
    print(table.to_markdown())

    print("\nP_i by preference strength (3-rater rows)")
    three = df[df["n_raters"] == 3]
    strength = three["preference_mean"].abs().round(2)
    table = pd.crosstab(strength, three["agreement"].round(2))
    print(table.to_markdown())


def style_axes(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(axis="y", color="#e4e4e0", linewidth=0.8)
    ax.grid(axis="x", visible=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper right", frameon=False)


def plot_preference_comparison(df, plot_type, out_dir):
    """Baseline mean vs the agreement-weighted version."""
    sns.set_theme(style="white")
    series = [
        ("preference_mean", "Mean preference (NVIDIA baseline)", COLORS["baseline"]),
        ("pref_k", "Mean × P_i (7 labels)", COLORS["weighted"]),
    ]
    xlabel = "Preference score (negative favours response 1, positive favours response 2)"
    if plot_type == "kde":
        fig, ax = plt.subplots(figsize=(11, 5.5), dpi=150)
        # The KDE needs spread; rows that collapse to exactly 0 would spike it.
        for column, label, color in series:
            data = df[column] if column == "preference_mean" else df.loc[df["agreement"] > 0, column]
            sns.kdeplot(x=data, label=label, fill=True, alpha=0.25, color=color,
                        linewidth=2, ax=ax)
        style_axes(ax, "HelpSteer3: preference score density", xlabel, "Density")
        ax.set_xlim(-3.5, 3.5)
    else:
        fig, axes = plt.subplots(2, 1, figsize=(11, 6), dpi=150, sharex=True, sharey=True)
        bins = np.linspace(-3.25, 3.25, 66)
        for ax, (column, label, color) in zip(axes, series):
            ax.hist(df[column], bins=bins, color=color, label=label,
                    edgecolor="white", linewidth=0.5)
            style_axes(ax, "", "", "Rows")
        axes[0].set_title("HelpSteer3: preference score counts",
                          fontsize=13, fontweight="bold", pad=12)
        axes[-1].set_xlabel(xlabel, fontsize=11)
        axes[-1].set_xlim(-3.5, 3.5)
    fig.tight_layout()
    path = Path(out_dir) / f"preference_{plot_type}.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")
    return path


def plot_agreement_counts(df, out_dir):
    """How many rows land on each P_i value."""
    sns.set_theme(style="white")
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    values = [0.0, 1 / 3, 1.0]
    labels = ["0\n(all different, or 1 rater)", "1/3\n(two agree)", "1\n(all agree)"]
    counts = [int(np.isclose(df["agreement"], v).sum()) for v in values]
    bars = ax.bar(range(3), counts, width=0.55, color=COLORS["weighted"])
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
                f"{count:,}\n{100 * count / len(df):.0f}%", ha="center",
                va="bottom", fontsize=9, color="#444")
    ax.set_xticks(range(3), labels)
    ax.set_title("Row agreement P_i on the 7 labels", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("P_i", fontsize=11)
    ax.set_ylabel("Rows", fontsize=11)
    ax.grid(axis="y", color="#e4e4e0", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_ylim(0, max(counts) * 1.18)
    fig.tight_layout()
    path = Path(out_dir) / "agreement_counts.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")
    return path


def main(split, plot_type, out_dir, stats, data_dir=DATA_DIR):
    raw = build_frame(load_split(split, data_dir))
    df = drop_side_splits(raw)
    print(f"Split: {split}   rows: {len(raw)} raw, {len(df)} after dropping side splits")
    if stats:
        print_stats(raw, df)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_types = ("histogram", "kde") if plot_type == "both" else (plot_type,)
    for kind in plot_types:
        plot_preference_comparison(df, kind, out_dir)
    plot_agreement_counts(df, out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HelpSteer3 annotator agreement on the 7-point scale.")
    parser.add_argument("--split", choices=("train", "validation"), default="train",
                        help="Which HelpSteer3 split to analyse (default: train).")
    parser.add_argument("--plot-type", choices=("kde", "histogram", "both"), default="histogram")
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "figures"),
                        help="Where to save the figures (default: figures/ beside this file).")
    parser.add_argument("--data-dir", default=str(DATA_DIR),
                        help="Where the downloaded split is kept (default: data/ beside this file).")
    parser.add_argument("--stats", action="store_true", help="Print the kappa, P_i and release tables.")
    args = parser.parse_args()
    main(args.split, args.plot_type, args.out_dir, args.stats, args.data_dir)
