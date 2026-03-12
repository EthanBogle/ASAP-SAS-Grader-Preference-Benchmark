"""
Grading Analysis: QWK, Accuracy, and Score Distribution Visualizations

Expected project layout (script lives at <root>/analyze_grades/):
  <root>/data/merged_dataset/grading_scale_human_scores.csv
  <root>/data/merged_dataset/merged_dataset_human_scores.csv
  <root>/data/merged_dataset/model_scores.tsv
  <root>/analyze_grades/output/   ← figures written here
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from sklearn.metrics import cohen_kappa_score

# ── Configuration ─────────────────────────────────────────────────────────────

# Paths are resolved relative to this script's location
_HERE    = os.path.dirname(os.path.abspath(__file__))
_ROOT    = os.path.dirname(_HERE)
DATA_DIR = os.path.join(_ROOT, "data", "merged_dataset")
OUT_DIR  = os.path.join(_HERE, "output")

EXPECTED_PERSONA_COUNTS = {
    1: 7, 2: 7, 3: 7, 4: 5, 5: 6,
    6: 7, 7: 10, 8: 5, 9: 7, 10: 8,
}

# Accuracy colormap lower bound: chance level for the hardest task (4 classes → 0.25).
# This aligns the red end of the accuracy scale with QWK's red end (QWK=0 = chance),
# so both matrices share the same semantic anchoring: red=chance, green=perfect.
ACC_VMIN = 0.25

# ── Data Loading ──────────────────────────────────────────────────────────────

def load_data():
    scale_df  = pd.read_csv(os.path.join(DATA_DIR, "grading_scale_human_scores.csv"))
    human_df  = pd.read_csv(os.path.join(DATA_DIR, "merged_dataset_human_scores.csv"))
    model_df  = pd.read_csv(os.path.join(DATA_DIR, "model_scores.tsv"), sep="\t")

    # Drop rows where score is null (explanation may also be null in these rows)
    n_before = len(model_df)
    model_df = model_df.dropna(subset=["score"])
    n_dropped = n_before - len(model_df)
    if n_dropped:
        print(f"  [load] Dropped {n_dropped} model_scores rows with null score")

    # Grading scale: {task_id -> (min_score, max_score)}
    scale = {
        int(row.EssaySet): (int(row.MinScore), int(row.MaxScore))
        for _, row in scale_df.iterrows()
    }

    # Human scores: {task_id -> pd.Series indexed by response_id}
    human_by_task = {
        task_id: group.set_index("Id")["Score"]
        for task_id, group in human_df.groupby("EssaySet")
    }

    # Model scores: {task_id -> DataFrame columns=[persona_id, ...], index=response_id}
    model_pivot_by_task = {}
    for task_id, group in model_df.groupby("task_id"):
        pivot = group.pivot_table(
            index="response_id", columns="persona_id", values="score", aggfunc="first"
        )
        pivot.columns = [int(c) for c in pivot.columns]
        pivot = pivot[sorted(pivot.columns)]      # ensure numeric order
        task_id_int = int(task_id)
        model_pivot_by_task[task_id_int] = pivot

        # Validate persona count against expectation
        expected = EXPECTED_PERSONA_COUNTS.get(task_id_int)
        actual   = len(pivot.columns)
        if expected is not None and actual != expected:
            print(f"  [warn] Task {task_id_int}: expected {expected} personas, "
                  f"found {actual}")

    return scale, human_by_task, model_pivot_by_task


def build_aligned_matrix(task_id, human_by_task, model_pivot_by_task):
    """
    Returns a DataFrame where each column is a rater (human first, then
    personas in ascending numeric order) and each row is a response.
    Only rows present in ALL raters are kept.
    """
    human_scores  = human_by_task[task_id].rename("human")
    model_scores  = model_pivot_by_task[task_id]

    combined = human_scores.to_frame().join(model_scores, how="inner")
    combined = combined.dropna()

    # Cast to int
    for col in combined.columns:
        combined[col] = combined[col].astype(int)

    return combined


# ── Statistics ────────────────────────────────────────────────────────────────

def compute_qwk(a, b, min_score, max_score):
    labels = list(range(min_score, max_score + 1))
    try:
        return cohen_kappa_score(a, b, labels=labels, weights="quadratic")
    except Exception:
        return np.nan


def compute_accuracy(a, b):
    return np.mean(np.array(a) == np.array(b))


def build_pairwise_matrix(aligned_df, metric_fn):
    raters = aligned_df.columns.tolist()
    n = len(raters)
    mat = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            if i == j:
                mat[i, j] = 1.0
            else:
                mat[i, j] = metric_fn(
                    aligned_df.iloc[:, i].values,
                    aligned_df.iloc[:, j].values,
                )
    return pd.DataFrame(mat, index=raters, columns=raters)


# ── Color Palette ─────────────────────────────────────────────────────────────

def make_rater_colors(rater_names):
    """
    Assigns a distinct color to each rater. Human gets a fixed neutral color;
    personas get colors from a qualitative colormap.
    """
    n_personas = len(rater_names) - 1   # excluding human
    cmap = plt.colormaps["tab10"]
    colors = {"human": "#444444"}
    for i, name in enumerate(r for r in rater_names if r != "human"):
        colors[name] = mcolors.to_hex(cmap(i))
    return colors


# ── Plot: Score Distribution (grouped bar) ────────────────────────────────────

def plot_score_distribution_task(task_id, aligned_df, scale, ax=None):
    """Plot grouped bar chart of score distributions for one task."""
    min_s, max_s = scale[task_id]
    score_values = list(range(min_s, max_s + 1))
    raters = aligned_df.columns.tolist()
    colors = make_rater_colors(raters)

    n_raters = len(raters)
    n_scores = len(score_values)
    bar_width = 0.8 / n_raters
    x = np.arange(n_scores)

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(max(6, n_scores * n_raters * 0.4 + 2), 4.5))

    total = len(aligned_df)
    for i, rater in enumerate(raters):
        counts = aligned_df[rater].value_counts()
        proportions = [counts.get(sv, 0) / total for sv in score_values]
        label = "Human" if rater == "human" else f"Persona {rater}"
        offset = (i - (n_raters - 1) / 2) * bar_width
        ax.bar(x + offset, proportions, width=bar_width,
               label=label, color=colors[rater], edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels([str(sv) for sv in score_values])
    ax.set_xlabel("Score")
    ax.set_ylabel("Proportion")
    ax.set_title(f"Task {task_id} — Score Distributions")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)

    if standalone:
        plt.tight_layout()
        return fig


def plot_score_distributions_all(tasks, aligned_by_task, scale, out_dir):
    """One figure per task."""
    os.makedirs(out_dir, exist_ok=True)
    for task_id in tasks:
        fig = plot_score_distribution_task(task_id, aligned_by_task[task_id], scale)
        path = os.path.join(out_dir, f"score_dist_task{task_id:02d}.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {path}")


def plot_score_distributions_single(tasks, aligned_by_task, scale, out_dir):
    """All tasks in one figure (2-column grid of subplots)."""
    os.makedirs(out_dir, exist_ok=True)
    n_tasks = len(tasks)
    n_cols = 2
    n_rows = (n_tasks + 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, n_rows * 4),
                             constrained_layout=True)
    axes = axes.flatten()

    for idx, task_id in enumerate(tasks):
        plot_score_distribution_task(task_id, aligned_by_task[task_id], scale, ax=axes[idx])

    # Collect a shared legend and move it outside the subplots
    handles, labels = axes[0].get_legend_handles_labels()
    for ax in axes:
        ax.get_legend().remove()
    fig.legend(handles, labels, loc="outside lower center", ncol=6, fontsize=9)

    # Hide unused subplots
    for idx in range(n_tasks, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("Score Distributions by Task and Rater", fontsize=14)
    path = os.path.join(out_dir, "score_distributions_all.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ── Plot: QWK / Accuracy Matrix ───────────────────────────────────────────────

def plot_matrix(mat_df, title, ax=None, cmap="RdYlGn", vmin=0, vmax=1):
    """Heatmap for one pairwise matrix."""
    standalone = ax is None
    if standalone:
        n = len(mat_df)
        fig, ax = plt.subplots(figsize=(max(4, n * 0.7), max(3.5, n * 0.65)))

    labels = [
        "Human" if r == "human" else f"P{r}"
        for r in mat_df.index
    ]

    im = ax.imshow(mat_df.values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_title(title, fontsize=10)

    # Annotate cells — contrast threshold is relative to the colour scale in use
    norm_range = vmax - vmin
    for i in range(len(mat_df)):
        for j in range(len(mat_df.columns)):
            val = mat_df.iloc[i, j]
            norm_val = (val - vmin) / norm_range if norm_range else 0.5
            text_color = "black" if 0.25 < norm_val < 0.8 else "white"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=7, color=text_color)

    if standalone:
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        return fig, im

    return im


def plot_matrices_task(task_id, qwk_df, acc_df, out_dir):
    """Side-by-side QWK + Accuracy for one task, saved as separate file."""
    os.makedirs(out_dir, exist_ok=True)
    n = len(qwk_df)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(max(8, n * 1.4), max(4, n * 0.75)))

    im1 = plot_matrix(qwk_df, f"Task {task_id} — QWK",      ax=ax1, cmap="RdYlGn", vmin=0,        vmax=1)
    im2 = plot_matrix(acc_df, f"Task {task_id} — Accuracy",  ax=ax2, cmap="RdYlGn", vmin=ACC_VMIN, vmax=1)

    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    fig.suptitle(f"Task {task_id} — Pairwise Agreement", fontsize=12)
    plt.tight_layout()

    path = os.path.join(out_dir, f"agreement_task{task_id:02d}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_matrices_single_figure(tasks, qwk_by_task, acc_by_task, out_dir, metric):
    """
    All tasks in one figure for a single metric ('qwk' or 'accuracy').
    Layout: one task per row, each cell is a heatmap.
    """
    os.makedirs(out_dir, exist_ok=True)
    data_by_task = qwk_by_task if metric == "qwk" else acc_by_task
    label = "QWK" if metric == "qwk" else "Accuracy"

    n_tasks = len(tasks)
    # Determine a consistent cell size
    max_raters = max(len(data_by_task[t]) for t in tasks)
    cell_size = max(0.7, max_raters * 0.55)
    vmin = ACC_VMIN if metric == "accuracy" else 0
    fig, axes = plt.subplots(2, 5, figsize=(5 * cell_size * 2.2, 2 * cell_size * 2),
                             constrained_layout=True)
    axes = axes.flatten()

    ims = []
    for idx, task_id in enumerate(tasks):
        im = plot_matrix(data_by_task[task_id],
                         f"Task {task_id}",
                         ax=axes[idx],
                         cmap="RdYlGn",
                         vmin=vmin,
                         vmax=1)
        ims.append(im)

    # Shared colorbar
    fig.colorbar(ims[0], ax=axes.tolist(), fraction=0.02, pad=0.04, label=label)
    fig.suptitle(f"Pairwise {label} — All Tasks", fontsize=14)

    path = os.path.join(out_dir, f"{metric}_all_tasks.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Loading data...")
    scale, human_by_task, model_pivot_by_task = load_data()
    tasks = sorted(scale.keys())

    print("Aligning scores and computing statistics...")
    aligned_by_task = {}
    qwk_by_task     = {}
    acc_by_task     = {}

    for task_id in tasks:
        aligned = build_aligned_matrix(task_id, human_by_task, model_pivot_by_task)
        aligned_by_task[task_id] = aligned

        min_s, max_s = scale[task_id]
        qwk_by_task[task_id] = build_pairwise_matrix(
            aligned,
            lambda a, b, mn=min_s, mx=max_s: compute_qwk(a, b, mn, mx)
        )
        acc_by_task[task_id] = build_pairwise_matrix(
            aligned,
            compute_accuracy
        )
        n = len(aligned)
        print(f"  Task {task_id:2d}: {n} aligned responses, "
              f"{len(aligned.columns)-1} personas, "
              f"scale {min_s}–{max_s}")

    # ── Score Distribution figures ─────────────────────────────────────────
    print("\nGenerating score distribution figures (per-task)...")
    plot_score_distributions_all(tasks, aligned_by_task, scale, OUT_DIR)

    print("\nGenerating score distribution figure (combined)...")
    plot_score_distributions_single(tasks, aligned_by_task, scale, OUT_DIR)

    # ── Agreement matrix figures ───────────────────────────────────────────
    print("\nGenerating agreement matrix figures (per-task)...")
    for task_id in tasks:
        plot_matrices_task(task_id, qwk_by_task[task_id], acc_by_task[task_id], OUT_DIR)

    print("\nGenerating agreement matrix figures (combined)...")
    plot_matrices_single_figure(tasks, qwk_by_task, acc_by_task, OUT_DIR, "qwk")
    plot_matrices_single_figure(tasks, qwk_by_task, acc_by_task, OUT_DIR, "accuracy")

    print(f"\nAll figures saved to: {os.path.abspath(OUT_DIR)}")


if __name__ == "__main__":
    main()