#!/usr/bin/env python3
"""
Run full t-SNE pipeline: visualization + quantitative metrics.
Supports any DataFrame schema via configurable columns.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.colors as pcolors
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import pairwise_distances
from sklearn.metrics import silhouette_score

from embedding_viz.tsne import (
    _EXTENDED_PALETTE,
    _resolve_metadata_cols,
    _make_post_script,
    load_and_parse_csv,
    load_and_parse_dataframe,
)

def _ensure_output_dir(stem: str, base_dir: Path) -> Path:
    folder = base_dir / f"{stem}__tsne_run"
    if not folder.exists():
        folder.mkdir(parents=True, exist_ok=True)
        return folder
    for suffix in range(1, 1000):
        candidate = base_dir / f"{stem}__tsne_run__{suffix:03d}"
        if not candidate.exists():
            candidate.mkdir(parents=True, exist_ok=True)
            return candidate
    raise RuntimeError("Could not create unique output folder")


def _round6(val: Any) -> Any:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        return round(float(val), 6)
    return val


def _compute_metrics(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    label_col: str = "label",
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict], dict]:
    n = len(df)
    labels = df[label_col].values
    label_set = set(labels)

    print("Computing pairwise distances...")
    D = pairwise_distances(embeddings, metric="euclidean")
    np.fill_diagonal(D, np.inf)

    dists_flat = D[np.triu_indices(n, k=1)]
    dists_nz = dists_flat[dists_flat > 0]

    intra_dists: list[float] = []
    inter_dists: list[float] = []
    per_sample_rows: list[dict] = []
    confusion_raw: list[tuple[str, str, float, float]] = []

    for i in range(n):
        lab_i = labels[i]
        d_row = D[i].copy()
        d_row[i] = np.inf

        # Nearest same / other
        same_mask = labels == lab_i
        same_mask[i] = False
        other_mask = ~same_mask
        other_mask[i] = False

        nearest_same = np.min(d_row[same_mask]) if np.any(same_mask) else np.nan
        nearest_other = np.min(d_row[other_mask]) if np.any(other_mask) else np.nan
        intra_dists.extend(d_row[same_mask])
        inter_dists.extend(d_row[other_mask])

        # Top-1 and top-2 NN (excluding self)
        order = np.argsort(d_row)
        top1_idx = order[0]
        top2_idx = order[1]
        top1_dist = float(d_row[top1_idx])
        top2_dist = float(d_row[top2_idx])
        top1_label = str(labels[top1_idx])
        margin = top2_dist - top1_dist
        is_correct = top1_label == str(lab_i)

        per_sample_rows.append({
            "index": i,
            "label": lab_i,
            "nearest_same_label_dist": _round6(nearest_same),
            "nearest_other_label_dist": _round6(nearest_other),
            "top1_label": top1_label,
            "top1_dist": _round6(top1_dist),
            "top2_dist": _round6(top2_dist),
            "margin": _round6(margin),
            "is_top1_correct": is_correct,
        })

        if not is_correct:
            confusion_raw.append((str(lab_i), top1_label, top1_dist, margin))

    # Global metrics
    mean_intra = float(np.mean(intra_dists)) if intra_dists else np.nan
    mean_inter = float(np.mean(inter_dists)) if inter_dists else np.nan
    nn_correct = sum(1 for r in per_sample_rows if r["is_top1_correct"])
    nn_accuracy = nn_correct / n if n > 0 else 0.0

    items_per_label = df.groupby(label_col).size()

    global_metrics: dict[str, Any] = {
        "n_samples": n,
        "n_labels": len(label_set),
        "items_per_label": {
            "mean": _round6(float(items_per_label.mean())),
            "median": _round6(float(items_per_label.median())),
            "min": int(items_per_label.min()),
            "max": int(items_per_label.max()),
        },
        "1nn_leave_one_out_accuracy": _round6(nn_accuracy),
        "mean_intra_class_distance": _round6(mean_intra),
        "mean_inter_class_distance": _round6(mean_inter),
        "ratio_inter_intra": _round6(mean_inter / mean_intra) if mean_intra and mean_intra > 0 else np.nan,
        "min_nonzero_distance": _round6(float(np.min(dists_nz))) if len(dists_nz) > 0 else np.nan,
        "max_distance": _round6(float(np.max(dists_flat))),
        "mean_distance": _round6(float(np.mean(dists_flat))),
    }

    try:
        sil = silhouette_score(embeddings, labels, sample_size=min(500, n))
        global_metrics["silhouette_score"] = _round6(sil)
    except Exception as e:
        global_metrics["silhouette_score"] = None
        global_metrics["silhouette_note"] = str(e)

    # Per-label metrics
    per_sku_rows: list[dict] = []
    for lab, grp in df.groupby(label_col):
        idx = grp.index.tolist()
        mask = np.isin(np.arange(n), idx)
        # Intra distances within this label
        intra_list: list[float] = []
        margins_list: list[float] = []
        correct_count = 0
        for i in idx:
            r = per_sample_rows[i]
            ns = r["nearest_same_label_dist"]
            if ns is not None and ns == ns:  # exclude None and nan
                intra_list.append(float(ns))
            margins_list.append(r["margin"])
            if r["is_top1_correct"]:
                correct_count += 1
        n_grp = len(idx)
        per_sku_rows.append({
            label_col: lab,
            "n_items": n_grp,
            "mean_intra_distance": _round6(np.mean(intra_list)) if intra_list else np.nan,
            "median_intra_distance": _round6(np.median(intra_list)) if intra_list else np.nan,
            "1nn_same_label_accuracy": _round6(correct_count / n_grp) if n_grp > 0 else np.nan,
            "mean_margin": _round6(np.mean(margins_list)) if margins_list else np.nan,
            "pct_low_margin": _round6(100 * sum(1 for m in margins_list if m < 0.05) / len(margins_list)) if margins_list else np.nan,
        })
    per_sku_df = pd.DataFrame(per_sku_rows)

    # Confusion pairs (top 50)
    agg: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for true_bc, pred_bc, top1_d, marg in confusion_raw:
        agg[(true_bc, pred_bc)].append((top1_d, marg))
    rows = []
    for (true_bc, pred_bc), pairs in sorted(agg.items(), key=lambda x: -len(x[1]))[:50]:
        top1_dists = [p[0] for p in pairs]
        margs = [p[1] for p in pairs]
        rows.append({
            "true_label": true_bc,
            "predicted_label": pred_bc,
            "count": len(pairs),
            "avg_top1_dist": _round6(np.mean(top1_dists)),
            "avg_margin": _round6(np.mean(margs)),
        })
    confusion_df = pd.DataFrame(rows)

    # margins.csv: per-sample margins
    margins_df = pd.DataFrame([
        {"index": r["index"], "label": r["label"], "margin": r["margin"], "is_top1_correct": r["is_top1_correct"]}
        for r in per_sample_rows
    ])

    distance_summary = {
        "min_nonzero": global_metrics["min_nonzero_distance"],
        "max": global_metrics["max_distance"],
        "mean": global_metrics["mean_distance"],
        "mean_intra": global_metrics["mean_intra_class_distance"],
        "mean_inter": global_metrics["mean_inter_class_distance"],
        "ratio_inter_intra": global_metrics["ratio_inter_intra"],
    }

    return global_metrics, per_sku_df, margins_df, confusion_df, per_sample_rows, distance_summary


def _build_tsne_html(
    plot_df: pd.DataFrame,
    dataset_name: str,
    n_samples: int,
    out_path: Path,
    label_col: str = "label",
    hover_cols: Optional[str] = None,
    metadata_cols: Optional[str] = None,
    color_by: Optional[str] = None,
) -> None:
    plot_df = plot_df.copy()
    _, metadata_list = _resolve_metadata_cols(plot_df, label_col, hover_cols, metadata_cols)

    # Legend label: {label_col}: {hover_cols[0] or label_col} — truncate 40 chars
    main_label = metadata_list[0] if metadata_list else label_col
    if main_label in plot_df.columns:
        trunc = plot_df[main_label].fillna("").astype(str).str[:40]
    elif label_col in plot_df.columns:
        trunc = plot_df[label_col].astype(str)
    else:
        trunc = plot_df.index.astype(str)
    if label_col in plot_df.columns:
        plot_df["legend_label"] = plot_df[label_col].astype(str) + ": " + trunc
    else:
        plot_df["legend_label"] = trunc.astype(str)

    title = f"t-SNE: {dataset_name} (N={n_samples})"
    custom_cols = [c for c in metadata_list if c in plot_df.columns]
    color_col = "legend_label"
    if color_by and color_by in plot_df.columns:
        color_col = color_by
    elif color_by and color_by not in plot_df.columns:
        color_col = label_col if label_col in plot_df.columns else "legend_label"

    fig = px.scatter(
        plot_df,
        x="tsne_x",
        y="tsne_y",
        color=color_col,
        symbol=color_col,
        title=title,
        color_discrete_sequence=_EXTENDED_PALETTE,
        custom_data=custom_cols if custom_cols else None,
    )
    hovertemplate = "<b>%{customdata[0]}</b><extra></extra>" if custom_cols else "<extra></extra>"
    fig.update_traces(marker=dict(size=12, opacity=0.8), hovertemplate=hovertemplate)
    fig.update_layout(legend=dict(yanchor="top", y=1, xanchor="left", x=1.02, font=dict(size=10), itemclick="toggle"))

    post_script = _make_post_script(metadata_list) if metadata_list else ""
    fig.write_html(str(out_path), post_script=post_script)


def _save_intra_inter_hist(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    out_path: Path,
    label_col: str = "label",
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    n = len(df)
    labels = df[label_col].values
    D = pairwise_distances(embeddings, metric="euclidean")
    np.fill_diagonal(D, np.inf)

    intra_list: list[float] = []
    inter_list: list[float] = []
    for i in range(n):
        lab_i = labels[i]
        same = (labels == lab_i) & (np.arange(n) != i)
        other = labels != lab_i
        if np.any(same):
            intra_list.extend(D[i][same])
        if np.any(other):
            inter_list.extend(D[i][other])

    fig, ax = plt.subplots(figsize=(8, 5))
    if intra_list:
        ax.hist(intra_list, bins=50, alpha=0.6, label="Intra-class", density=True)
    if inter_list:
        ax.hist(inter_list, bins=50, alpha=0.6, label="Inter-class", density=True)
    ax.set_xlabel("Distance")
    ax.set_ylabel("Density")
    ax.set_title("Intra vs Inter-class distance distribution")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=100)
    plt.close()


def run_from_dataframe(
    df: pd.DataFrame,
    embedding_col: Optional[str] = None,
    label_col: str = "label",
    out_dir: Path = Path("output"),
    dataset_name: Optional[str] = None,
    perplexity: int = 30,
    pca_components: int = 50,
    random_state: int = 42,
    max_points: Optional[int] = None,
    topk_labels: Optional[int] = None,
    embedding_dim: Optional[int] = None,
    hover_cols: Optional[str] = None,
    metadata_cols: Optional[str] = None,
    color_by: Optional[str] = None,
    save_hist: bool = False,
    **kwargs: Any,
) -> Path:
    """Run t-SNE pipeline from a pandas DataFrame. Returns output directory path."""
    base = Path(out_dir)
    base.mkdir(parents=True, exist_ok=True)
    stem = dataset_name if dataset_name else "dataframe"
    run_dir = _ensure_output_dir(stem, base)
    print(f"Output folder: {run_dir}")

    try:
        df, embeddings = load_and_parse_dataframe(
            df,
            embedding_col=embedding_col,
            label_col=label_col,
            max_points=max_points,
            topk_labels=topk_labels,
            random_state=random_state,
            embedding_dim=embedding_dim,
        )
    except (ValueError, Exception) as e:
        raise ValueError(f"Error parsing DataFrame: {e}") from e

    n_comp = min(pca_components, embeddings.shape[1])
    print(f"Running PCA (n_components={n_comp})...")
    pca = PCA(n_components=n_comp, random_state=random_state)
    pca_emb = pca.fit_transform(embeddings)

    print("Running t-SNE...")
    tsne_model = TSNE(
        n_components=2,
        perplexity=min(perplexity, len(df) - 1),
        random_state=random_state,
    )
    tsne_2d = tsne_model.fit_transform(pca_emb)

    plot_df = df.copy()
    plot_df["tsne_x"] = tsne_2d[:, 0]
    plot_df["tsne_y"] = tsne_2d[:, 1]

    n_samples = len(df)

    print("Saving tsne.html...")
    _build_tsne_html(
        plot_df,
        stem,
        n_samples,
        run_dir / "tsne.html",
        label_col=label_col,
        hover_cols=hover_cols,
        metadata_cols=metadata_cols,
        color_by=color_by,
    )

    print("Saving tsne_points.csv...")
    plot_df.round(6).to_csv(run_dir / "tsne_points.csv", index=False)

    global_metrics, per_sku_df, margins_df, confusion_df, per_sample_rows, distance_summary = _compute_metrics(
        df, embeddings, label_col=label_col
    )

    print("Saving global_metrics.json...")
    with open(run_dir / "global_metrics.json", "w") as f:
        json.dump(global_metrics, f, indent=2)

    print("Saving per_sku_metrics.csv...")
    per_sku_df.to_csv(run_dir / "per_sku_metrics.csv", index=False)

    print("Saving margins.csv...")
    margins_df.to_csv(run_dir / "margins.csv", index=False)

    print("Saving per_sample_metrics.csv...")
    pd.DataFrame(per_sample_rows).to_csv(run_dir / "per_sample_metrics.csv", index=False)

    print("Saving confusion_pairs.csv...")
    confusion_df.to_csv(run_dir / "confusion_pairs.csv", index=False)

    print("Saving distance_summary.json...")
    with open(run_dir / "distance_summary.json", "w") as f:
        json.dump(distance_summary, f, indent=2)

    if save_hist:
        print("Saving intra_inter_hist.png...")
        _save_intra_inter_hist(df, embeddings, run_dir / "intra_inter_hist.png", label_col=label_col)

    print()
    print(f"Output folder: {run_dir.absolute()}")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run t-SNE pipeline with metrics"
    )
    parser.add_argument("--csv", type=Path, required=True, help="Input CSV path")
    parser.add_argument(
        "--label_col",
        type=str,
        default="label",
        help="Column for grouping (default: label)",
    )
    parser.add_argument(
        "--embedding_col",
        type=str,
        default=None,
        help="Embedding column. Auto: first features__* or first parseable list column",
    )
    parser.add_argument(
        "--hover_cols",
        type=str,
        default=None,
        help="Comma-separated columns for tooltip",
    )
    parser.add_argument(
        "--metadata_cols",
        type=str,
        default=None,
        help="Columns for click modal. Default: same as hover_cols",
    )
    parser.add_argument(
        "--embedding_dim",
        type=int,
        default=None,
        help="If set, validate embedding dimension",
    )
    parser.add_argument("--perplexity", type=int, default=30, help="t-SNE perplexity")
    parser.add_argument("--pca_components", type=int, default=50, help="PCA components before t-SNE")
    parser.add_argument("--random_state", type=int, default=42, help="Random seed")
    parser.add_argument("--color_by", type=str, default=None, help="Color points by column")
    parser.add_argument("--max_points", type=int, default=None, help="Sample at most N points")
    parser.add_argument("--topk_labels", type=int, default=None, help="Keep only top K labels (by label_col frequency)")
    parser.add_argument("--out_dir", type=Path, default=None, help="Parent dir for run folder (default: next to CSV)")
    parser.add_argument("--hist", action="store_true", help="Save intra_inter_hist.png")
    args = parser.parse_args()

    if not args.csv.exists():
        print(f"Error: CSV not found: {args.csv}", file=sys.stderr)
        sys.exit(1)

    base_dir = args.out_dir if args.out_dir is not None else args.csv.parent
    run_dir = _ensure_output_dir(args.csv.stem, base_dir)
    print(f"Output folder: {run_dir}")

    try:
        df, embeddings = load_and_parse_csv(
            args.csv,
            embedding_col=args.embedding_col,
            label_col=args.label_col,
            max_points=args.max_points,
            topk_labels=args.topk_labels,
            random_state=args.random_state,
            embedding_dim=args.embedding_dim,
        )
    except (ValueError, Exception) as e:
        print(f"Error parsing CSV: {e}", file=sys.stderr)
        sys.exit(1)

    n_comp = min(args.pca_components, embeddings.shape[1])
    print(f"Running PCA (n_components={n_comp})...")
    pca = PCA(n_components=n_comp, random_state=args.random_state)
    pca_emb = pca.fit_transform(embeddings)

    print("Running t-SNE...")
    tsne = TSNE(
        n_components=2,
        perplexity=min(args.perplexity, len(df) - 1),
        random_state=args.random_state,
    )
    tsne_2d = tsne.fit_transform(pca_emb)

    plot_df = df.copy()
    plot_df["tsne_x"] = tsne_2d[:, 0]
    plot_df["tsne_y"] = tsne_2d[:, 1]

    dataset_name = args.csv.stem
    n_samples = len(df)

    print("Saving tsne.html...")
    _build_tsne_html(
        plot_df,
        dataset_name,
        n_samples,
        run_dir / "tsne.html",
        label_col=args.label_col,
        hover_cols=args.hover_cols,
        metadata_cols=args.metadata_cols,
        color_by=args.color_by,
    )

    print("Saving tsne_points.csv...")
    plot_df.round(6).to_csv(run_dir / "tsne_points.csv", index=False)

    global_metrics, per_sku_df, margins_df, confusion_df, per_sample_rows, distance_summary = _compute_metrics(
        df, embeddings, label_col=args.label_col
    )

    print("Saving global_metrics.json...")
    with open(run_dir / "global_metrics.json", "w") as f:
        json.dump(global_metrics, f, indent=2)

    print("Saving per_sku_metrics.csv...")
    per_sku_df.to_csv(run_dir / "per_sku_metrics.csv", index=False)

    print("Saving margins.csv...")
    margins_df.to_csv(run_dir / "margins.csv", index=False)

    print("Saving per_sample_metrics.csv...")
    pd.DataFrame(per_sample_rows).to_csv(run_dir / "per_sample_metrics.csv", index=False)

    print("Saving confusion_pairs.csv...")
    confusion_df.to_csv(run_dir / "confusion_pairs.csv", index=False)

    print("Saving distance_summary.json...")
    with open(run_dir / "distance_summary.json", "w") as f:
        json.dump(distance_summary, f, indent=2)

    if args.hist:
        print("Saving intra_inter_hist.png...")
        _save_intra_inter_hist(df, embeddings, run_dir / "intra_inter_hist.png", label_col=args.label_col)

    print()
    print(f"Output folder: {run_dir.absolute()}")
    print("--- Key metrics ---")
    print(f"  N samples: {global_metrics['n_samples']}, N labels: {global_metrics['n_labels']}")
    print(f"  1-NN accuracy: {global_metrics['1nn_leave_one_out_accuracy']:.2%}")
    print(f"  Ratio inter/intra: {global_metrics['ratio_inter_intra']:.4f}")
    print(f"  Mean intra: {global_metrics['mean_intra_class_distance']:.4f}, mean inter: {global_metrics['mean_inter_class_distance']:.4f}")


if __name__ == "__main__":
    main()
