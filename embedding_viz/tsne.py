#!/usr/bin/env python3
"""
Generate interactive t-SNE HTML visualization from embedding DataFrames or CSVs.
Works with any DataFrame schema via configurable column names.
"""
import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.colors as pcolors
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Extended qualitative palette
_EXTENDED_PALETTE = (
    pcolors.qualitative.Alphabet
    + pcolors.qualitative.Dark24
    + pcolors.qualitative.Light24
)

# Default metadata columns for hover/modal
_DEFAULT_HOVER_CANDIDATES = ["name", "title", "id"]


def resolve_embedding_column(df: pd.DataFrame, col: Optional[str] = None) -> str:
    """Resolve embedding column: explicit, or first features__*, or first parseable column."""
    if col is not None:
        if col in df.columns:
            return col
        if "," in col:
            cols = [c.strip() for c in col.split(",") if c.strip()]
            if all(c in df.columns for c in cols):
                return col
    features_cols = [c for c in df.columns if c.startswith("features__")]
    if features_cols:
        return features_cols[0]
    for c in df.columns:
        if c in ("tsne_x", "tsne_y", "legend_label"):
            continue
        sample = df[c].iloc[0]
        if isinstance(sample, str) and sample.strip().startswith("["):
            return c
        if isinstance(sample, (list, np.ndarray)):
            return c
    raise ValueError(
        "No embedding column found. Specify --embedding_col or use a column "
        "starting with 'features__' or containing list/array values."
    )


def parse_embedding(x: object) -> Optional[np.ndarray]:
    """Parse embedding from string, list, or array."""
    try:
        if isinstance(x, str):
            arr = np.array(ast.literal_eval(x), dtype=np.float32)
        else:
            arr = np.array(x, dtype=np.float32)
        return arr if arr.size > 0 else None
    except Exception:
        return None


def _resolve_metadata_cols(
    df: pd.DataFrame,
    label_col: str,
    hover_cols: Optional[str],
    metadata_cols: Optional[str],
) -> tuple[list[str], list[str]]:
    """Resolve hover and metadata columns. Returns (hover_list, metadata_list)."""
    if metadata_cols is not None:
        meta = [c.strip() for c in metadata_cols.split(",") if c.strip()]
        meta = [c for c in meta if c in df.columns]
    else:
        meta = []

    if hover_cols is not None:
        hover = [c.strip() for c in hover_cols.split(",") if c.strip()]
        hover = [c for c in hover if c in df.columns]
    else:
        hover = [label_col] if label_col in df.columns else []
        for cand in _DEFAULT_HOVER_CANDIDATES:
            if cand in df.columns and cand not in hover:
                hover.insert(0, cand)
                break

    if not meta:
        meta = list(hover) if hover else ([label_col] if label_col in df.columns else [])
    return hover, meta


def _load_embeddings_from_df(
    df: pd.DataFrame,
    embedding_col: str,
    label_col: str,
    max_points: Optional[int],
    topk_labels: Optional[int],
    random_state: int,
    embedding_dim: Optional[int],
) -> tuple[pd.DataFrame, np.ndarray]:
    """Parse embeddings from DataFrame, apply filters. Shared by CSV and DataFrame inputs."""
    print(f"Parsing embeddings from column: {embedding_col}")

    # Handle multiple columns (comma-separated)
    if "," in embedding_col:
        cols = [c.strip() for c in embedding_col.split(",") if c.strip()]
        cols = [c for c in cols if c in df.columns]
        if not cols:
            raise ValueError(f"None of embedding columns found: {embedding_col}")
        embeddings = df[cols].values.astype(np.float32)
    else:
        parsed = df[embedding_col].apply(parse_embedding)
        valid = parsed.notna()
        df = df[valid].reset_index(drop=True)
        embeddings = np.array(parsed[valid].tolist())

    if embeddings.ndim != 2 or embeddings.shape[1] < 2:
        raise ValueError(
            f"Expected 2D embeddings with at least 2 dimensions, got {embeddings.shape}"
        )
    if embedding_dim is not None and embeddings.shape[1] != embedding_dim:
        raise ValueError(
            f"Expected embedding dim {embedding_dim}, got {embeddings.shape[1]}"
        )
    if np.any(np.isnan(embeddings)) or np.any(np.isinf(embeddings)):
        raise ValueError("Embeddings contain NaN or Inf values.")

    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found. Specify --label_col.")

    if topk_labels is not None:
        top_labels = (
            df.groupby(label_col).size().nlargest(topk_labels).index.tolist()
        )
        keep = df[label_col].isin(top_labels)
        df = df[keep].reset_index(drop=True)
        embeddings = embeddings[keep]
        print(f"Filtered to top {topk_labels} labels: {len(df)} rows")

    if max_points is not None and len(df) > max_points:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(df), size=max_points, replace=False)
        df = df.iloc[idx].reset_index(drop=True)
        embeddings = embeddings[idx]
        print(f"Sampled {max_points} points for speed")

    return df, embeddings


def load_and_parse_csv(
    csv_path: Path,
    embedding_col: Optional[str],
    label_col: str,
    max_points: Optional[int],
    topk_labels: Optional[int],
    random_state: int,
    embedding_dim: Optional[int],
) -> tuple[pd.DataFrame, np.ndarray]:
    """Load CSV and parse embeddings."""
    print("Loading CSV...")
    df = pd.read_csv(csv_path)
    emb_col = resolve_embedding_column(df, embedding_col)
    return _load_embeddings_from_df(
        df, emb_col, label_col, max_points, topk_labels, random_state, embedding_dim
    )


def load_and_parse_dataframe(
    df: pd.DataFrame,
    embedding_col: Optional[str],
    label_col: str,
    max_points: Optional[int],
    topk_labels: Optional[int],
    random_state: int,
    embedding_dim: Optional[int],
) -> tuple[pd.DataFrame, np.ndarray]:
    """Parse embeddings from DataFrame (no CSV)."""
    emb_col = resolve_embedding_column(df, embedding_col)
    return _load_embeddings_from_df(
        df, emb_col, label_col, max_points, topk_labels, random_state, embedding_dim
    )


def _make_post_script(metadata_labels: list[str]) -> str:
    """Generate post_script with dynamic metadata labels for click modal."""
    labels_js = json.dumps(metadata_labels)
    return f"""
(function() {{
  var gd = document.querySelector('.plotly-graph-div');
  if (!gd) return;
  var size = 12;
  function updateSize(delta) {{
    size = Math.max(4, Math.min(24, size + delta));
    var n = gd.data.length;
    var sizes = [];
    for (var i = 0; i < n; i++) sizes.push(size);
    Plotly.restyle(gd, 'marker.size', sizes);
    var el = document.getElementById('viz-size-val');
    if (el) el.textContent = size;
  }}
  var ctrl = document.createElement('div');
  ctrl.style.cssText = 'padding:8px 12px;font-family:sans-serif;font-size:14px;';
  ctrl.innerHTML = '<button id="viz-sz-down">−</button> <span id="viz-size-val">12</span> <button id="viz-sz-up">+</button> Point size';
  gd.parentNode.insertBefore(ctrl, gd);
  document.getElementById('viz-sz-down').onclick = function() {{ updateSize(-2); }};
  document.getElementById('viz-sz-up').onclick = function() {{ updateSize(2); }};

  var modal = document.createElement('div');
  modal.id = 'viz-modal';
  modal.style.cssText = 'display:none;position:fixed;top:0;left:0;width:100%;height:100%;background:rgba(0,0,0,0.5);z-index:9999;justify-content:center;align-items:center;';
  modal.onclick = function(e) {{ if (e.target === modal) modal.style.display = 'none'; }};
  var panel = document.createElement('div');
  panel.style.cssText = 'background:white;padding:20px;max-width:500px;border-radius:8px;font-family:sans-serif;font-size:13px;box-shadow:0 4px 20px rgba(0,0,0,0.3);';
  panel.onclick = function(e) {{ e.stopPropagation(); }};
  modal.appendChild(panel);
  document.body.appendChild(modal);

  var labels = {labels_js};
  gd.on('plotly_click', function(data) {{
    if (!data.points || !data.points[0]) return;
    var cd = data.points[0].customdata || [];
    var html = '<div style="text-align:right;"><button id="viz-close" style="margin-bottom:10px;">Close</button></div>';
    for (var i = 0; i < labels.length; i++) {{
      var v = (cd[i] != null && cd[i] !== '') ? cd[i] : '—';
      html += '<p><b>' + labels[i] + ':</b> ' + v + '</p>';
    }}
    panel.innerHTML = html;
    modal.style.display = 'flex';
    document.getElementById('viz-close').onclick = function() {{ modal.style.display = 'none'; }};
  }});
}})();
"""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate interactive t-SNE HTML from embedding CSV or DataFrame"
    )
    parser.add_argument("--csv", type=Path, required=True, help="Input CSV path")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("tsne.html"),
        help="Output HTML path (default: tsne.html)",
    )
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
        help="Comma-separated columns for tooltip. Auto: label_col + first of name,title,id",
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
    parser.add_argument(
        "--perplexity",
        type=int,
        default=30,
        help="t-SNE perplexity (default: 30)",
    )
    parser.add_argument(
        "--pca_components",
        type=int,
        default=50,
        help="PCA components before t-SNE (default: 50)",
    )
    parser.add_argument(
        "--random_state",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--color_by",
        type=str,
        default=None,
        help="Color points by column (default: legend_label = label_col + hover)",
    )
    parser.add_argument(
        "--max_points",
        type=int,
        default=None,
        help="Sample at most N points for speed",
    )
    parser.add_argument(
        "--topk_labels",
        type=int,
        default=None,
        help="Keep only top K labels (by label_col frequency)",
    )
    parser.add_argument(
        "--save_png",
        type=Path,
        default=None,
        help="Also save a static PNG to this path",
    )
    args = parser.parse_args()

    if not args.csv.exists():
        print(f"Error: CSV not found: {args.csv}", file=sys.stderr)
        sys.exit(1)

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

    n_components = min(args.pca_components, embeddings.shape[1])
    print(f"Running PCA (n_components={n_components})...")
    pca = PCA(n_components=n_components, random_state=args.random_state)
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

    hover_cols_list, metadata_cols_list = _resolve_metadata_cols(
        plot_df, args.label_col, args.hover_cols, args.metadata_cols
    )

    # Legend label: {label_col}: {hover_cols[0] or label_col or index} — truncate 40 chars
    main_label = (
        hover_cols_list[0]
        if hover_cols_list
        else (args.label_col if args.label_col in plot_df.columns else None)
    )
    if main_label is not None:
        trunc = plot_df[main_label].fillna("").astype(str).str[:40]
    else:
        trunc = plot_df.index.astype(str)
    plot_df["legend_label"] = (
        plot_df[args.label_col].astype(str) + ": " + trunc
    )

    dataset_name = args.csv.stem
    title = f"t-SNE: {dataset_name}"

    custom_cols = [c for c in metadata_cols_list if c in plot_df.columns]
    if not custom_cols:
        custom_cols = [args.label_col] if args.label_col in plot_df.columns else []

    color_col = "legend_label"
    if args.color_by and args.color_by in plot_df.columns:
        color_col = args.color_by
    elif args.color_by and args.color_by not in plot_df.columns:
        color_col = args.label_col if args.label_col in plot_df.columns else "legend_label"

    hovertemplate = (
        "<b>%{customdata[0]}</b><extra></extra>"
        if custom_cols
        else "<extra></extra>"
    )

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
    if custom_cols:
        fig.update_traces(
            marker=dict(size=12, opacity=0.8),
            hovertemplate=hovertemplate,
        )
    else:
        fig.update_traces(marker=dict(size=12, opacity=0.8))

    fig.update_layout(
        legend=dict(
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02,
            font=dict(size=10),
            itemclick="toggle",
        ),
    )

    post_script = _make_post_script(metadata_cols_list) if metadata_cols_list else ""

    print(f"Saving HTML to {args.out}...")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(args.out), post_script=post_script)

    if args.save_png is not None:
        print(f"Saving PNG to {args.save_png}...")
        args.save_png.parent.mkdir(parents=True, exist_ok=True)
        fig.write_image(str(args.save_png))

    print(f"Done. Wrote: {args.out.absolute()}")


if __name__ == "__main__":
    main()
