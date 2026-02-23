# embedding-viz (metrics-to-actions)

Interactive t-SNE visualization and quantitative metrics from embedding DataFrames or CSVs. Works with any schema: configurable column names, flexible embedding formats (string lists, arrays, or multiple numeric columns), and optional metadata.

## Install

```bash
pip install -e .
```

Or from project root:

```bash
pip install -e ./metrics-to-actions
```

## Quick start

If your CSV has a label column and an embedding column (e.g. `features__*` or a list column), use defaults:

```bash
python -m embedding_viz.run --csv /path/to/embeddings.csv
```

Output folder (next to the CSV or under `--out_dir`):

```
embeddings__tsne_run/
├── tsne.html
├── tsne_points.csv
├── global_metrics.json
├── per_sku_metrics.csv
├── per_sample_metrics.csv
├── margins.csv
├── confusion_pairs.csv
├── distance_summary.json
└── intra_inter_hist.png   (if --hist)
```

If the folder exists, a unique suffix is used: `embeddings__tsne_run__001`, etc.

## Adapting to your data

**Minimum required:** One embedding column (list/array of floats or multiple numeric columns) + one label column (group ID).

**Example 1 – Custom label column:**
```bash
python -m embedding_viz.run --csv data.csv --label_col category
```

**Example 2 – Custom embedding column:**
```bash
python -m embedding_viz.run --csv data.csv --embedding_col my_embeddings
```

**Example 3 – Custom hover columns:**
```bash
python -m embedding_viz.run --csv data.csv --hover_cols title,author,year
```

**Example 4 – Python API (DataFrame input):**
```python
import pandas as pd
from pathlib import Path
from embedding_viz.run import run_from_dataframe

df = pd.read_csv("my_data.csv")
out_dir = run_from_dataframe(
    df,
    embedding_col="embeddings",
    label_col="category",
    out_dir=Path("output"),
    hover_cols="title,description",
)
```

## Column reference

| Column | Purpose |
|--------|---------|
| `label_col` | Grouping, color, per-label metrics (default: `label`) |
| `embedding_col` | Numeric vectors (auto: first `features__*` or parseable list column) |
| `hover_cols` | Tooltip columns (comma-separated; first = main) |
| `metadata_cols` | Columns for click modal (default: same as `hover_cols`) |

## Output files

| File | Description |
|------|-------------|
| `tsne.html` | Interactive t-SNE visualization |
| `tsne_points.csv` | 2D coordinates for each point |
| `global_metrics.json` | N samples, 1-NN accuracy, intra/inter distances, etc. |
| `per_sku_metrics.csv` | Per-label metrics |
| `per_sample_metrics.csv` | Per-sample margins and nearest-neighbor info |
| `margins.csv` | Margins and top-1 correctness |
| `confusion_pairs.csv` | Top confusion pairs |
| `distance_summary.json` | Min/max/mean distances |
| `intra_inter_hist.png` | Intra vs inter distance histogram (if `--hist`) |

## CLI options

### run.py (full pipeline)

| Flag | Default | Description |
|------|---------|-------------|
| `--csv` | (required) | Input CSV path |
| `--label_col` | `label` | Column for grouping |
| `--embedding_col` | auto | Embedding column (auto: `features__*` or first parseable list) |
| `--hover_cols` | auto | Comma-separated tooltip columns |
| `--metadata_cols` | auto | Columns for click modal |
| `--embedding_dim` | — | If set, validate embedding dimension |
| `--perplexity` | 30 | t-SNE perplexity |
| `--pca_components` | 50 | PCA dimensions before t-SNE |
| `--random_state` | 42 | Random seed |
| `--color_by` | — | Color points by column |
| `--max_points` | — | Sample at most N points |
| `--topk_labels` | — | Keep only top K labels by frequency |
| `--out_dir` | — | Parent dir for run folder (default: next to CSV) |
| `--hist` | False | Save intra_inter_hist.png |

### tsne.py (standalone HTML)

```bash
python -m embedding_viz.tsne --csv /path/to/features.csv --out tsne.html
```

| Flag | Default | Description |
|------|---------|-------------|
| `--csv` | (required) | Input CSV path |
| `--out` | `tsne.html` | Output HTML path |
| `--label_col` | `label` | Grouping column |
| `--embedding_col` | auto | Embedding column |
| `--hover_cols` | auto | Tooltip columns |
| `--metadata_cols` | auto | Click modal columns |
| `--embedding_dim` | — | Validate embedding dimension |
| `--perplexity` | 30 | t-SNE perplexity |
| `--pca_components` | 50 | PCA dimensions |
| `--color_by` | — | Color by column |
| `--max_points` | — | Sample at most N points |
| `--topk_labels` | — | Keep only top K labels |
| `--save_png` | — | Also save static PNG |
