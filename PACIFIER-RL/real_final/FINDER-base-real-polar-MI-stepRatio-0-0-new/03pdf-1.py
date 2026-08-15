#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Patch
from matplotlib import colors as mcolors


def load_auc_dash(csv_path: str) -> pd.DataFrame:
    """
    Read auc_scores_with_dash.csv (contains '-' placeholders).
    Rows = Dataset, Cols = Method.
    """
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Input dash CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, index_col=0)
    df = df.replace("-", np.nan)
    df = df.apply(pd.to_numeric, errors="coerce")
    df.index = df.index.astype(str)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def canonicalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Backward compatibility:
      - If legacy 'PACIFIER' exists, rename it to 'PACIFIER-RL'
      - If duplicate columns appear after renaming, merge them by taking row-wise min
        (lower AUC is better; duplicates should typically be identical anyway)
    """
    rename_map = {}
    for c in df.columns:
        if str(c).strip() == "PACIFIER":
            rename_map[c] = "PACIFIER-RL"

    if rename_map:
        df = df.rename(columns=rename_map)

    if len(set(df.columns)) == len(df.columns):
        return df

    merged = {}
    for c in df.columns:
        if c not in merged:
            merged[c] = df[c]
        else:
            merged[c] = pd.concat([merged[c], df[c]], axis=1).min(axis=1, skipna=True)

    return pd.DataFrame(merged, index=df.index)


def ordered_methods(cols):
    """
    Sort methods alphabetically, but enforce tail ordering:
      ... , PACIFIER-Greedy (2nd last), PACIFIER-RL (last)
    """
    cols = [str(c).strip() for c in cols]

    pinned_last = ["PACIFIER-RL"] if "PACIFIER-RL" in cols else []
    pinned_second_last = ["PACIFIER-Greedy"] if "PACIFIER-Greedy" in cols else []

    pinned = set(pinned_last + pinned_second_last)
    core = sorted([c for c in cols if c not in pinned])

    tail = []
    if pinned_second_last:
        tail += pinned_second_last
    if pinned_last:
        tail += pinned_last

    return core + tail


def simplify_dataset_name(name: str) -> str:
    """
    Remove numeric token(s) separated by underscores.
    Example: follow_2111_good -> follow_good
    """
    parts = [p for p in str(name).split("_") if not p.isdigit()]
    return "_".join(parts) if parts else str(name)


def extract_node_count(name: str):
    """
    Extract node count from the numeric underscore token(s).
    Example: follow_2111_good -> 2111
    Rule: take the FIRST token that is all digits.
    If none found, return None.
    """
    for p in str(name).split("_"):
        if p.isdigit():
            return int(p)
    return None


def sort_datasets_by_node_count(df: pd.DataFrame) -> pd.DataFrame:
    """
    Sort datasets (rows) by extracted node count ascending.
    Datasets without node count go to the end.
    Tie-breaker: original dataset name (lexicographic).
    """
    idx = list(df.index)
    keys = []
    for name in idx:
        n = extract_node_count(name)
        key = (n is None, n if n is not None else 10**18, name)
        keys.append((name, key))

    sorted_idx = [name for name, _ in sorted(keys, key=lambda t: t[1])]
    return df.loc[sorted_idx]


def get_text_color(value: float, vmin: float, vmax: float) -> str:
    """
    Choose annotation text color based on cell intensity.
    """
    if np.isnan(value):
        return "#777777"

    if vmax <= vmin:
        return "black"

    ratio = (value - vmin) / (vmax - vmin)

    # For darker cells, use white text; otherwise black.
    return "white" if ratio >= 0.55 else "black"


def style_xticklabels(ax):
    """
    Highlight PACIFIER family in x-axis labels.
    """
    for lbl in ax.get_xticklabels():
        txt = lbl.get_text()
        if txt.startswith("PACIFIER"):
            lbl.set_fontweight("bold")
            lbl.set_color("#8b0000")


def lighten_color(color, amount=0.18):
    """
    Slightly mix a color with white to create softer fill colors.
    amount in [0,1], larger means lighter.
    """
    rgb = np.array(mcolors.to_rgb(color))
    white = np.array([1.0, 1.0, 1.0])
    return tuple((1 - amount) * rgb + amount * white)


def darken_color(color, amount=0.22):
    """
    Slightly darken a color for bar edges.
    amount in [0,1], larger means darker.
    """
    rgb = np.array(mcolors.to_rgb(color))
    return tuple((1 - amount) * rgb)


def get_method_palette(methods):
    """
    Build a stable, publication-friendly palette.
    PACIFIER family gets warm highlight colors.
    Others use a balanced tab20 palette.
    """
    base = list(plt.get_cmap("tab20").colors)
    non_pac = [m for m in methods if not m.startswith("PACIFIER")]

    palette = {}
    for i, m in enumerate(non_pac):
        palette[m] = lighten_color(base[i % len(base)], amount=0.08)

    if "PACIFIER-Greedy" in methods:
        palette["PACIFIER-Greedy"] = "#f4a261"  # warm orange
    if "PACIFIER-RL" in methods:
        palette["PACIFIER-RL"] = "#d1495b"      # deep coral red

    return palette


def plot_heatmap(
    df: pd.DataFrame,
    out_pdf: str,
    title: str,
    annot_decimals: int = 3,
    cmap_name: str = "YlGnBu_r"
):
    """
    Improved heatmap:
      - better colormap
      - NaN shown as light gray
      - each cell annotated with score
      - white grid lines between cells
      - PACIFIER columns highlighted in tick labels
    """
    df = df[ordered_methods(df.columns)]
    df = sort_datasets_by_node_count(df)

    display_index = [simplify_dataset_name(i) for i in df.index]
    data = df.values.astype(float)
    masked = np.ma.masked_invalid(data)

    n_rows, n_cols = df.shape
    fig_w = max(9, 0.55 * n_cols + 4.5)
    fig_h = max(6.5, 0.34 * n_rows + 3.0)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), constrained_layout=True)

    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad(color="#eeeeee")

    finite_vals = data[np.isfinite(data)]
    if finite_vals.size == 0:
        vmin, vmax = 0.0, 1.0
    else:
        vmin, vmax = float(np.min(finite_vals)), float(np.max(finite_vals))
        if np.isclose(vmin, vmax):
            vmax = vmin + 1e-9

    im = ax.imshow(
        masked,
        aspect="auto",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest"
    )

    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Method", fontsize=11)
    ax.set_ylabel("Dataset (sorted by node count)", fontsize=11)

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(df.columns, rotation=45, ha="right", fontsize=10)

    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(display_index, fontsize=9)

    style_xticklabels(ax)

    # Remove major tick marks
    ax.tick_params(axis="both", which="major", length=0)

    # White cell borders
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)

    # Annotate every cell
    for i in range(n_rows):
        for j in range(n_cols):
            val = data[i, j]
            if np.isnan(val):
                txt = "—"
                color = "#777777"
                weight = "normal"
            else:
                txt = f"{val:.{annot_decimals}f}"
                color = get_text_color(val, vmin, vmax)
                weight = "semibold"

            t = ax.text(
                j, i, txt,
                ha="center", va="center",
                fontsize=8.3,
                color=color,
                fontweight=weight
            )

            # Slight outline for readability
            if color == "white":
                t.set_path_effects([pe.withStroke(linewidth=1.2, foreground="black", alpha=0.25)])
            else:
                t.set_path_effects([pe.withStroke(linewidth=1.0, foreground="white", alpha=0.20)])

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("AUC (lower is better)", fontsize=10)
    cbar.ax.tick_params(labelsize=9)

    # Clean frame
    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def plot_grouped_bar_by_dataset(
    df: pd.DataFrame,
    out_pdf: str,
    title: str,
    annotate_best: bool = True,
    annotate_decimals: int = 3
):
    """
    Beautified grouped bar chart:
      - x-axis: datasets (sorted by node count)
      - grouped bars: each method is one bar in the group
      - no std / error bars
      - PACIFIER family highlighted with warm colors and stronger edges
      - best method per dataset optionally annotated
      - cleaner grid, legend, spacing, and background
    """
    df = df[ordered_methods(df.columns)]
    df = sort_datasets_by_node_count(df)

    datasets = list(df.index)
    display_datasets = [simplify_dataset_name(d) for d in datasets]
    methods = list(df.columns)
    values = df.values.astype(float)  # (n_datasets, n_methods)

    n_datasets = len(datasets)
    n_methods = len(methods)
    x = np.arange(n_datasets)

    group_width = 0.82
    width = group_width / max(n_methods, 1)
    offsets = (np.arange(n_methods) - (n_methods - 1) / 2.0) * width

    fig_w = max(11, 0.56 * n_datasets + 5.5)
    fig_h = 6.6 if n_methods <= 8 else 7.2
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), constrained_layout=True)

    palette = get_method_palette(methods)
    bar_containers = []

    finite_vals = values[np.isfinite(values)]
    if finite_vals.size == 0:
        y_max = 1.0
    else:
        y_max = float(np.max(finite_vals))

    # Background styling
    ax.set_facecolor("#fbfbfd")
    fig.patch.set_facecolor("white")

    for i, m in enumerate(methods):
        face = palette[m]
        edge = darken_color(face, amount=0.28)
        is_pacifier = m.startswith("PACIFIER")

        bars = ax.bar(
            x + offsets[i],
            values[:, i],
            width=width * 0.96,
            label=m,
            color=face,
            edgecolor=edge,
            linewidth=1.6 if is_pacifier else 0.9,
            alpha=0.98 if is_pacifier else 0.88,
            zorder=3
        )
        bar_containers.append(bars)

        # Gentle hatch for PACIFIER family to improve distinguishability in grayscale printing
        if is_pacifier:
            for rect in bars:
                rect.set_hatch("//")

    # Mark the best (lowest) method for each dataset
    if annotate_best and n_datasets > 0 and n_methods > 0:
        headroom = max(0.02, 0.05 * max(y_max, 1e-9))
        for d_idx in range(n_datasets):
            row = values[d_idx]
            finite_mask = np.isfinite(row)
            if not finite_mask.any():
                continue

            best_idx = np.nanargmin(row)
            best_val = row[best_idx]
            best_x = x[d_idx] + offsets[best_idx]

            ax.scatter(
                best_x,
                best_val + headroom * 0.25,
                marker="*",
                s=88,
                color="#c1121f",
                edgecolors="white",
                linewidths=0.7,
                zorder=5
            )

            ax.text(
                best_x,
                best_val + headroom * 0.58,
                f"{best_val:.{annotate_decimals}f}",
                ha="center",
                va="bottom",
                fontsize=8.4,
                color="#7f1d1d",
                fontweight="semibold",
                rotation=90,
                zorder=6,
                path_effects=[pe.withStroke(linewidth=2.2, foreground="white", alpha=0.96)]
            )

    # Axes and grid styling
    ax.set_xticks(x)
    ax.set_xticklabels(display_datasets, rotation=42, ha="right", fontsize=9.5)
    ax.set_ylabel("AUC (lower is better)", fontsize=11)
    ax.set_xlabel("Dataset (sorted by node count)", fontsize=11)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=8, y=1.01)

    top_pad = max(0.04, y_max * 0.14)
    ax.set_ylim(0, y_max + top_pad)
    ax.margins(x=0.02)

    ax.grid(axis="y", linestyle="--", linewidth=0.75, alpha=0.32, zorder=0)
    ax.set_axisbelow(True)

    # Subtle separators between dataset groups
    for gx in np.arange(-0.5, n_datasets, 1.0):
        ax.axvline(gx, color="#eeeeee", linewidth=0.7, zorder=1)

    # Clean spines
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#d0d0d0")
    ax.spines["bottom"].set_color("#d0d0d0")

    # Custom legend to keep styles stable
    legend_handles = []
    for m in methods:
        face = palette[m]
        edge = darken_color(face, amount=0.28)
        is_pacifier = m.startswith("PACIFIER")
        legend_handles.append(
            Patch(
                facecolor=face,
                edgecolor=edge,
                linewidth=1.5 if is_pacifier else 0.9,
                hatch="//" if is_pacifier else None,
                label=m,
                alpha=0.98 if is_pacifier else 0.88,
            )
        )

    legend = ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=min(6, max(1, n_methods)),
        fontsize=9,
        frameon=False,
        title="Method",
        borderaxespad=0.0,
        columnspacing=1.4,
        handletextpad=0.6
    )
    plt.setp(legend.get_title(), fontsize=9.5, fontweight="bold")

    # Emphasize PACIFIER labels in legend text
    for txt in legend.get_texts():
        if txt.get_text().startswith("PACIFIER"):
            txt.set_fontweight("bold")
            txt.set_color("#9b2226")

    # Small note explaining the star marker
    if annotate_best:
        ax.text(
            0.995,
            1.01,
            "* best per dataset",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=9,
            color="#6b7280"
        )

    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default="./auc_results/auc_scores_with_dash.csv",
                    help="Dash CSV path (default: ./auc_results/auc_scores_with_dash.csv)")
    ap.add_argument("--out_dir", type=str, default="./pdf/",
                    help="Output directory (default: ./pdf/)")
    ap.add_argument("--heatmap_title", type=str, default="AUC Heatmap",
                    help="Heatmap title")
    ap.add_argument("--bar_title", type=str, default="AUC by Dataset (sorted by node count)",
                    help="Bar title")
    ap.add_argument("--heatmap_decimals", type=int, default=3,
                    help="Number of decimals shown inside heatmap cells")
    ap.add_argument("--bar_decimals", type=int, default=3,
                    help="Number of decimals shown for best-bar annotations")
    ap.add_argument("--heatmap_cmap", type=str, default="YlGnBu_r",
                    help="Matplotlib colormap name for heatmap")
    ap.add_argument("--disable_best_annot", action="store_true",
                    help="Disable best-value annotation for each dataset in grouped bar chart")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    df = load_auc_dash(args.csv)
    df = canonicalize_columns(df)
    df = df[ordered_methods(df.columns)]
    df = sort_datasets_by_node_count(df)

    heatmap_pdf = os.path.join(args.out_dir, "auc_heatmap.pdf")
    bar_pdf = os.path.join(args.out_dir, "auc_bar_by_dataset.pdf")

    plot_heatmap(
        df,
        heatmap_pdf,
        args.heatmap_title,
        annot_decimals=args.heatmap_decimals,
        cmap_name=args.heatmap_cmap
    )
    plot_grouped_bar_by_dataset(
        df,
        bar_pdf,
        args.bar_title,
        annotate_best=not args.disable_best_annot,
        annotate_decimals=args.bar_decimals
    )

    print("[DONE]")
    print("  input  :", os.path.abspath(args.csv))
    print("  heatmap:", os.path.abspath(heatmap_pdf))
    print("  bar    :", os.path.abspath(bar_pdf))


if __name__ == "__main__":
    main()
