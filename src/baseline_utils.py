"""Shared helper utilities for baseline subset sampling, tuning selection, and plotting.

Why this module exists:
Both tuning (train validation split) and evaluation (test subset) need
reproducible seeded per-depth sampling and deterministic tie-breaking. Sharing
these helpers guarantees all baselines and ML comparisons evaluate on the exact
same circuit IDs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.utils import ensure_dir


def sample_per_depth(
    df: pd.DataFrame,
    per_depth: int | None,
    seed: int,
) -> pd.DataFrame:
    """Sample up to ``per_depth`` rows per depth using a fixed seeded shuffle.

    Why: Evaluating Mitiq ZNE and CDR across thousands of circuits can be slow,
    while balanced sampling per depth keeps depth-wise comparisons fair and
    reproducible across runs. If ``per_depth`` is None, returns all rows sorted.
    """
    if per_depth is None:
        return df.sort_values(["depth", "id"]).reset_index(drop=True)

    rng = np.random.default_rng(seed)
    sampled_parts: list[pd.DataFrame] = []
    for depth in sorted(int(d) for d in df["depth"].unique()):
        sub = df[df["depth"] == depth].sort_values("id").reset_index(drop=True)
        n_take = min(int(per_depth), len(sub))
        if n_take == len(sub):
            sampled_parts.append(sub)
        else:
            chosen_idx = np.sort(rng.choice(len(sub), size=n_take, replace=False))
            sampled_parts.append(sub.iloc[chosen_idx])

    return pd.concat(sampled_parts, ignore_index=True)


def select_best_baseline_row(tuning_df: pd.DataFrame, method: str) -> pd.Series:
    """Select the best parameter row for 'zne' or 'cdr' by MAE, then fewer runs.

    Why: If two configurations achieve identical MAE, preferring the one that
    requires fewer noisy circuit executions saves quantum hardware/simulator cost.
    """
    sub = tuning_df[(tuning_df["method"] == method) & tuning_df["mae"].notna()].copy()
    if sub.empty:
        raise ValueError(f"No valid (non-NaN) tuning results found for method={method!r}.")

    ordered = sub.sort_values(
        by=["mae", "mean_noisy_exec", "complexity_rank", "config_label"],
        ascending=[True, True, True, True],
    )
    return ordered.iloc[0]


def _save_fig(fig: go.Figure, output_path: str | Path) -> Path:
    """Write Plotly HTML figure creating parent directories if needed."""
    out = Path(output_path)
    ensure_dir(out.parent)
    fig.write_html(str(out))
    return out


def plot_zne_tuning_heatmap(zne_df: pd.DataFrame, output_path: str | Path) -> Path:
    """Save Plotly HTML heatmap of ZNE validation MAE (extrapolator x scale set)."""
    pivot = zne_df.pivot(index="extrapolator", columns="scale_factors_label", values="mae")
    text = [
        [f"{v:.4f}" if pd.notna(v) else "FAIL" for v in row] for row in pivot.values
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=list(pivot.columns),
            y=list(pivot.index),
            text=text,
            texttemplate="%{text}",
            colorscale="Viridis_r",
            colorbar={"title": "Val MAE"},
        )
    )
    fig.update_layout(
        title="ZNE Tuning Validation MAE (Scale Factor Set x Extrapolator)",
        xaxis_title="Scale Factor Set",
        yaxis_title="Extrapolator",
    )
    return _save_fig(fig, output_path)


def plot_cdr_tuning_heatmap(cdr_df: pd.DataFrame, output_path: str | Path) -> Path:
    """Save Plotly HTML heatmap of CDR validation MAE (fraction x training circuits)."""
    pivot = cdr_df.pivot(
        index="fraction_non_clifford",
        columns="num_training_circuits",
        values="mae",
    )
    text = [
        [f"{v:.4f}" if pd.notna(v) else "FAIL" for v in row] for row in pivot.values
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=[str(c) for c in pivot.columns],
            y=[str(r) for r in pivot.index],
            text=text,
            texttemplate="%{text}",
            colorscale="Viridis_r",
            colorbar={"title": "Val MAE"},
        )
    )
    fig.update_layout(
        title="CDR Tuning Validation MAE (num_training_circuits x fraction_non_clifford)",
        xaxis_title="Number of Training Circuits",
        yaxis_title="Fraction Non-Clifford",
    )
    return _save_fig(fig, output_path)


def plot_cost_comparison(cost_df: pd.DataFrame, output_path: str | Path) -> Path:
    """Save Plotly HTML bar chart comparing noisy executions per mitigated value."""
    fig = px.bar(
        cost_df,
        x="method",
        y="noisy_executions_per_value",
        color="method",
        text=[f"{v:.1f}" for v in cost_df["noisy_executions_per_value"]],
        title="Quantum Hardware/Noisy Circuit Executions per Mitigated Value",
        labels={
            "method": "Method",
            "noisy_executions_per_value": "Noisy Circuit Runs per Value",
        },
    )
    fig.update_traces(textposition="outside")
    return _save_fig(fig, output_path)


def plot_error_histograms(
    errors_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Save Plotly HTML faceted/overlaid error histograms (pred - ideal) per method."""
    fig = px.histogram(
        errors_df,
        x="signed_error",
        color="method",
        facet_col="method",
        facet_col_wrap=2,
        nbins=40,
        title="Signed Error Distribution (pred - ideal) per Method",
        labels={"signed_error": "Signed Error (pred - ideal)", "method": "Method"},
    )
    fig.add_vline(x=0.0, line_dash="dash", line_color="black")
    return _save_fig(fig, output_path)


def plot_multi_method_scatter(
    scatter_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Save Plotly HTML predicted-vs-ideal scatter faceted by method."""
    fig = px.scatter(
        scatter_df,
        x="ideal_target",
        y="prediction",
        color="method",
        facet_col="method",
        facet_col_wrap=2,
        opacity=0.55,
        title="Predicted vs Ideal Target per Method (Same Test Subset)",
        labels={
            "ideal_target": "Ideal Target Expectation",
            "prediction": "Mitigated / Predicted Value",
        },
    )
    fig.update_layout(height=750)
    return _save_fig(fig, output_path)

