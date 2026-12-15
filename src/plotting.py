"""Plotly HTML visualization builders for Stage 2 training and test evaluation.

Why this module exists:
Separating Plotly chart construction from training/evaluation logic keeps CLI
scripts focused on ML experiments while producing interactive, inspectable HTML
diagnostics in results/figures/.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.utils import ensure_dir


def _save_fig(fig: go.Figure, output_path: str | Path) -> Path:
    """Save a Plotly figure as standalone HTML, ensuring parent dirs exist."""
    out = Path(output_path)
    ensure_dir(out.parent)
    fig.write_html(str(out))
    return out


def plot_validation_heatmap(
    val_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot validation MAE heatmaps (model x feature_set) faceted by target_form."""
    target_forms = list(dict.fromkeys(val_df["target_form"].tolist()))
    families = list(dict.fromkeys(val_df["family"].tolist()))
    feature_sets = list(dict.fromkeys(val_df["feature_set"].tolist()))

    fig = make_subplots(
        rows=1,
        cols=len(target_forms),
        subplot_titles=[f"target_form = {tf}" for tf in target_forms],
        shared_yaxes=True,
    )

    for col_idx, tf in enumerate(target_forms, start=1):
        sub = val_df[val_df["target_form"] == tf]
        pivot = (
            sub.pivot(index="family", columns="feature_set", values="val_mae")
            .reindex(index=families, columns=feature_sets)
        )
        text_vals = [[f"{v:.4f}" if pd.notna(v) else "" for v in row] for row in pivot.values]
        fig.add_trace(
            go.Heatmap(
                z=pivot.values,
                x=feature_sets,
                y=families,
                text=text_vals,
                texttemplate="%{text}",
                colorscale="Viridis_r",
                showscale=(col_idx == len(target_forms)),
                colorbar={"title": "Val MAE"} if col_idx == len(target_forms) else None,
            ),
            row=1,
            col=col_idx,
        )

    fig.update_layout(
        title="Depth-Holdout Validation MAE (lower is better)",
        height=450,
    )
    return _save_fig(fig, output_path)


def plot_learning_curve(
    lc_df: pd.DataFrame,
    winner_label: str,
    output_path: str | Path,
) -> Path:
    """Plot train MAE and validation MAE vs number of fit samples for the winner."""
    melted = lc_df.melt(
        id_vars=["fraction", "n_train_samples"],
        value_vars=["train_mae", "val_mae"],
        var_name="curve",
        value_name="mae",
    )
    fig = px.line(
        melted,
        x="n_train_samples",
        y="mae",
        color="curve",
        markers=True,
        title=f"Learning Curve for Winner ({winner_label})",
        labels={
            "n_train_samples": "Number of Fit Circuits (depths below holdout)",
            "mae": "MAE",
            "curve": "Split",
        },
    )
    return _save_fig(fig, output_path)


def plot_train_val_gap(
    best_family_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot train MAE vs depth-holdout validation MAE per model family."""
    melted = best_family_df.melt(
        id_vars=["family", "feature_set", "target_form"],
        value_vars=["train_mae", "val_mae"],
        var_name="split",
        value_name="mae",
    )
    fig = px.bar(
        melted,
        x="family",
        y="mae",
        color="split",
        barmode="group",
        hover_data=["feature_set", "target_form"],
        title="Train vs Depth-Holdout Validation MAE per Model Family",
        labels={"family": "Model Family", "mae": "MAE", "split": "Split"},
    )
    return _save_fig(fig, output_path)


def plot_predicted_vs_ideal(
    test_df: pd.DataFrame,
    raw_pred: np.ndarray,
    winner_pred: np.ndarray,
    winner_label: str,
    max_points: int,
    seed: int,
    output_path: str | Path,
) -> Path:
    """Scatter plot comparing raw noisy and winner predictions against ideal_target."""
    n = len(test_df)
    if n > max_points:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(n, size=max_points, replace=False))
    else:
        idx = np.arange(n)

    ideal = test_df["ideal_target"].to_numpy(dtype=float)[idx]
    plot_df = pd.DataFrame(
        {
            "ideal_target": np.concatenate([ideal, ideal]),
            "prediction": np.concatenate([raw_pred[idx], winner_pred[idx]]),
            "method": (["raw_noisy"] * len(idx)) + ([winner_label] * len(idx)),
        }
    )

    fig = px.scatter(
        plot_df,
        x="ideal_target",
        y="prediction",
        color="method",
        opacity=0.5,
        title=f"Test Set Predicted vs Ideal ({winner_label} vs raw_noisy, n={len(idx)} sampled)",
        labels={
            "ideal_target": "Ideal Target Expectation",
            "prediction": "Estimated Expectation",
            "method": "Method",
        },
    )
    fig.add_shape(
        type="line",
        x0=-1.0,
        y0=-1.0,
        x1=1.0,
        y1=1.0,
        line={"dash": "dash", "color": "black"},
    )
    return _save_fig(fig, output_path)


def plot_test_mae_vs_depth(
    depth_summary_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot test MAE vs depth with +/- 1 std seed error bands where available."""
    fig = go.Figure()
    methods = list(dict.fromkeys(depth_summary_df["method"].tolist()))
    palette = px.colors.qualitative.Plotly

    for idx, method in enumerate(methods):
        sub = depth_summary_df[depth_summary_df["method"] == method].sort_values("depth")
        color = palette[idx % len(palette)]
        x = sub["depth"].to_numpy()
        y = sub["mae_mean"].to_numpy()
        std = sub["mae_std"].fillna(0.0).to_numpy()

        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines+markers",
                name=method,
                line={"color": color},
            )
        )
        if np.any(std > 0.0):
            fig.add_trace(
                go.Scatter(
                    x=np.concatenate([x, x[::-1]]),
                    y=np.concatenate([y + std, (y - std)[::-1]]),
                    fill="toself",
                    fillcolor="rgba(128,128,128,0.15)",
                    line={"color": "rgba(255,255,255,0)"},
                    hoverinfo="skip",
                    showlegend=False,
                    name=f"{method} +/- std",
                )
            )

    fig.update_layout(
        title="Test MAE vs Circuit Depth (with +/- 1 std across seeds)",
        xaxis_title="Circuit Depth (layers)",
        yaxis_title="Mean Absolute Error",
    )
    return _save_fig(fig, output_path)


def plot_test_comparison_bar(
    results_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Bar chart of final test MAE with bootstrap 95% CI error bars."""
    err_plus = (results_df["ci_high"] - results_df["mae"]).to_numpy()
    err_minus = (results_df["mae"] - results_df["ci_low"]).to_numpy()

    fig = go.Figure(
        data=[
            go.Bar(
                x=results_df["method"],
                y=results_df["mae"],
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": err_plus,
                    "arrayminus": err_minus,
                },
                text=[f"{v:.4f}" for v in results_df["mae"]],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title="Test Set MAE Comparison (with 95% Bootstrap CI)",
        xaxis_title="Method",
        yaxis_title="Test MAE",
    )
    return _save_fig(fig, output_path)


def plot_residual_vs_depth(
    test_df: pd.DataFrame,
    winner_pred: np.ndarray,
    winner_label: str,
    output_path: str | Path,
) -> Path:
    """Plot signed prediction residual (pred - ideal) across test depths."""
    residual = winner_pred - test_df["ideal_target"].to_numpy(dtype=float)
    res_df = pd.DataFrame(
        {
            "depth": test_df["depth"].to_numpy(dtype=int),
            "residual": residual,
            "abs_residual": np.abs(residual),
        }
    )
    summary = (
        res_df.groupby("depth", as_index=False)
        .agg(
            mean_residual=("residual", "mean"),
            std_residual=("residual", "std"),
            mae=("abs_residual", "mean"),
        )
        .sort_values("depth")
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=summary["depth"],
            y=summary["mean_residual"],
            error_y={"type": "data", "array": summary["std_residual"], "visible": True},
            mode="lines+markers",
            name="Mean signed error +/- std",
        )
    )
    fig.add_hline(y=0.0, line_dash="dash", line_color="gray")
    fig.update_layout(
        title=f"Prediction Residual (pred - ideal) vs Depth ({winner_label})",
        xaxis_title="Circuit Depth (layers)",
        yaxis_title="Signed Error (pred - ideal)",
    )
    return _save_fig(fig, output_path)


def plot_permutation_importance(
    imp_df: pd.DataFrame,
    winner_label: str,
    output_path: str | Path,
) -> Path:
    """Horizontal bar chart of test-set permutation feature importance."""
    ordered = imp_df.sort_values("importance_mean", ascending=True)
    fig = go.Figure(
        data=[
            go.Bar(
                x=ordered["importance_mean"],
                y=ordered["feature"],
                orientation="h",
                error_x={"type": "data", "array": ordered["importance_std"]},
            )
        ]
    )
    fig.update_layout(
        title=f"Test-Set Permutation Feature Importance ({winner_label})",
        xaxis_title="MAE Increase When Feature Permuted",
        yaxis_title="Feature",
    )
    return _save_fig(fig, output_path)


def plot_mae_by_bucket(
    bucket_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Grouped bar chart of test MAE per |ideal_target| magnitude bucket."""
    fig = px.bar(
        bucket_df,
        x="bucket",
        y="mae",
        color="method",
        barmode="group",
        title="Test MAE by |ideal_target| Magnitude Bucket",
        labels={"bucket": "|ideal_target| Bin", "mae": "MAE", "method": "Method"},
    )
    return _save_fig(fig, output_path)

