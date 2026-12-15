"""Config-driven Plotly chart builders for all dashboard tabs.

Why this module exists:
Every chart pulls method colours, labels, theme font/grid colours, and
animation timings exclusively from config.yaml so methods keep a consistent
visual identity across Overview, Live Lab, Compare, Depth, Experiments, and Data.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from app.ui.theme import hex_to_rgba


def method_color(cfg: dict[str, Any], method_key: str) -> str:
    """Return the configured hex colour for a method key."""
    methods = cfg["dashboard"]["methods"]
    if method_key in methods:
        return str(methods[method_key]["color"])
    default_theme = cfg["dashboard"]["themes"]["default"]
    return str(cfg["dashboard"]["themes"][default_theme]["accent"])


def method_label(cfg: dict[str, Any], method_key: str) -> str:
    """Return the configured display label for a method key."""
    methods = cfg["dashboard"]["methods"]
    if method_key in methods:
        return str(methods[method_key]["label"])
    return method_key


def _apply_theme_layout(
    fig: go.Figure,
    cfg: dict[str, Any],
    theme_name: str,
    title: str,
    height: int = 440,
) -> go.Figure:
    """Apply transparent backgrounds and theme-matched typography/grids."""
    dash = cfg["dashboard"]
    palette = dash["themes"][theme_name]
    fig.update_layout(
        title={"text": title, "font": {"color": palette["text_primary"]}},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={
            "family": dash["fonts"]["body"],
            "color": palette["text_primary"],
        },
        legend={"font": {"color": palette["text_primary"]}},
        height=height,
        margin={"l": 45, "r": 25, "t": 55, "b": 45},
    )
    fig.update_xaxes(
        gridcolor=palette["grid_color"],
        zerolinecolor=palette["grid_color"],
        title_font={"color": palette["text_secondary"]},
        tickfont={"color": palette["text_secondary"]},
    )
    fig.update_yaxes(
        gridcolor=palette["grid_color"],
        zerolinecolor=palette["grid_color"],
        title_font={"color": palette["text_secondary"]},
        tickfont={"color": palette["text_secondary"]},
    )
    return fig


def fig_overview_animated_scatter(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    theme_name: str,
) -> go.Figure:
    """Animated noisy-vs-ideal scatter across depths with Play/Pause buttons."""
    anim = cfg["dashboard"]["animations"]
    palette = cfg["dashboard"]["themes"][theme_name]
    depths = sorted(int(d) for d in df["depth"].unique())
    first_depth = depths[0]
    first_sub = df[df["depth"] == first_depth]
    dot_color = method_color(cfg, "ML")
    ideal_color = method_color(cfg, "ideal")

    frames = []
    for d in depths:
        sub = df[df["depth"] == d]
        frames.append(
            go.Frame(
                name=str(d),
                data=[
                    go.Scatter(
                        x=sub["ideal_target"],
                        y=sub["noisy_target"],
                        mode="markers",
                        marker={"color": dot_color, "size": 7, "opacity": 0.72},
                        name=f"Depth {d}",
                    )
                ],
            )
        )

    fig = go.Figure(
        data=[
            go.Scatter(
                x=first_sub["ideal_target"],
                y=first_sub["noisy_target"],
                mode="markers",
                marker={"color": dot_color, "size": 7, "opacity": 0.72},
                name=method_label(cfg, "raw_noisy"),
            )
        ],
        frames=frames,
    )
    fig.add_shape(
        type="line",
        x0=-1.0,
        y0=-1.0,
        x1=1.0,
        y1=1.0,
        line={"dash": "dash", "color": ideal_color, "width": 2},
    )
    fig.add_shape(
        type="line",
        x0=-1.0,
        y0=0.0,
        x1=1.0,
        y1=0.0,
        line={"dash": "dot", "color": palette["text_secondary"], "width": 1},
    )
    fig.update_xaxes(range=[-1.05, 1.05], title_text="Ideal Target Expectation")
    fig.update_yaxes(range=[-1.05, 1.05], title_text="Noisy Target Expectation")

    sliders = [
        {
            "x": 0.20,
            "len": 0.78,
            "y": -0.14,
            "steps": [
                {
                    "args": [[str(d)], {"frame": {"duration": int(anim["plotly_frame_ms"]), "redraw": False}, "mode": "immediate"}],
                    "label": str(d),
                    "method": "animate",
                }
                for d in depths
            ],
            "currentvalue": {"prefix": "Depth: "},
        }
    ]
    fig.update_layout(
        updatemenus=[
            {
                "type": "buttons",
                "direction": "right",
                "showactive": False,
                "x": 0.0,
                "y": -0.16,
                "xanchor": "left",
                "yanchor": "top",
                "buttons": [
                    {
                        "label": "Play",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": int(anim["plotly_frame_ms"]), "redraw": False},
                                "transition": {"duration": int(anim["plotly_transition_ms"])},
                                "fromcurrent": True,
                            },
                        ],
                    },
                    {
                        "label": "Pause",
                        "method": "animate",
                        "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}],
                    },
                ],
            }
        ],
        sliders=sliders,
    )
    styled = _apply_theme_layout(
        fig,
        cfg,
        theme_name,
        title="Noise Squeezing Toward 0 as Circuit Depth Increases (Press Play)",
        height=510,
    )
    styled.update_layout(margin={"l": 45, "r": 25, "t": 60, "b": 115})
    return styled


def fig_live_comparison_bars(
    live_res: Any,
    cfg: dict[str, Any],
    theme_name: str,
) -> go.Figure:
    """Horizontal bar comparison of Live Lab estimates with vertical line at Ideal."""
    items = [
        ("raw_noisy", live_res.raw),
        ("ZNE", live_res.zne),
        ("CDR", live_res.cdr),
        ("ML", live_res.ml),
    ]
    valid_items = [(k, v) for k, v in items if np.isfinite(v)]
    labels = [method_label(cfg, k) for k, _ in valid_items]
    values = [float(v) for _, v in valid_items]
    colors = [method_color(cfg, k) for k, _ in valid_items]

    fig = go.Figure(
        data=[
            go.Bar(
                y=labels,
                x=values,
                orientation="h",
                marker_color=colors,
                text=[f"{v:+.4f}" for v in values],
                textposition="outside",
                cliponaxis=False,
                name="Estimate",
            )
        ]
    )
    ideal_col = method_color(cfg, "ideal")
    fig.add_vline(
        x=float(live_res.ideal),
        line_dash="dash",
        line_width=3,
        line_color=ideal_col,
        annotation_text=f"{method_label(cfg, 'ideal')}: {live_res.ideal:+.4f}",
        annotation_position="top right",
    )
    clip = cfg["ml"]["clip"]
    fig.update_xaxes(range=[float(clip[0]) - 0.25, float(clip[1]) + 0.25], title_text="Expectation Value")
    styled = _apply_theme_layout(
        fig,
        cfg,
        theme_name,
        title=f"Live Circuit Comparison (depth={live_res.depth}, seed={live_res.circuit_seed})",
        height=360,
    )
    styled.update_layout(margin={"l": 115, "r": 40, "t": 72, "b": 48})
    return styled


def fig_compare_mae_bars(
    comp_df: pd.DataFrame,
    cfg: dict[str, Any],
    theme_name: str,
) -> go.Figure:
    """Bar chart of test MAE with bootstrap 95% CI error bars using shared method colours."""
    fig = go.Figure()
    for _, row in comp_df.iterrows():
        m_key = str(row["method"])
        mae = float(row["mae"])
        fig.add_trace(
            go.Bar(
                x=[method_label(cfg, m_key)],
                y=[mae],
                name=method_label(cfg, m_key),
                marker_color=method_color(cfg, m_key),
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": [max(0.0, float(row["ci_high"]) - mae)],
                    "arrayminus": [max(0.0, mae - float(row["ci_low"]))],
                },
                text=[f"{mae:.4f}"],
                textposition="outside",
                cliponaxis=False,
            )
        )
    max_top = float((comp_df["ci_high"].max() if "ci_high" in comp_df else comp_df["mae"].max()))
    fig.update_layout(showlegend=False)
    fig.update_yaxes(title_text="Test MAE (lower is better)", range=[0.0, max_top * 1.18 if max_top > 0 else 1.0])
    styled = _apply_theme_layout(fig, cfg, theme_name, title="Test MAE with 95% Bootstrap CI")
    styled.update_layout(margin={"l": 50, "r": 25, "t": 70, "b": 50})
    return styled


def fig_compare_cost(
    cost_df: pd.DataFrame,
    cfg: dict[str, Any],
    theme_name: str,
) -> go.Figure:
    """Bar chart comparing noisy circuit executions required per mitigated value."""
    fig = go.Figure()
    for _, row in cost_df.iterrows():
        m_key = str(row["method"])
        val = float(row["noisy_executions_per_value"])
        fig.add_trace(
            go.Bar(
                x=[method_label(cfg, m_key)],
                y=[val],
                name=method_label(cfg, m_key),
                marker_color=method_color(cfg, m_key),
                text=[f"{val:.1f}x"],
                textposition="outside",
                cliponaxis=False,
            )
        )
    max_val = float(cost_df["noisy_executions_per_value"].max()) if not cost_df.empty else 1.0
    fig.update_layout(showlegend=False)
    fig.update_yaxes(title_text="Noisy Circuit Runs per Value", range=[0.0, max_val * 1.18 if max_val > 0 else 1.0])
    styled = _apply_theme_layout(fig, cfg, theme_name, title="Hardware / Noisy Execution Cost")
    styled.update_layout(margin={"l": 50, "r": 25, "t": 70, "b": 50})
    return styled


def fig_depth_curves_animated(
    depth_df: pd.DataFrame,
    train_max_depth: int,
    test_min_depth: int,
    breaking_depth: int | str | None,
    cfg: dict[str, Any],
    theme_name: str,
) -> go.Figure:
    """Animated MAE-vs-depth curves with train/test shaded boundary and breaking-depth dot."""
    anim = cfg["dashboard"]["animations"]
    palette = cfg["dashboard"]["themes"][theme_name]
    methods = list(dict.fromkeys(depth_df["method"].tolist()))
    depths = sorted(int(d) for d in depth_df["depth"].unique())

    fig = go.Figure()
    for m_key in methods:
        sub = depth_df[depth_df["method"] == m_key].sort_values("depth")
        fig.add_trace(
            go.Scatter(
                x=sub["depth"],
                y=sub["mae_mean"],
                mode="lines+markers",
                name=method_label(cfg, m_key),
                line={"color": method_color(cfg, m_key), "width": 3},
                marker={"color": method_color(cfg, m_key), "size": 7},
            )
        )

    frames = []
    for k_idx in range(1, len(depths) + 1):
        max_d = depths[k_idx - 1]
        frame_traces = []
        for m_key in methods:
            sub = depth_df[(depth_df["method"] == m_key) & (depth_df["depth"] <= max_d)].sort_values("depth")
            frame_traces.append(
                go.Scatter(
                    x=sub["depth"],
                    y=sub["mae_mean"],
                    mode="lines+markers",
                    name=method_label(cfg, m_key),
                    line={"color": method_color(cfg, m_key), "width": 3},
                    marker={"color": method_color(cfg, m_key), "size": 7},
                )
            )
        frames.append(go.Frame(name=str(max_d), data=frame_traces))
    fig.frames = frames

    fig.add_vrect(
        x0=train_max_depth,
        x1=test_min_depth,
        fillcolor=hex_to_rgba(palette["accent"], 0.14),
        line_width=1,
        line_dash="dot",
        line_color=palette["accent"],
        annotation_text="Train -> Test Extrapolation Gap",
        annotation_position="top left",
    )

    if isinstance(breaking_depth, (int, float)) and not isinstance(breaking_depth, bool):
        bd = int(breaking_depth)
        ml_sub = depth_df[(depth_df["method"] == "ML") & (depth_df["depth"] == bd)]
        if not ml_sub.empty:
            fig.add_trace(
                go.Scatter(
                    x=[bd],
                    y=[float(ml_sub["mae_mean"].iloc[0])],
                    mode="markers",
                    name="Breaking Depth",
                    marker={"color": palette["danger_color"], "size": 15, "symbol": "circle-open-dot"},
                )
            )

    fig.update_layout(
        updatemenus=[
            {
                "type": "buttons",
                "direction": "right",
                "showactive": False,
                "x": 0.0,
                "y": 1.12,
                "xanchor": "left",
                "yanchor": "top",
                "buttons": [
                    {
                        "label": "Play",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": int(anim["plotly_frame_ms"]), "redraw": False},
                                "transition": {"duration": int(anim["plotly_transition_ms"])},
                                "fromcurrent": True,
                            },
                        ],
                    }
                ],
            }
        ]
    )
    fig.update_xaxes(title_text="Test Circuit Depth (layers)")
    fig.update_yaxes(title_text="Mean Absolute Error")
    styled = _apply_theme_layout(fig, cfg, theme_name, title="Test MAE vs Circuit Depth", height=495)
    styled.update_layout(
        title={"y": 0.96, "yanchor": "top"},
        margin={"l": 45, "r": 25, "t": 95, "b": 45},
    )
    return styled


def fig_exp_e1_bars(e1_df: pd.DataFrame, cfg: dict[str, Any], theme_name: str) -> go.Figure:
    """Grouped bar chart for E1 comparing default vs realistic across methods."""
    fig = go.Figure()
    profiles = list(dict.fromkeys(e1_df["profile"].tolist()))
    methods = list(dict.fromkeys(e1_df["method"].tolist()))
    palette = cfg["dashboard"]["themes"][theme_name]
    prof_colors = [palette["accent"], method_color(cfg, "ML"), method_color(cfg, "ZNE")]

    for idx, prof in enumerate(profiles):
        sub = e1_df[e1_df["profile"] == prof].set_index("method").reindex(methods).reset_index()
        fig.add_trace(
            go.Bar(
                x=[method_label(cfg, m) for m in sub["method"]],
                y=sub["mae"],
                name=prof,
                marker_color=prof_colors[idx % len(prof_colors)],
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": (sub["ci_high"] - sub["mae"]).clip(lower=0.0),
                    "arrayminus": (sub["mae"] - sub["ci_low"]).clip(lower=0.0),
                },
            )
        )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Test MAE")
    return _apply_theme_layout(fig, cfg, theme_name, title="E1: Default vs Realistic Noise MAE")


def fig_exp_e2_curves(
    e2_df: pd.DataFrame,
    ref_lines: dict[str, dict[str, float]],
    cfg: dict[str, Any],
    theme_name: str,
) -> go.Figure:
    """Learning curves with +/- 1 std error bands and baseline horizontal reference lines."""
    profiles = list(dict.fromkeys(e2_df["profile"].tolist()))
    fig = make_subplots(rows=1, cols=len(profiles), subplot_titles=profiles)
    ml_col = method_color(cfg, "ML")

    for col_idx, prof in enumerate(profiles, start=1):
        sub = e2_df[e2_df["profile"] == prof].sort_values("n_train_circuits")
        x = sub["n_train_circuits"].to_numpy()
        y = sub["mae_mean"].to_numpy()
        s = sub["mae_std"].to_numpy()
        fig.add_trace(
            go.Scatter(x=x, y=y, mode="lines+markers", name=f"{prof} ML", line={"color": ml_col, "width": 3}),
            row=1,
            col=col_idx,
        )
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([x, x[::-1]]),
                y=np.concatenate([y + s, (y - s)[::-1]]),
                fill="toself",
                fillcolor=hex_to_rgba(ml_col, 0.2),
                line={"color": "rgba(0,0,0,0)"},
                showlegend=False,
            ),
            row=1,
            col=col_idx,
        )
        for ref_idx, ref_key in enumerate(("raw_noisy", "ZNE", "CDR")):
            if ref_key in ref_lines.get(prof, {}):
                ann_pos = ("top right", "top left", "bottom right")[ref_idx % 3]
                fig.add_hline(
                    y=float(ref_lines[prof][ref_key]),
                    line_dash="dash",
                    line_color=method_color(cfg, ref_key),
                    annotation_text=method_label(cfg, ref_key),
                    annotation_position=ann_pos,
                    row=1,
                    col=col_idx,
                )

    fig.update_xaxes(title_text="Training Circuits")
    fig.update_yaxes(title_text="Test MAE")
    styled = _apply_theme_layout(fig, cfg, theme_name, title="E2: Learning Curves vs Training Size", height=480)
    styled.update_layout(margin={"l": 55, "r": 30, "t": 85, "b": 50})
    return styled


def fig_exp_e2_surface_3d(
    e3_df: pd.DataFrame,
    profile: str,
    cfg: dict[str, Any],
    theme_name: str,
) -> go.Figure:
    """3D surface of (training size x test depth x MAE) for the selected profile."""
    sub = e3_df[e3_df["profile"] == profile]
    pivot = (
        sub.pivot_table(
            index="test_depth",
            columns="n_train_circuits",
            values="ml_mae",
            aggfunc="mean",
        )
        .sort_index()
    )
    fig = go.Figure(
        data=[
            go.Surface(
                x=pivot.columns.to_numpy(dtype=float),
                y=pivot.index.to_numpy(dtype=float),
                z=pivot.values,
                colorscale="Viridis",
                colorbar={"title": "Test MAE"},
            )
        ]
    )
    fig.update_layout(
        scene={
            "xaxis": {"title": "Training Circuits"},
            "yaxis": {"title": "Test Depth"},
            "zaxis": {"title": "Test MAE"},
        }
    )
    return _apply_theme_layout(
        fig,
        cfg,
        theme_name,
        title=f"E2/E3 3D Surface: Training Size x Test Depth x MAE ({profile})",
        height=500,
    )


def fig_exp_e3_lines(e3_df: pd.DataFrame, cfg: dict[str, Any], theme_name: str) -> go.Figure:
    """Lines per max training depth k showing test MAE across depths 10..20."""
    profiles = list(dict.fromkeys(e3_df["profile"].tolist()))
    fig = make_subplots(rows=1, cols=len(profiles), subplot_titles=profiles)
    palette = cfg["dashboard"]["themes"][theme_name]
    line_colors = [
        method_color(cfg, "ZNE"),
        method_color(cfg, "CDR"),
        palette["accent"],
        method_color(cfg, "ML"),
    ]

    for col_idx, prof in enumerate(profiles, start=1):
        sub_p = e3_df[e3_df["profile"] == prof]
        k_vals = sorted(int(k) for k in sub_p["train_max_depth"].unique())
        for idx, k in enumerate(k_vals):
            sub_k = sub_p[sub_p["train_max_depth"] == k].sort_values("test_depth")
            fig.add_trace(
                go.Scatter(
                    x=sub_k["test_depth"],
                    y=sub_k["ml_mae"],
                    mode="lines+markers",
                    name=f"{prof} k={k}",
                    line={"color": line_colors[idx % len(line_colors)], "width": 2.5},
                ),
                row=1,
                col=col_idx,
            )

    fig.update_xaxes(title_text="Test Depth")
    fig.update_yaxes(title_text="Test MAE")
    styled = _apply_theme_layout(fig, cfg, theme_name, title="E3: Depth Limit Extrapolation (Trained 2..k)", height=480)
    styled.update_layout(margin={"l": 55, "r": 30, "t": 85, "b": 50})
    return styled


def fig_exp_e4_heatmap(e4_df: pd.DataFrame, cfg: dict[str, Any], theme_name: str) -> go.Figure:
    """Heatmap comparing raw, mismatched ML, and retrained target ML across noise profiles."""
    z_mat = e4_df[["raw_mae", "mismatch_ml_mae", "retrained_target_mae"]].to_numpy()
    y_labels = e4_df["test_profile"].tolist()
    x_labels = [
        method_label(cfg, "raw_noisy"),
        f"ML ({e4_df['train_profile'].iloc[0]}-trained)",
        "ML (retrained on target)",
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=z_mat,
            x=x_labels,
            y=y_labels,
            text=[[f"{v:.4f}" for v in row] for row in z_mat],
            texttemplate="%{text}",
            colorscale="Viridis_r",
            colorbar={"title": "Test MAE"},
        )
    )
    return _apply_theme_layout(fig, cfg, theme_name, title="E4: Noise Mismatch Matrix", height=420)


def fig_exp_e5_shots(e5_df: pd.DataFrame, cfg: dict[str, Any], theme_name: str) -> go.Figure:
    """Line plot of MAE vs measurement shots alongside theoretical shot-noise floor."""
    palette = cfg["dashboard"]["themes"][theme_name]
    series = [
        ("raw_mae", method_label(cfg, "raw_noisy"), method_color(cfg, "raw_noisy"), "solid"),
        ("global_rescale_mae", method_label(cfg, "global_rescale"), method_color(cfg, "global_rescale"), "dot"),
        ("depth_rescale_mae", method_label(cfg, "depth_rescale"), method_color(cfg, "depth_rescale"), "dash"),
        ("ml_mae", method_label(cfg, "ML"), method_color(cfg, "ML"), "solid"),
        ("theoretical_shot_floor_rmse", "Theoretical Shot Floor", palette["warning_color"], "dashdot"),
    ]
    fig = go.Figure()
    for col, label, color, dash in series:
        fig.add_trace(
            go.Scatter(
                x=e5_df["shots"],
                y=e5_df[col],
                mode="lines+markers",
                name=label,
                line={"color": color, "dash": dash, "width": 2.5},
            )
        )
    fig.update_xaxes(type="log", title_text="Shots (log scale)")
    fig.update_yaxes(title_text="Error (MAE / Shot Floor)")
    return _apply_theme_layout(fig, cfg, theme_name, title="E5: Finite Shots vs Shot-Noise Floor")


def fig_data_histogram(df: pd.DataFrame, cfg: dict[str, Any], theme_name: str) -> go.Figure:
    """Overlaid histogram of noisy_target and ideal_target expectations."""
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=df["ideal_target"],
            name=method_label(cfg, "ideal"),
            marker_color=method_color(cfg, "ideal"),
            opacity=0.6,
            nbinsx=40,
        )
    )
    fig.add_trace(
        go.Histogram(
            x=df["noisy_target"],
            name=method_label(cfg, "raw_noisy"),
            marker_color=method_color(cfg, "raw_noisy"),
            opacity=0.6,
            nbinsx=40,
        )
    )
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title_text="Expectation Value")
    fig.update_yaxes(title_text="Circuit Count")
    return _apply_theme_layout(fig, cfg, theme_name, title="Distribution of Ideal vs Noisy Targets", height=380)


def fig_data_3d_scatter(df: pd.DataFrame, cfg: dict[str, Any], theme_name: str) -> go.Figure:
    """Rotatable 3D scatter of (noisy_target, ideal_target, depth)."""
    color_train = method_color(cfg, "ML")
    color_test = method_color(cfg, "ZNE")
    fig = go.Figure()
    for split_name, col in (("train", color_train), ("test", color_test)):
        sub = df[df["split"] == split_name]
        if not sub.empty:
            fig.add_trace(
                go.Scatter3d(
                    x=sub["ideal_target"],
                    y=sub["noisy_target"],
                    z=sub["depth"],
                    mode="markers",
                    name=split_name,
                    marker={"color": col, "size": 3.5, "opacity": 0.72},
                )
            )
    fig.update_layout(
        scene={
            "xaxis": {"title": "Ideal Target"},
            "yaxis": {"title": "Noisy Target"},
            "zaxis": {"title": "Circuit Depth"},
        }
    )
    return _apply_theme_layout(fig, cfg, theme_name, title="3D Dataset Explorer (Ideal x Noisy x Depth)", height=520)

