"""Depth tab: animated MAE-vs-depth curves, train/test boundary, and breaking depth.

Why this module exists:
Visualizes how every method scales as circuits grow deeper beyond the
training regime (depths 2..8 -> 10..20) and marks any breaking depth where ML
first degrades worse than raw noisy measurements.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from app.data_access import load_experiment_table, load_final_by_depth
from app.ui.charts import fig_depth_curves_animated
from app.ui.components import render_glass_card, render_missing_card


def render(
    cfg: dict[str, Any],
    profile: str,
    theme_name: str,
    animations_enabled: bool,
) -> None:
    """Render the Depth extrapolation analysis tab."""
    depth_res = load_final_by_depth(cfg, profile)
    if not depth_res.ok:
        render_missing_card(cfg, depth_res)
        return

    depth_df = depth_res.data
    train_max = int(cfg["depth_split"]["train"]["max"])
    test_min = int(cfg["depth_split"]["test"]["min"])

    break_res = load_experiment_table(
        cfg,
        profile,
        "exp_e3_breaks",
        {"profile", "train_max_depth", "breaking_depth_vs_raw", "breaking_depth_vs_zne"},
    )
    breaking_depth: int | str | None = None
    if break_res.ok:
        b_df = break_res.data
        full_k_row = b_df[b_df["train_max_depth"] == train_max]
        if not full_k_row.empty:
            raw_b = full_k_row.iloc[0]["breaking_depth_vs_raw"]
            breaking_depth = None if str(raw_b) == "none" else int(float(raw_b))

    st.plotly_chart(
        fig_depth_curves_animated(
            depth_df=depth_df,
            train_max_depth=train_max,
            test_min_depth=test_min,
            breaking_depth=breaking_depth,
            cfg=cfg,
            theme_name=theme_name,
        ),
        width="stretch",
    )

    # Generate factual depth findings strictly from depth_df.
    best_per_depth = (
        depth_df.sort_values(["depth", "mae_mean"])
        .groupby("depth", as_index=False)
        .first()
    )
    win_summary = best_per_depth.groupby("method")["depth"].apply(lambda s: list(s.astype(int))).to_dict()
    break_msg = (
        f"ML breaking depth vs raw (trained on 2..{train_max}): depth {breaking_depth}."
        if breaking_depth is not None
        else f"ML stays better than raw noisy across all test depths (breaking depth = none)."
    )
    if breaking_depth is not None:
        st.markdown(
            f'<div class="qc-glass-card"><span class="qc-pulse-dot"></span>{break_msg}</div>',
            unsafe_allow_html=True,
        )

    render_glass_card(
        cfg=cfg,
        title="Depth Scaling Summary",
        body_text=f"{break_msg} Lowest-MAE method per test depth: {win_summary}.",
        animations_enabled=animations_enabled,
        accent_color=cfg["dashboard"]["themes"][theme_name]["accent"],
    )

