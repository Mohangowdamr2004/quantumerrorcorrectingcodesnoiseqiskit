"""Experiments tab: interactive sub-tabs for Stage 4 experiments E1 through E5.

Why this module exists:
Surfaces the controlled experiments probing when ML mitigation shines (noise
realism, data efficiency) and when it breaks (severe depth cutoff, shifted
hardware noise, extreme low-shot variance).
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from app.data_access import load_experiment_table, load_experiments_summary
from app.ui.charts import (
    fig_exp_e1_bars,
    fig_exp_e2_curves,
    fig_exp_e2_surface_3d,
    fig_exp_e3_lines,
    fig_exp_e4_heatmap,
    fig_exp_e5_shots,
)
from app.ui.components import render_glass_card, render_missing_card


def render(
    cfg: dict[str, Any],
    profile: str,
    theme_name: str,
    animations_enabled: bool,
) -> None:
    """Render the Experiments tab with sub-tabs E1..E5."""
    sum_res = load_experiments_summary(cfg)
    if not sum_res.ok:
        render_missing_card(cfg, sum_res)
        return

    summary = sum_res.data
    exp_keys = ["E1", "E2", "E3", "E4", "E5"]
    sub_tabs = st.tabs(exp_keys)

    # E1: Noise realism
    with sub_tabs[0]:
        if "E1" in summary:
            e1_df = pd.DataFrame(summary["E1"]["rows"])
            st.plotly_chart(fig_exp_e1_bars(e1_df, cfg, theme_name), width="stretch")
            st.dataframe(e1_df[["profile", "method", "mae", "improvement_pct", "noisy_runs_per_value"]], width="stretch", hide_index=True)

    # E2: Training size + 3D surface
    with sub_tabs[1]:
        if "E2" in summary:
            frames = [pd.DataFrame(v) for v in summary["E2"]["rows_by_profile"].values()]
            e2_df = pd.concat(frames, ignore_index=True)
            ref_lines = summary["E2"]["reference_lines"]
            st.plotly_chart(fig_exp_e2_curves(e2_df, ref_lines, cfg, theme_name), width="stretch")

            if "E3" in summary:
                e3_df = pd.DataFrame(summary["E3"]["per_depth_rows"])
                surf_prof = profile if profile in e3_df["profile"].unique() else str(e3_df["profile"].iloc[0])
                st.plotly_chart(fig_exp_e2_surface_3d(e3_df, surf_prof, cfg, theme_name), width="stretch")

            st.dataframe(e2_df, width="stretch", hide_index=True)

    # E3: Depth limit
    with sub_tabs[2]:
        if "E3" in summary:
            e3_df = pd.DataFrame(summary["E3"]["per_depth_rows"])
            break_df = pd.DataFrame(summary["E3"]["breaking_depths"]).copy()
            for col in ("breaking_depth_vs_raw", "breaking_depth_vs_zne"):
                if col in break_df.columns:
                    break_df[col] = break_df[col].astype(str)
            st.plotly_chart(fig_exp_e3_lines(e3_df, cfg, theme_name), width="stretch")
            st.dataframe(break_df, width="stretch", hide_index=True)

    # E4: Noise mismatch
    with sub_tabs[3]:
        e4_res = load_experiment_table(
            cfg,
            cfg["experiments"]["mismatch"]["train_profile"],
            "exp_e4",
            {"train_profile", "test_profile", "raw_mae", "mismatch_ml_mae", "retrained_target_mae"},
        )
        if not e4_res.ok:
            render_missing_card(cfg, e4_res)
        else:
            e4_df = e4_res.data
            st.plotly_chart(fig_exp_e4_heatmap(e4_df, cfg, theme_name), width="stretch")
            st.dataframe(e4_df, width="stretch", hide_index=True)

    # E5: Finite shots
    with sub_tabs[4]:
        e5_res = load_experiment_table(
            cfg,
            cfg["active_noise_profile"],
            "exp_e5",
            {"profile", "shots", "raw_mae", "ml_mae", "theoretical_shot_floor_rmse"},
        )
        if not e5_res.ok:
            render_missing_card(cfg, e5_res)
        else:
            e5_df = e5_res.data
            st.plotly_chart(fig_exp_e5_shots(e5_df, cfg, theme_name), width="stretch")
            st.dataframe(e5_df, width="stretch", hide_index=True)

    if "findings" in summary:
        render_glass_card(
            cfg=cfg,
            title="Generated Findings (from saved experiment numbers)",
            body_text=" | ".join(summary["findings"]),
            animations_enabled=animations_enabled,
            accent_color=cfg["dashboard"]["themes"][theme_name]["accent"],
        )

