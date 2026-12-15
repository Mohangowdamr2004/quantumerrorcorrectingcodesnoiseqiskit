"""Overview tab: Three.js hero, 4 KPI metric cards, and animated depth scatter.

Why this module exists:
Gives newcomers an immediate visual intuition for quantum error mitigation:
KPI cards show how much each method lowers MAE relative to raw noisy values,
and the depth-animated scatter lets you watch noisy expectations squeeze toward
zero as circuit depth increases.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from app.data_access import load_dataset_sample_combined, load_final_comparison
from app.ui.charts import fig_overview_animated_scatter, method_color, method_label
from app.ui.components import render_hero, render_metric_card, render_missing_card


def render(
    cfg: dict[str, Any],
    profile: str,
    theme_name: str,
    animations_enabled: bool,
) -> None:
    """Render the Overview tab for the currently selected noise profile."""
    render_hero(
        cfg=cfg,
        profile=profile,
        theme_name=theme_name,
        animations_enabled=animations_enabled,
    )

    comp_res = load_final_comparison(cfg, profile)
    if not comp_res.ok:
        render_missing_card(cfg, comp_res)
    else:
        comp_df = comp_res.data
        comp_indexed = comp_df.set_index("method")
        best_method = str(comp_df.sort_values("mae").iloc[0]["method"])
        card_keys = ["raw_noisy", "ZNE", "CDR", "ML"]
        cols = st.columns(len(card_keys))

        for idx, m_key in enumerate(card_keys):
            with cols[idx]:
                if m_key in comp_indexed.index:
                    row = comp_indexed.loc[m_key]
                    mae_val = float(row["mae"])
                    impr = float(row["improvement_pct"])
                    runs = float(row["noisy_runs_per_value"])
                    sub_text = f"95% CI [{float(row['ci_low']):.4f}, {float(row['ci_high']):.4f}] | {runs:.0f}x runs"
                    count_int = int(round(impr)) if m_key != "raw_noisy" else None
                    render_metric_card(
                        cfg=cfg,
                        title=method_label(cfg, m_key),
                        value_text=f"MAE {mae_val:.5f}",
                        sub_text=sub_text,
                        accent_color=method_color(cfg, m_key),
                        stagger_idx=idx,
                        is_winner=(m_key == best_method),
                        animations_enabled=animations_enabled,
                        countup_int=count_int,
                    )
                else:
                    render_metric_card(
                        cfg=cfg,
                        title=method_label(cfg, m_key),
                        value_text="N/A",
                        sub_text="Not present in comparison table",
                        accent_color=method_color(cfg, m_key),
                        stagger_idx=idx,
                        animations_enabled=animations_enabled,
                    )

    sample_res = load_dataset_sample_combined(cfg, profile)
    if not sample_res.ok:
        render_missing_card(cfg, sample_res)
        return

    st.plotly_chart(
        fig_overview_animated_scatter(sample_res.data, cfg, theme_name),
        width="stretch",
    )

