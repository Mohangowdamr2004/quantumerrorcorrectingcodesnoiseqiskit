"""Compare tab: head-to-head MAE, bootstrap CIs, cost comparison, and CSV download.

Why this module exists:
Compares every mitigation strategy on the exact same test circuits so accuracy
gains can be weighed fairly against quantum hardware execution cost.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from app.data_access import load_final_ci, load_final_comparison, load_final_cost
from app.ui.charts import fig_compare_cost, fig_compare_mae_bars
from app.ui.components import render_missing_card


def render(
    cfg: dict[str, Any],
    profile: str,
    theme_name: str,
    animations_enabled: bool,
) -> None:
    """Render the Compare tab for the selected noise profile."""
    _ = animations_enabled
    comp_res = load_final_comparison(cfg, profile)
    cost_res = load_final_cost(cfg, profile)
    ci_res = load_final_ci(cfg, profile)

    if not comp_res.ok:
        render_missing_card(cfg, comp_res)
        return

    comp_df = comp_res.data
    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(
            fig_compare_mae_bars(comp_df, cfg, theme_name),
            width="stretch",
        )

    with col_right:
        if cost_res.ok:
            st.plotly_chart(
                fig_compare_cost(cost_res.data, cfg, theme_name),
                width="stretch",
            )
        else:
            render_missing_card(cfg, cost_res)

    st.subheader("Full Comparison Results")
    st.dataframe(comp_df, width="stretch", hide_index=True)

    if ci_res.ok:
        st.subheader("Paired Bootstrap Confidence Intervals")
        st.dataframe(ci_res.data, width="stretch", hide_index=True)

    if cost_res.ok:
        st.subheader("Hardware vs Classical Cost Breakdown")
        st.dataframe(cost_res.data, width="stretch", hide_index=True)

    st.download_button(
        label=f"Download {profile} comparison CSV",
        data=comp_df.to_csv(index=False).encode("utf-8"),
        file_name=f"{profile}_{cfg['dashboard']['filenames']['final_comparison']}",
        mime="text/csv",
    )

