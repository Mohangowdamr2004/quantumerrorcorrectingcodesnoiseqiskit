"""Data explorer tab: filterable dataset preview, histogram, 3D scatter, CSV export.

Why this module exists:
Lets students inspect the actual simulated circuits' expectation values across
train and test splits, see how noise distorts the distribution, and download
filtered slices without opening huge raw CSVs in Excel.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from app.data_access import load_dataset_split
from app.ui.charts import fig_data_3d_scatter, fig_data_histogram
from app.ui.components import render_missing_card


def render(
    cfg: dict[str, Any],
    profile: str,
    theme_name: str,
    animations_enabled: bool,
) -> None:
    """Render the interactive Data explorer tab."""
    _ = animations_enabled
    train_res = load_dataset_split(cfg, profile, "train")
    test_res = load_dataset_split(cfg, profile, "test")

    if not train_res.ok:
        render_missing_card(cfg, train_res)
        return
    if not test_res.ok:
        render_missing_card(cfg, test_res)
        return

    df_all = pd.concat([train_res.data, test_res.data], ignore_index=True)
    d_min = int(df_all["depth"].min())
    d_max = int(df_all["depth"].max())

    c1, c2 = st.columns(2)
    with c1:
        split_choice = st.selectbox("Split filter", options=["all", "train", "test"], index=0)
    with c2:
        depth_range = st.slider(
            "Depth range",
            min_value=d_min,
            max_value=d_max,
            value=(d_min, d_max),
        )

    filtered = df_all[
        (df_all["depth"] >= depth_range[0]) & (df_all["depth"] <= depth_range[1])
    ]
    if split_choice != "all":
        filtered = filtered[filtered["split"] == split_choice]

    preview_rows = int(cfg["dashboard"]["data"]["preview_rows"])
    display_cols = [c for c in filtered.columns if c != "circuit_qasm"]
    st.caption(f"Showing first {min(preview_rows, len(filtered))} of {len(filtered)} filtered rows (profile `{profile}`).")
    st.dataframe(filtered[display_cols].head(preview_rows), width="stretch", hide_index=True)

    max_pts = int(cfg["dashboard"]["data"]["max_scatter_points"])
    if len(filtered) > max_pts:
        rng = np.random.default_rng(int(cfg["project"]["seed"]))
        idx = np.sort(rng.choice(len(filtered), size=max_pts, replace=False))
        plot_df = filtered.iloc[idx]
    else:
        plot_df = filtered

    if not plot_df.empty:
        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(fig_data_histogram(plot_df, cfg, theme_name), width="stretch")
        with col_b:
            st.plotly_chart(fig_data_3d_scatter(plot_df, cfg, theme_name), width="stretch")

    st.download_button(
        label="Download filtered CSV",
        data=filtered[display_cols].to_csv(index=False).encode("utf-8"),
        file_name=f"{profile}_{split_choice}_filtered.csv",
        mime="text/csv",
    )

