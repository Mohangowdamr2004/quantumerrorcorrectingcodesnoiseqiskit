"""About tab: plain-language guide, glossary, limits, citations, and System check.

Why this module exists:
Documents the project's scientific assumptions, AI assistance disclosure, and
citations strictly from config.yaml, while providing a live artifact audit
panel powered by data_access.system_status().
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from app.data_access import system_status
from app.ui.components import render_glass_card


def render(
    cfg: dict[str, Any],
    profile: str,
    theme_name: str,
    animations_enabled: bool,
) -> None:
    """Render the About and System check tab."""
    txt = cfg["dashboard"]["text"]
    accent = cfg["dashboard"]["themes"][theme_name]["accent"]
    warn_col = cfg["dashboard"]["themes"][theme_name]["warning_color"]

    render_glass_card(
        cfg=cfg,
        title="How This Project Works",
        body_text=str(txt["about_overview"]),
        stagger_idx=0,
        animations_enabled=animations_enabled,
        accent_color=accent,
    )
    render_glass_card(
        cfg=cfg,
        title="Honest Limits & Assumptions",
        body_text=str(txt["honest_limits"]),
        stagger_idx=1,
        animations_enabled=animations_enabled,
        accent_color=warn_col,
    )
    render_glass_card(
        cfg=cfg,
        title="AI-Use Statement",
        body_text=str(txt["ai_use_note"]),
        stagger_idx=2,
        animations_enabled=animations_enabled,
    )

    st.subheader("Glossary")
    for item in txt["glossary"]:
        with st.expander(str(item["term"]), expanded=False):
            st.write(str(item["definition"]))

    st.subheader("Citations")
    for cite in txt["citations"]:
        st.markdown(f"- {cite}")

    with st.expander("System check (artifact & hash verification)", expanded=False):
        status_rows = system_status(cfg, profile)
        st.dataframe(pd.DataFrame(status_rows), width="stretch", hide_index=True)

