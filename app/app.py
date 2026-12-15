"""Streamlit entry point for P13: Machine-Learning Error Mitigation Studio.

Why this module exists:
Wires together config loading, session state, sidebar controls (profile,
dark/light theme, animation toggle), CSS theme injection, and all 7 isolated
tabs under per-tab error guards so the dashboard stays resilient and entirely
config-driven.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Callable

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_APP_DIR = Path(__file__).resolve().parent
# Streamlit puts app/ on sys.path[0], which causes app/app.py to shadow the
# `app` package (`'app' is not a package`). Put PROJECT_ROOT first and drop app/.
sys.path = [p for p in sys.path if Path(p or ".").resolve() != _APP_DIR]
if str(PROJECT_ROOT) in sys.path:
    sys.path.remove(str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from app.state import (
    KEY_ANIMATIONS,
    KEY_PROFILE,
    KEY_THEME,
    handle_profile_change,
    init_session_state,
)
from app.tabs import (
    about,
    compare,
    data_explorer,
    depth,
    experiments,
    live_lab,
    overview,
)
from app.ui.components import run_with_tab_guard
from app.ui.theme import inject_theme
from src.config_loader import load_config

_TAB_RENDERERS: dict[str, Callable[..., None]] = {
    "overview": overview.render,
    "live_lab": live_lab.render,
    "compare": compare.render,
    "depth": depth.render,
    "experiments": experiments.render,
    "data_explorer": data_explorer.render,
    "about": about.render,
}


def _resolve_config_path() -> Path:
    """Resolve config YAML path from QC_PROJECT_CONFIG env var or repo root."""
    env_override = os.environ.get("QC_PROJECT_CONFIG")
    if env_override:
        return Path(env_override)
    return PROJECT_ROOT.joinpath("config", "config.yaml")


def main() -> None:
    """Configure page, render sidebar, inject theme CSS, and dispatch tabs."""
    cfg: dict[str, Any] = load_config(_resolve_config_path())
    dash = cfg["dashboard"]

    st.set_page_config(
        page_title=str(dash["app_title"]),
        page_icon=str(dash["page_icon"]),
        layout="wide",
    )

    init_session_state(cfg)

    with st.sidebar:
        st.title(str(dash["app_title"]))
        profile = st.selectbox(
            "Noise Profile",
            options=list(dash["profiles"]),
            key=KEY_PROFILE,
        )
        handle_profile_change(profile)

        theme_options = ["dark", "light"]
        theme_name = st.radio(
            "Theme",
            options=theme_options,
            horizontal=True,
            key=KEY_THEME,
        )
        animations_enabled = st.toggle(
            "Animations",
            key=KEY_ANIMATIONS,
        )
        st.divider()
        prof_cfg = cfg["noise_profiles"][profile]
        st.caption(
            f"Target: `{cfg['target_observable']}` | p1=`{prof_cfg['p1']}` | p2=`{prof_cfg['p2']}`"
        )

    inject_theme(
        cfg=cfg,
        theme_name=str(theme_name),
        animations_enabled=bool(animations_enabled),
    )

    tab_specs = dash["tabs"]
    st_tabs = st.tabs([str(spec["label"]) for spec in tab_specs])

    for st_tab, spec in zip(st_tabs, tab_specs):
        tab_key = str(spec["key"])
        tab_label = str(spec["label"])
        renderer = _TAB_RENDERERS[tab_key]
        with st_tab:
            run_with_tab_guard(
                cfg,
                tab_label,
                renderer,
                cfg,
                profile,
                str(theme_name),
                bool(animations_enabled),
            )


if __name__ == "__main__":
    main()

