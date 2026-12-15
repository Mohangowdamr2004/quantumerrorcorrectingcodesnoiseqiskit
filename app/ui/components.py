"""Reusable glassmorphic UI components, Three.js hero renderer, and tab guard.

Why this module exists:
Centralizing card markup, Jinja2 Three.js hero rendering, friendly missing-data
cards, and per-tab exception isolation keeps tab modules focused on quantum
content while guaranteeing one broken tab never crashes the rest of the app.
"""

from __future__ import annotations

import html
import traceback
from pathlib import Path
from typing import Any, Callable

import jinja2
import streamlit as st

from app.data_access import LoadResult
from app.ui.theme import hex_to_rgba

_TEMPLATE_DIR = Path(__file__).resolve().parent


def render_hero(
    cfg: dict[str, Any],
    profile: str,
    theme_name: str,
    animations_enabled: bool,
) -> None:
    """Render the interactive Three.js hero banner filled strictly from config."""
    dash = cfg["dashboard"]
    hero_cfg = dash["hero"]
    palette = dash["themes"][theme_name]
    methods = dash["methods"]

    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(_TEMPLATE_DIR)),
        autoescape=True,
    )
    template = env.get_template("hero.html.j2")
    orb_colors = [
        methods["ideal"]["color"],
        methods["ML"]["color"],
        methods["ZNE"]["color"],
        methods["CDR"]["color"],
        palette["accent"],
    ]
    rendered_html = template.render(
        app_title=dash["app_title"],
        tagline=dash["tagline"],
        profile_label=f"profile: {profile}",
        threejs_cdn_url=hero_cfg["threejs_cdn_url"],
        height_px=int(hero_cfg["height_px"]),
        particle_count=int(hero_cfg["particle_count"]),
        orb_count=int(hero_cfg["orb_count"]),
        float_amplitude=float(hero_cfg["float_amplitude"]),
        connection_distance=float(hero_cfg["connection_distance"]),
        orb_colors=orb_colors,
        animations_enabled=bool(animations_enabled),
        font_heading=dash["fonts"]["heading"],
        text_primary=palette["text_primary"],
        text_secondary=palette["text_secondary"],
        accent=palette["accent"],
        card_border=palette["card_border"],
        card_bg_rgba=hex_to_rgba(palette["card_bg"], 0.72),
        card_shadow_rgba=hex_to_rgba(palette["card_shadow"], 0.55),
        bg_primary_rgba=hex_to_rgba(palette["bg_primary"], 0.65),
        blob_1_rgba=hex_to_rgba(palette["bg_blob_1"], 0.35),
        blob_2_rgba=hex_to_rgba(palette["bg_blob_2"], 0.35),
        blob_2=palette["bg_blob_2"],
    )
    st.iframe(
        rendered_html,
        width="stretch",
        height=int(hero_cfg["height_px"]) + 12,
        alt=str(dash["app_title"]),
    )


def render_metric_card(
    cfg: dict[str, Any],
    title: str,
    value_text: str,
    sub_text: str,
    accent_color: str,
    stagger_idx: int = 0,
    is_winner: bool = False,
    animations_enabled: bool = True,
    countup_int: int | None = None,
) -> None:
    """Render a glassmorphic KPI card with optional stagger, winner glow, and int count-up."""
    delay_ms = int(cfg["dashboard"]["animations"]["stagger_delay_ms"]) * int(stagger_idx)
    classes = ["qc-glass-card"]
    if animations_enabled:
        classes.append("qc-stagger")
    if is_winner:
        classes.append("qc-winner-card")

    count_html = ""
    if countup_int is not None and animations_enabled:
        count_html = (
            f' <span class="qc-badge">'
            f'<span class="qc-countup-int" style="--qc-target-int: {int(countup_int)};"></span>'
            f'% gain</span>'
        )
    elif countup_int is not None:
        count_html = f' <span class="qc-badge">{int(countup_int)}% gain</span>'

    safe_title = html.escape(title)
    safe_val = html.escape(value_text)
    safe_sub = html.escape(sub_text)

    st.markdown(
        f"""
        <div class="{' '.join(classes)}" style="--qc-delay: {delay_ms}ms; border-top: 3px solid {accent_color};">
          <div class="qc-metric-label">{safe_title}{count_html}</div>
          <div class="qc-metric-value">{safe_val}</div>
          <div class="qc-metric-sub">{safe_sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_glass_card(
    cfg: dict[str, Any],
    title: str,
    body_text: str,
    stagger_idx: int = 0,
    animations_enabled: bool = True,
    accent_color: str | None = None,
) -> None:
    """Render a glassmorphic content card with escaped body text."""
    delay_ms = int(cfg["dashboard"]["animations"]["stagger_delay_ms"]) * int(stagger_idx)
    classes = ["qc-glass-card"] + (["qc-stagger"] if animations_enabled else [])
    border_style = f"border-left: 4px solid {accent_color};" if accent_color else ""
    st.markdown(
        f"""
        <div class="{' '.join(classes)}" style="--qc-delay: {delay_ms}ms; {border_style}">
          <div class="qc-metric-label">{html.escape(title)}</div>
          <div style="font-size: 0.95rem; line-height: 1.55;">{html.escape(body_text)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_missing_card(cfg: dict[str, Any], result: LoadResult) -> None:
    """Display a friendly warning card when a required dataset/result file is missing."""
    theme_name = st.session_state.get("selected_theme", cfg["dashboard"]["themes"]["default"])
    warn_color = cfg["dashboard"]["themes"][theme_name]["warning_color"]
    render_glass_card(
        cfg=cfg,
        title="Data Unavailable",
        body_text=result.error or "Required file is missing or invalid.",
        accent_color=warn_color,
        animations_enabled=False,
    )


def run_with_tab_guard(
    cfg: dict[str, Any],
    tab_label: str,
    fn: Callable[..., None],
    *args: Any,
    **kwargs: Any,
) -> None:
    """Run a tab renderer safely so an exception in one tab never breaks other tabs."""
    try:
        fn(*args, **kwargs)
    except Exception as exc:
        traceback.print_exc()
        theme_name = st.session_state.get("selected_theme", cfg["dashboard"]["themes"]["default"])
        danger_color = cfg["dashboard"]["themes"][theme_name]["danger_color"]
        render_glass_card(
            cfg=cfg,
            title=f"Error rendering {tab_label}",
            body_text=f"{type(exc).__name__}: {exc}",
            accent_color=danger_color,
            animations_enabled=False,
        )

