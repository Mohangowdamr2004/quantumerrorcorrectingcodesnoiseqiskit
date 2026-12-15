"""Config-driven CSS theme generator and injector for the Streamlit dashboard.

Why this module exists:
Generating CSS from a template filled exclusively from config.yaml ensures
every colour, font family, blur, tilt angle, stagger delay, and animation speed
lives in one validated configuration source, supports instant dark/light
switching, and omits all @keyframes rules cleanly when animations are toggled off.
"""

from __future__ import annotations

from string import Template
from typing import Any

import streamlit as st


def hex_to_rgb_tuple(hex_color: str) -> tuple[int, int, int]:
    """Convert a '#RRGGBB' hex colour string to an (r, g, b) integer tuple."""
    clean = hex_color.lstrip("#")
    return int(clean[0:2], 16), int(clean[2:4], 16), int(clean[4:6], 16)


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    """Convert a '#RRGGBB' hex string into an rgba(r, g, b, alpha) CSS value."""
    r, g, b = hex_to_rgb_tuple(hex_color)
    return f"rgba({r}, {g}, {b}, {alpha:.3f})"


_BASE_CSS_TEMPLATE = Template(
    """
<style>
:root {
  --qc-bg-primary: $bg_primary;
  --qc-bg-secondary: $bg_secondary;
  --qc-blob-1: $blob_1_rgba;
  --qc-blob-2: $blob_2_rgba;
  --qc-card-bg: $card_bg_rgba;
  --qc-card-border: $card_border;
  --qc-card-shadow: $card_shadow_rgba;
  --qc-text-primary: $text_primary;
  --qc-text-secondary: $text_secondary;
  --qc-accent: $accent;
  --qc-accent-glow: $accent_glow_rgba;
  --qc-success: $success_color;
  --qc-success-glow: $success_glow_rgba;
  --qc-warning: $warning_color;
  --qc-danger: $danger_color;
  --qc-font-heading: $font_heading;
  --qc-font-body: $font_body;
  --qc-font-mono: $font_mono;
  --qc-hover-lift: ${hover_lift_px}px;
  --qc-tilt-deg: ${tilt_deg}deg;
  --qc-float-amp: ${float_amplitude_px}px;
}

.stApp {
  background: radial-gradient(circle at 12% 10%, var(--qc-blob-1), transparent 45%),
              radial-gradient(circle at 88% 18%, var(--qc-blob-2), transparent 42%),
              linear-gradient(160deg, var(--qc-bg-primary) 0%, var(--qc-bg-secondary) 100%);
  color: var(--qc-text-primary);
  font-family: var(--qc-font-body);
}

header[data-testid="stHeader"] {
  background: transparent;
}

button[role="tab"] {
  color: var(--qc-text-secondary) !important;
}

button[role="tab"][aria-selected="true"] {
  color: var(--qc-text-primary) !important;
  font-weight: 600;
}

[data-testid="stExpander"] {
  background: var(--qc-card-bg);
  border: 1px solid var(--qc-card-border);
  border-radius: 12px;
}

section[data-testid="stSidebar"] {
  background: var(--qc-bg-secondary);
  border-right: 1px solid var(--qc-card-border);
}

h1, h2, h3, h4 {
  font-family: var(--qc-font-heading);
  color: var(--qc-text-primary);
}

p, span, label, .stMarkdown {
  color: var(--qc-text-primary);
}

code, pre {
  font-family: var(--qc-font-mono);
}

.qc-bg-blobs {
  position: fixed;
  inset: 0;
  pointer-events: none;
  z-index: 0;
  overflow: hidden;
}

.qc-blob {
  position: absolute;
  width: 420px;
  height: 420px;
  border-radius: 50%;
  filter: blur(90px);
  opacity: 0.45;
}

.qc-blob-a {
  top: -120px;
  left: -80px;
  background: var(--qc-blob-1);
}

.qc-blob-b {
  bottom: -140px;
  right: -80px;
  background: var(--qc-blob-2);
}

.qc-glass-card {
  background: var(--qc-card-bg);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  border: 1px solid var(--qc-card-border);
  border-radius: 16px;
  padding: 1.05rem 1.2rem;
  box-shadow: 0 10px 30px var(--qc-card-shadow);
  transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
  margin-bottom: 0.9rem;
}

.qc-glass-card:hover {
  transform: perspective(900px) translateY(calc(-1 * var(--qc-hover-lift))) rotateX(1.2deg) rotateY(var(--qc-tilt-deg));
  border-color: var(--qc-accent);
  box-shadow: 0 16px 38px var(--qc-accent-glow);
}

.qc-winner-card {
  border: 1.5px solid var(--qc-success);
  box-shadow: 0 0 22px var(--qc-success-glow);
}

.qc-metric-label {
  font-size: 0.8rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--qc-text-secondary);
  margin-bottom: 0.25rem;
}

.qc-metric-value {
  font-size: 1.85rem;
  font-weight: 700;
  font-family: var(--qc-font-heading);
  color: var(--qc-text-primary);
  line-height: 1.15;
}

.qc-metric-sub {
  font-size: 0.85rem;
  color: var(--qc-text-secondary);
  margin-top: 0.3rem;
}

.qc-badge {
  display: inline-block;
  padding: 0.2rem 0.6rem;
  border-radius: 999px;
  font-size: 0.76rem;
  font-weight: 600;
  border: 1px solid var(--qc-accent);
  color: var(--qc-accent);
  background: var(--qc-accent-glow);
}

.qc-badge-warn {
  border-color: var(--qc-warning);
  color: var(--qc-warning);
  background: transparent;
}

div[data-testid="stPlotlyChart"], .qc-chart-card {
  background: var(--qc-card-bg);
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  border: 1px solid var(--qc-card-border);
  border-radius: 16px;
  padding: 0.65rem 0.85rem;
  box-shadow: 0 14px 34px var(--qc-card-shadow);
  margin-top: 0.45rem;
  margin-bottom: 1.15rem;
  overflow: hidden;
}

.qc-pulse-dot {
  display: inline-block;
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: var(--qc-danger);
  margin-right: 0.4rem;
}

@media (max-width: 768px) {
  .qc-glass-card:hover {
    transform: none;
  }
  .qc-metric-value {
    font-size: 1.45rem;
  }
  .qc-blob {
    width: 220px;
    height: 220px;
  }
}

$animation_css
</style>
"""
)

_ANIMATION_CSS_TEMPLATE = Template(
    """
@property --qc-count {
  syntax: "<integer>";
  initial-value: 0;
  inherits: false;
}

@keyframes qcFadeUp {
  0% {
    opacity: 0;
    transform: translateY(14px);
  }
  100% {
    opacity: 1;
    transform: translateY(0);
  }
}

@keyframes qcFloat {
  0%, 100% {
    transform: translateY(0px);
    box-shadow: 0 14px 34px var(--qc-card-shadow);
  }
  50% {
    transform: translateY(calc(-1 * var(--qc-float-amp)));
    box-shadow: 0 22px 44px var(--qc-accent-glow);
  }
}

@keyframes qcBlobDrift {
  0%, 100% {
    transform: translate(0px, 0px) scale(1.0);
  }
  50% {
    transform: translate(32px, -24px) scale(1.08);
  }
}

@keyframes qcPulse {
  0%, 100% {
    transform: scale(1.0);
    opacity: 1.0;
  }
  50% {
    transform: scale(1.45);
    opacity: 0.55;
  }
}

@keyframes qcCountUp {
  from {
    --qc-count: 0;
  }
  to {
    --qc-count: var(--qc-target-int, 0);
  }
}

.qc-stagger {
  animation: qcFadeUp ${fade_duration_ms}ms ease both;
  animation-delay: var(--qc-delay, 0ms);
}

div[data-testid="stPlotlyChart"], .qc-chart-card {
  animation: qcFloat ${float_duration_s}s ease-in-out infinite;
}

.qc-blob-a {
  animation: qcBlobDrift 18s ease-in-out infinite;
}

.qc-blob-b {
  animation: qcBlobDrift 22s ease-in-out infinite reverse;
}

.qc-pulse-dot {
  animation: qcPulse ${pulse_duration_s}s ease-in-out infinite;
}

.qc-countup-int::after {
  counter-reset: qc-num var(--qc-count);
  content: counter(qc-num);
  animation: qcCountUp ${countup_duration_ms}ms ease-out forwards;
}

@media (max-width: 768px) {
  div[data-testid="stPlotlyChart"], .qc-chart-card {
    animation: none;
  }
}

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation: none !important;
    transition: none !important;
  }
}
"""
)


def build_css(
    cfg: dict[str, Any],
    theme_name: str,
    animations_enabled: bool,
) -> str:
    """Build the full <style> CSS string strictly from config palettes and timings.

    Why: When ``animations_enabled`` is False, all ``@keyframes`` rules are omitted
    entirely so both tests and users with reduced-motion preference get zero
    CSS keyframe animations.
    """
    dash = cfg["dashboard"]
    palette = dash["themes"][theme_name]
    fonts = dash["fonts"]
    anim = dash["animations"]

    anim_css = ""
    if animations_enabled:
        anim_css = _ANIMATION_CSS_TEMPLATE.substitute(
            fade_duration_ms=int(anim["fade_duration_ms"]),
            float_duration_s=float(anim["float_duration_s"]),
            pulse_duration_s=float(anim["pulse_duration_s"]),
            countup_duration_ms=int(anim["countup_duration_ms"]),
        )

    return _BASE_CSS_TEMPLATE.substitute(
        bg_primary=palette["bg_primary"],
        bg_secondary=palette["bg_secondary"],
        blob_1_rgba=hex_to_rgba(palette["bg_blob_1"], 0.28),
        blob_2_rgba=hex_to_rgba(palette["bg_blob_2"], 0.26),
        card_bg_rgba=hex_to_rgba(palette["card_bg"], 0.78),
        card_border=palette["card_border"],
        card_shadow_rgba=hex_to_rgba(palette["card_shadow"], 0.45),
        text_primary=palette["text_primary"],
        text_secondary=palette["text_secondary"],
        accent=palette["accent"],
        accent_glow_rgba=hex_to_rgba(palette["accent"], 0.22),
        success_color=palette["success_color"],
        success_glow_rgba=hex_to_rgba(palette["success_color"], 0.30),
        warning_color=palette["warning_color"],
        danger_color=palette["danger_color"],
        font_heading=fonts["heading"],
        font_body=fonts["body"],
        font_mono=fonts["mono"],
        hover_lift_px=int(anim["hover_lift_px"]),
        tilt_deg=float(anim["tilt_deg"]),
        float_amplitude_px=int(anim["float_amplitude_px"]),
        animation_css=anim_css,
    )


def inject_theme(
    cfg: dict[str, Any],
    theme_name: str,
    animations_enabled: bool,
) -> None:
    """Inject the generated CSS and background glow blobs into the Streamlit page."""
    st.markdown(
        build_css(cfg, theme_name=theme_name, animations_enabled=animations_enabled),
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="qc-bg-blobs"><div class="qc-blob qc-blob-a"></div>'
        '<div class="qc-blob qc-blob-b"></div></div>',
        unsafe_allow_html=True,
    )

