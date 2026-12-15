"""Centralized Streamlit session_state key definitions and reset helpers.

Why this module exists:
Defining every session_state key in one file prevents key typos across tabs and
guarantees that switching the active noise profile cleanly resets profile-bound
state (live simulation output, circuit counter, and verify results).
"""

from __future__ import annotations

from typing import Any

import streamlit as st

KEY_PROFILE = "selected_profile"
KEY_PREV_PROFILE = "previous_profile"
KEY_THEME = "selected_theme"
KEY_ANIMATIONS = "animations_enabled"
KEY_LIVE_COUNTER = "live_circuit_counter"
KEY_LIVE_DEPTH = "live_selected_depth"
KEY_LIVE_RESULT = "live_last_result"
KEY_VERIFY_RESULT = "live_verify_result"


def init_session_state(cfg: dict[str, Any]) -> None:
    """Initialize default session_state values strictly from config.yaml."""
    dash = cfg["dashboard"]
    default_profile = str(dash["default_profile"])
    default_theme = str(dash["themes"]["default"])
    default_anim = bool(dash["animations"]["enabled_by_default"])
    default_depth = int(dash["live_lab"]["default_depth"])

    if KEY_PROFILE not in st.session_state:
        st.session_state[KEY_PROFILE] = default_profile
    if KEY_PREV_PROFILE not in st.session_state:
        st.session_state[KEY_PREV_PROFILE] = st.session_state[KEY_PROFILE]
    if KEY_THEME not in st.session_state:
        st.session_state[KEY_THEME] = default_theme
    if KEY_ANIMATIONS not in st.session_state:
        st.session_state[KEY_ANIMATIONS] = default_anim
    if KEY_LIVE_COUNTER not in st.session_state:
        st.session_state[KEY_LIVE_COUNTER] = 0
    if KEY_LIVE_DEPTH not in st.session_state:
        st.session_state[KEY_LIVE_DEPTH] = default_depth
    if KEY_LIVE_RESULT not in st.session_state:
        st.session_state[KEY_LIVE_RESULT] = None
    if KEY_VERIFY_RESULT not in st.session_state:
        st.session_state[KEY_VERIFY_RESULT] = None


def handle_profile_change(new_profile: str) -> None:
    """Reset profile-dependent session state whenever the user switches profiles."""
    prev = st.session_state.get(KEY_PREV_PROFILE)
    if prev != new_profile:
        st.session_state[KEY_PREV_PROFILE] = new_profile
        st.session_state[KEY_LIVE_RESULT] = None
        st.session_state[KEY_VERIFY_RESULT] = None

