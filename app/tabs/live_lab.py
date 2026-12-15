"""Live Lab tab: interactive single-circuit simulator comparing Raw, ZNE, CDR, and ML.

Why this module exists:
Letting the user pick any circuit depth and run all mitigation methods side by
side demonstrates extrapolation behavior, circuit gate count growth, execution
cost differences, and exact consistency with offline CSV simulations.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from app.data_access import (
    load_baseline_params,
    load_best_params,
    load_dataset_split,
    load_profile_model,
)
from app.live.engine import run_live_circuit, verify_dataset_row_consistency
from app.state import (
    KEY_LIVE_COUNTER,
    KEY_LIVE_DEPTH,
    KEY_LIVE_RESULT,
    KEY_VERIFY_RESULT,
)
from app.ui.charts import fig_live_comparison_bars, method_color, method_label
from app.ui.components import render_glass_card, render_metric_card, render_missing_card


def render(
    cfg: dict[str, Any],
    profile: str,
    theme_name: str,
    animations_enabled: bool,
) -> None:
    """Render the interactive Live Lab simulation tab."""
    ll_cfg = cfg["dashboard"]["live_lab"]
    d_min = int(ll_cfg["depth_min"])
    d_max = int(ll_cfg["depth_max"])
    train_max = int(cfg["depth_split"]["train"]["max"])

    bp_base_res = load_baseline_params(cfg, profile)
    if not bp_base_res.ok:
        render_missing_card(cfg, bp_base_res)
        return

    bp_ml_res = load_best_params(cfg, profile)
    model_res = load_profile_model(cfg, profile)
    ml_model = model_res.data if model_res.ok else None

    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        selected_depth = st.slider(
            "Circuit depth (layers)",
            min_value=d_min,
            max_value=d_max,
            key=KEY_LIVE_DEPTH,
        )
        if selected_depth > train_max:
            st.markdown(
                f'<span class="qc-badge qc-badge-warn">'
                f"Extrapolation depth (&gt; train max {train_max})</span>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<span class="qc-badge">In-distribution training depth (&le; {train_max})</span>',
                unsafe_allow_html=True,
            )

    with c2:
        ml_label = (
            bp_ml_res.data["overall_winner"]["combo"]
            if bp_ml_res.ok
            else "Model missing"
        )
        st.caption("Active ML model")
        st.code(f"{profile}: {ml_label}")

    with c3:
        new_clicked = st.button("New circuit", width="stretch")
        run_clicked = st.button("Run", type="primary", width="stretch")

    if new_clicked:
        st.session_state[KEY_LIVE_COUNTER] = int(st.session_state.get(KEY_LIVE_COUNTER, 0)) + 1

    counter = int(st.session_state.get(KEY_LIVE_COUNTER, 0))
    st.caption(f"Circuit draw counter: #{counter} | Noise profile: `{profile}` | Target: `{cfg['target_observable']}`")

    if run_clicked:
        with st.status("Running Live Quantum Mitigation Pipeline...", expanded=True) as status_box:
            def _on_stage(stage: str, msg: str) -> None:
                status_box.write(f"[{stage.upper()}] {msg}")

            live_res = run_live_circuit(
                cfg=cfg,
                profile=profile,
                depth=int(selected_depth),
                counter=counter,
                baseline_params=bp_base_res.data,
                ml_model=ml_model,
                status_callback=_on_stage,
            )
            status_box.update(
                label=f"Completed in {live_res.timings_s['total']:.2f}s",
                state="complete",
                expanded=False,
            )

        st.session_state[KEY_LIVE_RESULT] = live_res
        toast_msg = str(ll_cfg["toast_template"]).format(elapsed=live_res.timings_s["total"])
        st.toast(toast_msg)
        if bool(ll_cfg["confetti"]):
            st.balloons()

    live_res = st.session_state.get(KEY_LIVE_RESULT)
    if live_res is not None and live_res.profile == profile:
        valid_errors = {k: v for k, v in live_res.errors.items() if np.isfinite(v)}
        winner_key = min(valid_errors, key=valid_errors.get) if valid_errors else None

        card_items = [
            ("raw_noisy", live_res.raw),
            ("ZNE", live_res.zne),
            ("CDR", live_res.cdr),
            ("ML", live_res.ml),
        ]
        cols = st.columns(len(card_items))
        for idx, (m_key, val) in enumerate(card_items):
            with cols[idx]:
                err = live_res.errors[m_key]
                runs = live_res.noisy_runs[m_key]
                err_txt = f"err={err:.5f} | {runs}x runs" if np.isfinite(err) else f"FAILED | {runs}x runs"
                val_txt = f"{val:+.5f}" if np.isfinite(val) else "NaN"
                render_metric_card(
                    cfg=cfg,
                    title=method_label(cfg, m_key),
                    value_text=val_txt,
                    sub_text=err_txt,
                    accent_color=method_color(cfg, m_key),
                    stagger_idx=idx,
                    is_winner=(m_key == winner_key),
                    animations_enabled=animations_enabled,
                )

        # Surface any baseline/ML failure reasons clearly.
        for m_key, err_msg in live_res.failures.items():
            if err_msg:
                render_glass_card(
                    cfg=cfg,
                    title=f"{method_label(cfg, m_key)} note",
                    body_text=err_msg,
                    accent_color=cfg["dashboard"]["themes"][theme_name]["warning_color"],
                    animations_enabled=False,
                )

        st.plotly_chart(
            fig_live_comparison_bars(live_res, cfg, theme_name),
            width="stretch",
        )

        summary_rows = [
            {
                "method": method_label(cfg, "ideal"),
                "value": round(live_res.ideal, 6),
                "abs_error": 0.0,
                "noisy_runs_used": 0,
            },
            {
                "method": method_label(cfg, "raw_noisy"),
                "value": round(live_res.raw, 6),
                "abs_error": round(live_res.errors["raw_noisy"], 6),
                "noisy_runs_used": live_res.noisy_runs["raw_noisy"],
            },
            {
                "method": method_label(cfg, "ZNE"),
                "value": round(live_res.zne, 6) if np.isfinite(live_res.zne) else np.nan,
                "abs_error": round(live_res.errors["ZNE"], 6) if np.isfinite(live_res.errors["ZNE"]) else np.nan,
                "noisy_runs_used": live_res.noisy_runs["ZNE"],
            },
            {
                "method": method_label(cfg, "CDR"),
                "value": round(live_res.cdr, 6) if np.isfinite(live_res.cdr) else np.nan,
                "abs_error": round(live_res.errors["CDR"], 6) if np.isfinite(live_res.errors["CDR"]) else np.nan,
                "noisy_runs_used": live_res.noisy_runs["CDR"],
            },
            {
                "method": method_label(cfg, "ML"),
                "value": round(live_res.ml, 6) if np.isfinite(live_res.ml) else np.nan,
                "abs_error": round(live_res.errors["ML"], 6) if np.isfinite(live_res.errors["ML"]) else np.nan,
                "noisy_runs_used": live_res.noisy_runs["ML"],
            },
        ]
        st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

        with st.expander("Circuit Diagram (capped for readability)", expanded=False):
            st.caption(f"Total gates in circuit: {live_res.n_1q_gates} 1Q gates, {live_res.n_cx} CX gates.")
            if live_res.circuit_image_bytes is not None:
                st.image(live_res.circuit_image_bytes, width="content")
            else:
                st.code(live_res.circuit_text_diagram)

    with st.expander("Verify against dataset (exact noisy pipeline check)", expanded=False):
        test_res = load_dataset_split(cfg, profile, "test")
        if not test_res.ok:
            render_missing_card(cfg, test_res)
        else:
            if st.button("Verify random test row", key="btn_verify_dataset"):
                df_t = test_res.data
                row_idx = int(
                    np.random.default_rng(int(cfg["project"]["seed"]) + counter).integers(0, len(df_t))
                )
                st.session_state[KEY_VERIFY_RESULT] = verify_dataset_row_consistency(
                    cfg, profile, df_t.iloc[row_idx]
                )
            vres = st.session_state.get(KEY_VERIFY_RESULT)
            if vres is not None:
                st.json(vres)

