"""Streamlit workbench for the QEC benchmark described in the supplied paper."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) in sys.path:
    sys.path.remove(str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from src.qec_benchmark import NOISE_CHANNELS, run_configuration
from src.qec_codes import QEC_CODES

PROBABILITIES = [0.001, 0.005, 0.01, 0.02, 0.05]
CODE_COLORS = {
    "Five-qubit perfect": "#1f77b4",
    "Repetition (bit-flip)": "#ff7f0e",
    "Repetition (phase-flip)": "#2ca02c",
    "Shor [[9,1,3]]": "#d62728",
    "Steane [[7,1,3]]": "#9467bd",
}
CODE_ORDER = list(CODE_COLORS)


def main() -> None:
    st.set_page_config(
        page_title="Quantum Error-Correction Benchmark",
        page_icon="⚛️",
        layout="wide",
    )
    st.title("Small Quantum Error-Correcting Codes")
    st.caption(
        "Circuit-level Qiskit Aer comparison of repetition, five-qubit, Steane, and Shor codes."
    )
    st.info(
        "This is a runnable benchmark implementation inspired by the supplied paper. "
        "Results are generated live; they are not copied from the paper."
    )

    with st.form("qec_benchmark_form"):
        selected_codes = st.multiselect(
            "Code variants",
            options=[code.key for code in QEC_CODES],
            default=[code.key for code in QEC_CODES],
            format_func=lambda key: next(code.name for code in QEC_CODES if code.key == key),
        )
        controls = st.columns(3)
        with controls[0]:
            channel = st.selectbox(
                "Noise model",
                options=NOISE_CHANNELS,
                index=NOISE_CHANNELS.index("depolarizing"),
            )
        with controls[1]:
            probability = st.select_slider(
                "Physical noise probability",
                options=PROBABILITIES,
                value=0.01,
                format_func=lambda value: f"{value:g}",
            )
        with controls[2]:
            shots = st.select_slider(
                "LER shots (Bell fidelity uses 64)",
                options=[64, 128, 256, 512, 1024],
                value=1024,
            )
        sweep_probabilities = st.checkbox(
            "Run all five configured probabilities",
            value=True,
        )
        submitted = st.form_submit_button("Run benchmark", type="primary")

    if submitted:
        if not selected_codes:
            st.error("Select at least one code variant.")
        else:
            rows = []
            probabilities = PROBABILITIES if sweep_probabilities else [probability]
            total_runs = len(selected_codes) * len(probabilities)
            progress = st.progress(0.0, text="Preparing simulations…")
            for index, (code_key, run_probability) in enumerate(
                (code_key, run_probability)
                for code_key in selected_codes
                for run_probability in probabilities
            ):
                code = next(code for code in QEC_CODES if code.key == code_key)
                rows.append(
                    run_configuration(
                        code=code,
                        channel=channel,
                        probability=float(run_probability),
                        shots=int(shots),
                        fidelity_shots=64,
                        seed=42 + index + int(run_probability * 1_000_000),
                    )
                )
                progress.progress(
                    (index + 1) / total_runs,
                    text=f"Completed {code.name} at p={run_probability:g}",
                )
            progress.empty()
            st.session_state["qec_benchmark_results"] = pd.DataFrame(rows)

    results = st.session_state.get("qec_benchmark_results")
    if isinstance(results, pd.DataFrame) and not results.empty:
        st.subheader("Benchmark results")
        best_row = results.sort_values("logical_error_rate").iloc[0]
        metrics = st.columns(4)
        metrics[0].metric("Lowest logical error rate", f"{best_row['logical_error_rate']:.4f}")
        metrics[1].metric("Best Bell-state fidelity", f"{results['bell_fidelity'].max():.4f}")
        metrics[2].metric("Configurations", str(len(results)))
        metrics[3].metric(
            "LER / Bell shots",
            f"{int(results['shots'].iloc[0])} / {int(results['fidelity_shots'].iloc[0])}",
        )

        plots = st.columns(1)
        with plots[0]:
            if results["probability"].nunique() > 1:
                log_results = results.loc[results["logical_error_rate"] > 0].copy()
                log_results["ler_ci_plus"] = (
                    log_results["ler_ci_high"] - log_results["logical_error_rate"]
                )
                log_results["ler_ci_minus"] = (
                    log_results["logical_error_rate"] - log_results["ler_ci_low"]
                )
                ler_figure = px.line(
                    log_results,
                    x="probability",
                    y="logical_error_rate",
                    error_y="ler_ci_plus",
                    error_y_minus="ler_ci_minus",
                    color="code_name",
                    markers=True,
                    category_orders={"code_name": CODE_ORDER},
                    color_discrete_map=CODE_COLORS,
                    title=(
                        "Logical Error Rate vs. Physical Noise Probability "
                        f"({channel.replace('_', ' ')})"
                    ),
                    labels={
                        "probability": "Physical noise probability",
                        "logical_error_rate": "Logical error rate",
                        "code_name": "Code",
                    },
                )
                ler_figure.add_trace(
                    go.Scatter(
                        x=[min(PROBABILITIES), max(PROBABILITIES)],
                        y=[min(PROBABILITIES), max(PROBABILITIES)],
                        mode="lines",
                        name="Break-even (LER = p)",
                        line={"color": "#808080", "dash": "dash"},
                    )
                )
                ler_figure.update_xaxes(
                    type="log",
                    title="Physical Noise Probability (p)",
                    tickmode="array",
                    tickvals=PROBABILITIES,
                    ticktext=[f"{value:g}" for value in PROBABILITIES],
                )
                ler_figure.update_yaxes(type="log", title="Logical Error Rate (LER)")
            else:
                ler_figure = px.bar(
                    results,
                    x="code_name",
                    y="logical_error_rate",
                    error_y="ler_standard_error",
                    color="code_name",
                    title="Logical error rate (|0⟩ input)",
                    category_orders={"code_name": CODE_ORDER},
                    color_discrete_map=CODE_COLORS,
                    labels={
                        "code_name": "Code",
                        "logical_error_rate": "Logical error rate",
                    },
                )
                ler_figure.update_layout(showlegend=False)
            ler_figure.update_layout(height=500)
            st.plotly_chart(ler_figure, width="stretch")
        with plots[0]:
            if results["probability"].nunique() > 1:
                fidelity_figure = px.line(
                    results,
                    x="probability",
                    y="bell_fidelity",
                    error_y="fidelity_standard_error",
                    color="code_name",
                    markers=True,
                    title="Logical State Preservation Fidelity",
                    category_orders={"code_name": CODE_ORDER},
                    color_discrete_map=CODE_COLORS,
                    labels={
                        "probability": "Physical noise probability",
                        "code_name": "Code",
                        "bell_fidelity": "Fidelity",
                    },
                )
                fidelity_figure.update_xaxes(
                    type="log",
                    title="Physical Noise Probability (p)",
                    tickmode="array",
                    tickvals=PROBABILITIES,
                    ticktext=[f"{value:g}" for value in PROBABILITIES],
                )
            else:
                fidelity_figure = px.bar(
                    results,
                    x="code_name",
                    y="bell_fidelity",
                    error_y="fidelity_standard_error",
                    color="code_name",
                    title="Encoded Bell-state fidelity",
                    category_orders={"code_name": CODE_ORDER},
                    color_discrete_map=CODE_COLORS,
                    labels={"code_name": "Code", "bell_fidelity": "Fidelity"},
                )
                fidelity_figure.update_layout(showlegend=False)
            fidelity_figure.update_layout(yaxis_range=[0, 1])
            fidelity_figure.update_yaxes(title="Entangled-Reference Logical Fidelity (F)")
            fidelity_figure.update_layout(height=500)
            st.plotly_chart(fidelity_figure, width="stretch")
        if results["probability"].nunique() > 1 and (results["logical_error_rate"] == 0).any():
            st.caption(
                "Zero observed logical errors are omitted from the logarithmic plot; "
                "their measured values and Wilson intervals remain in the table."
            )

        st.dataframe(
            results[
                [
                    "code_name",
                    "noise",
                    "probability",
                    "data_qubits",
                    "ancillas",
                    "total_qubits",
                    "depth",
                    "gates",
                    "fidelity_shots",
                    "logical_error_rate",
                    "ler_ci_low",
                    "ler_ci_high",
                    "bell_fidelity",
                    "runtime_seconds",
                ]
            ],
            hide_index=True,
            width="stretch",
        )
        st.download_button(
            "Download results as CSV",
            data=results.to_csv(index=False).encode("utf-8"),
            file_name="qec_benchmark.csv",
            mime="text/csv",
        )

    with st.expander("Code configurations and interpretation"):
        st.markdown(
            "- Repetition bit/phase variants protect against one Pauli error type only.\n"
            "- Five-qubit, Steane, and Shor use single-round stabilizer extraction and "
            "minimum-weight single-qubit recovery.\n"
            "- Logical error rate is measured for an encoded |0⟩ input; Bell fidelity "
            "complements it by checking X, Y, and Z correlations (64 shots per basis).\n"
            "- Reported circuit resources come from the transpiled correction circuit. "
            "The Bell-fidelity circuit adds one reference qubit.\n"
            "- Single-round bare-ancilla correction is not fault-tolerant. Sampling "
            "uncertainty and gate-error propagation must be considered when comparing codes."
        )


if __name__ == "__main__":
    main()
