# Quantum Error Mitigation & Error-Correction Workbenches

This repository contains two independent quantum-computing workbenches:
the original machine-learning error-mitigation pipeline described below, and a
Qiskit Aer benchmark for the quantum error-correcting codes in the supplied
paper. The QEC implementation is additive; it does not replace the original
ML/ZNE/CDR dashboard or its experiment outputs.

## QEC Paper-Style Edition

The QEC workbench compares bit- and phase-flip repetition variants with the
five-qubit perfect, Steane, and Shor codes. It runs one round of stabilizer
extraction and conditional recovery under bit-flip, phase-flip, depolarizing,
amplitude-damping, or readout noise. Results include computational-basis
logical error rate, encoded Bell-state fidelity, compiled circuit depth and
gate count, qubit overhead, Wilson intervals, and simulation runtime.

Run the interactive benchmark on Windows PowerShell:

```powershell
cd "C:\Users\Keerthana S\Documents\QUANTUM-ABL-main"
.venv\Scripts\python.exe -m streamlit run app\qec_app.py --server.port 8501
```

Open **http://localhost:8501**, select the code variants and noise settings,
then click **Run benchmark**. Turn on **Run all five configured probabilities**
to see code-comparison curves. To verify the simulator from the command line:

```powershell
.venv\Scripts\python.exe scripts\run_qec_benchmark.py --fast
```

The fast run writes `results/qec/benchmark.csv`. The full sweep uses the five
code variants, five noise channels, five probabilities (`0.001` to `0.05`),
1,024 shots per logical-error point, and 64 shots for each Bell-state
correlation:

```powershell
.venv\Scripts\python.exe scripts\run_qec_benchmark.py
```

The benchmark uses a single round of bare-ancilla correction and is not
fault-tolerant. Bell fidelity is estimated from logical XX, YY, and ZZ
correlations. It currently does not include the paper's separate Stim
cross-simulator validation.

> **Can a lightweight classical ML model trained only on shallow quantum circuits (`depth 2..8`) accurately mitigate hardware noise on deeper unseen circuits (`depth 10..20`) — using only `1x` noisy hardware run per value instead of `3x–41x` for Mitiq ZNE/CDR?**

This repository implements a complete, config-driven quantum error mitigation research pipeline and interactive studio built with **Qiskit (`2.6.3`)**, **Qiskit Aer (`0.18.4`)**, **Mitiq (`1.1.0`)**, **scikit-learn (`1.9.1`)**, **Plotly (`7.2.0`)**, and **Streamlit (`1.68.0`)**.

- Every experiment parameter, noise model, feature set, hyperparameter grid, file path, UI label, colour, and theme lives in [config/config.yaml](config/config.yaml) (validated by [src/config_loader.py](src/config_loader.py)).
- **Zero dummy or mock data:** every table, metric card, and chart comes strictly from real Qiskit Aer simulations, trained models, Mitiq ZNE/CDR runs, or live circuit execution. Missing files show a friendly `Data Unavailable` card rather than placeholders.

---

## Quick Start (Windows PowerShell)

Use `.venv\Scripts\python.exe` directly from the repository root so commands work cleanly even if PowerShell script activation (`Activate.ps1`) is restricted:

```powershell
cd "C:\Users\Keerthana S\Documents\QUANTUM-ABL-main"

# 1. Launch the Streamlit Dashboard (Frontend + Live Lab Qiskit/Mitiq/ML Backend)
.venv\Scripts\python.exe -m streamlit cache clear
.venv\Scripts\python.exe -m streamlit run app\app.py --server.port 8501
```
Open **http://localhost:8501** in your browser. Press `Ctrl+C` in the terminal to stop the server.

Run the full verification suite covering simulation, ML, Mitiq baselines, noise experiments, and dashboard checks:
```powershell
.venv\Scripts\python.exe -m pytest -v
```

---

## How the Project Works (End-to-End Flow: Prompts 1 to 5)

```text
Prompt 1 (Datasets)          Prompt 2 (ML Training)        Prompt 3 (Mitiq Baselines)
──────────────────           ──────────────────────        ──────────────────────────
Random 4-qubit circuits  ──▶ Leak-free features F1..F3 ──▶ Official Mitiq ZNE & CDR
Ideal: Statevector           Depth-holdout val (7..8)      on same noisy_expectations
Noisy: Aer DensityMatrix     Ridge / RF / HGB / MLP        pipeline & test subset
default_train (2..8)         Select winner on val only     Paired bootstrap CI & cost
default_test  (10..20)       Evaluate once on test         final_comparison.csv
         │                            │                              │
         └────────────────────────────┼──────────────────────────────┘
                                      ▼
Prompt 4 (Realistic Noise + E1..E5 Experiments)
───────────────────────────────────────────────
• Profile-scoped outputs: results/tables/<profile>/, models/<profile>/, data/processed/<profile>/
• Realistic noise: per-qubit spread, T1/T2 thermal relaxation, coherent CX ZZ rotation,
  asymmetric readout confusion, optional finite shots
• Orchestrated full pipeline (`run_pipeline.py`) + 5 diagnostic experiments (`E1..E5`)
                                      │
                                      ▼
Prompt 5 (Interactive Streamlit Dashboard)
──────────────────────────────────────────
• Config-driven dark/light theme, custom glass CSS, Three.js hero (`hero.html.j2`)
• 7 tabs: Overview, Live Lab (real-time circuit runs), Compare, Depth, Experiments, Data, About
• Schema/profile/hash checks in `app/data_access.py` (never mixes profiles)
```

### Prompt 1 (Stage 1): Quantum Circuit Simulation & Dataset Generation
- **What it builds:** Random 4-qubit parameterized circuits (`ry`, `rz`, `cx` in a linear `chain` entangler) simulated both noiselessly (`qiskit.quantum_info.Statevector`) and noisily (`qiskit_aer.AerSimulator(method="density_matrix")`).
- **Observables:** Extracts all 7 Z-type Pauli observables (`Z0`, `Z1`, `Z2`, `Z3`, `Z0Z1`, `Z1Z2`, `Z2Z3`) simultaneously from the same density-matrix diagonal, with **`Z0Z1`** as `target_observable`.
- **Disjoint depth split (generalization test):**
  - Training split: depths **`2..8`** (`400` circuits per depth = **`2,800` rows**)
  - Test split: depths **`10..20`** (`200` circuits per depth = **`2,200` rows**)
- **Key modules:** [src/circuits.py](src/circuits.py), [src/noise.py](src/noise.py), [src/observables.py](src/observables.py), [src/simulate.py](src/simulate.py), [src/dataset.py](src/dataset.py), [scripts/generate_dataset.py](scripts/generate_dataset.py), [scripts/check_dataset.py](scripts/check_dataset.py), [tests/test_smoke.py](tests/test_smoke.py).

### Prompt 2 (Stage 2): Leak-Free ML Error Mitigation
- **Feature sets (`src/features.py`):** Never reads `ideal_*` columns at inference time:
  - `F1`: `[noisy_target, depth]`
  - `F2`: `[noisy_target, depth, n_cx, n_1q_gates]`
  - `F3`: all 7 `noisy_*` observables (`Z0..Z3`, `Z0Z1..Z2Z3`) + `[depth, n_cx, n_1q_gates]`
- **Target formulations:** `direct` (predict `ideal_target`) vs `residual` (predict `ideal_target - noisy_target`), clipped to `[-1.0, 1.0]`.
- **Strict validation protocol (`src/validation.py`):** Models (`ridge`, `random_forest`, `hist_gb`, `mlp`) are tuned and selected strictly on the deepest `2` training depths (**depths `7..8`** holdout validation) without ever opening `*_test.csv`. Random `5`-fold GroupKFold CV is logged as a secondary metric only.
- **Evaluation (`scripts/evaluate_models.py`):** Evaluates the pre-selected models once on depths `10..20`, checks serialized reload identity (`np.allclose`), and computes paired bootstrap `95%` confidence intervals (`1,000` resamples).
- **Winner chosen for both `default` and `realistic`:** **`ridge|F3|direct`** (`alpha = 9.8777`).
- **Key modules:** [src/features.py](src/features.py), [src/models.py](src/models.py), [src/validation.py](src/validation.py), [src/metrics.py](src/metrics.py), [src/plotting.py](src/plotting.py), [scripts/train_models.py](scripts/train_models.py), [scripts/evaluate_models.py](scripts/evaluate_models.py), [tests/test_ml.py](tests/test_ml.py).

### Prompt 3 (Stage 3): Official Mitiq ZNE & CDR Baselines + Fair Comparison
- **Unified measurement pipeline (`src/executors.py`):** Mitiq circuits (decoded from OpenQASM 3 via `qiskit-qasm3-import`) run through `CountingExecutor` wrapping the exact same `noisy_expectations(...)` path used to generate datasets, counting every hardware call.
- **Baselines benchmarked on the identical `550`-circuit test subset (`50` per depth across `10..20`):**
  - `raw_noisy` (`1x` noisy run)
  - `global_rescale` (`1x` noisy run, scalar factor fitted on train)
  - `depth_rescale` (`1x` noisy run, exponential depth-decay factor fitted on train — added in Stage 4)
  - `ZNE` (Mitiq global folding + Richardson extrapolation on `[1, 3, 5]`, **`3x` noisy runs/value**)
  - `CDR` (Mitiq near-Clifford data regression with `40` training circuits & `fraction_non_clifford=0.5`, **`41x` noisy runs/value** + `40` classical ideal sims)
  - `ML` (`ridge|F3|direct`, **`1x` noisy run/value** because all features are Z-type observables measured simultaneously)
- **Key modules:** [src/executors.py](src/executors.py), [src/zne_baseline.py](src/zne_baseline.py), [src/cdr_baseline.py](src/cdr_baseline.py), [src/baseline_utils.py](src/baseline_utils.py), [scripts/mitiq_smoke_test.py](scripts/mitiq_smoke_test.py), [scripts/tune_baselines.py](scripts/tune_baselines.py), [scripts/run_baselines.py](scripts/run_baselines.py), [scripts/compare_methods.py](scripts/compare_methods.py), [tests/test_baselines.py](tests/test_baselines.py).

### Prompt 4 (Stage 4): Realistic Noise Model, Profile Isolation & Experiments E1–E5
- **Profile-scoped paths (`profile_paths(cfg, profile)` in [src/utils.py](src/utils.py)):** Every profile stores its own outputs cleanly under `models/<profile>/`, `data/processed/<profile>/`, `results/tables/<profile>/`, and `results/figures/<profile>/` (raw splits remain in `data/raw/<profile>_*.csv`) so profiles never overwrite each other.
- **Noise profiles in [config/config.yaml](config/config.yaml):**
  - `default` (`p1=0.001`, `p2=0.01`)
  - `low` (`p1=0.0005`, `p2=0.005`) and `high` (`p1=0.002`, `p2=0.02`)
  - `realistic`: `p1=0.0005`, `p2=0.008`, `per_qubit_spread=0.3`, thermal relaxation (`T1=100 us`, `T2=80 us`, `1Q=50 ns`, `2Q=300 ns`), coherent `CX` ZZ over-rotation (`0.03 rad` via `RZZGate`), asymmetric readout error (`p01=0.02`, `p10=0.04`, `spread=0.3`), exact probabilities (`shots: null`).
  - `default_shots100`, `default_shots1000`, `default_shots10000` (multinomial shot noise seeded deterministically per circuit).
- **Orchestrator & Experiments:** [scripts/run_pipeline.py](scripts/run_pipeline.py) runs all 6 stages end-to-end with stage timings and `--skip-existing` resume support; [scripts/run_experiments.py](scripts/run_experiments.py) runs **E1–E5** using fixed pre-test hyperparameters from `best_params.json`:
  - **E1 Noise realism:** Compares `default` vs `realistic` across all 6 methods.
  - **E2 Training size:** Refits on train fractions `[0.05, 0.1, 0.2, 0.4, 0.7, 1.0]` (`5` repeats, depth-stratified) vs test baselines.
  - **E3 Depth limit:** Trains only on depths `2..k` (`k` in `[4, 5, 6, 8]`) and tracks breaking depths vs `raw` and `ZNE`.
  - **E4 Noise mismatch:** Evaluates the `default`-trained model on `low`, `default`, `high`, and `realistic` test splits (`allow_profile_mismatch=True`, used nowhere else) alongside retrained target models.
  - **E5 Finite shots:** Evaluates exact-trained ML on `100`, `1,000`, and `10,000` shots vs the theoretical shot-noise RMSE floor $\sqrt{(1 - v^2)/\text{shots}}$.
- **Tests:** [tests/test_stage4.py](tests/test_stage4.py) (`10` tests).
  - Generated Stage-4 figures in `results/figures/`: `exp_E1_noise_realism.html`, `exp_E2_learning_curves.html`, `exp_E3_depth_limit.html`, `exp_E4_noise_mismatch_heatmap.html`, and `exp_E5_finite_shots.html`.

### Prompt 5 (Stage 5): Interactive Streamlit Dashboard
- **Entry & State:** [app/app.py](app/app.py) sets sidebar **Noise Profile** (`default` / `realistic`), **Theme** (`dark` / `light`), and **Animations** toggle; [app/state.py](app/state.py) resets profile-dependent state cleanly when switching profiles.
- **Data Access Layer ([app/data_access.py](app/data_access.py)):** Only module allowed to touch disk; validates schema, profile consistency, bounds, and SHA hashes (`system_status()`), strictly disabling `allow_profile_mismatch`.
- **Theme, Hero & Charts ([app/ui/](app/ui/)):** Config-generated CSS templates ([theme.py](app/ui/theme.py)), interactive WebGL Three.js qubit-orb hero ([hero.html.j2](app/ui/hero.html.j2), rendered via `st.iframe` with CSS fallback if WebGL/CDN fails), glass KPI cards & per-tab exception isolation ([components.py](app/ui/components.py)), and Plotly builders ([charts.py](app/ui/charts.py)) sharing one config colour map.
- **7 Interactive Tabs ([app/tabs/](app/tabs/)):**
  1. **Overview:** Three.js hero + 4 KPI cards (`raw_noisy`, `ZNE`, `CDR`, `ML`) + depth-animated noisy-vs-ideal scatter plot.
  2. **Live Lab ([engine.py](app/live/engine.py)):** Pick any circuit depth (`2..20`), generate new circuits, and run Ideal, Raw, ZNE, CDR, and ML live with gate diagrams, execution-cost comparison, and **Verify against dataset** (proving live vs CSV agreement within `1e-9`).
  3. **Compare:** MAE bar chart with `95%` bootstrap CIs, hardware execution-cost chart, paired CI table, and CSV download.
  4. **Depth:** Animated MAE-vs-depth curves, train/test extrapolation gap (`8 -> 10`), and breaking-depth indicator.
  5. **Experiments:** Interactive sub-tabs **E1–E5** (grouped bars, learning curves, 3D surface, depth-limit lines, noise-mismatch heatmap, finite-shots curve) plus auto-generated findings.
  6. **Data:** Filterable train/test dataset preview (hiding `circuit_qasm`), histogram, rotatable 3D scatter plot (`ideal_target`, `noisy_target`, `depth`), and filtered CSV export.
  7. **About:** Plain-language overview, glossary, honest assumptions, AI-use statement, citations, and live **System check** table.
- **Tests:** [tests/test_dashboard.py](tests/test_dashboard.py).

---

## Verified Benchmark Results (Full Config, 550-Circuit Test Subset)

### `default` Profile (`p1=0.001`, `p2=0.01`, exact)
| Method | Test MAE | 95% Bootstrap CI | Improvement vs Raw | Noisy Runs / Value |
| --- | ---: | --- | ---: | ---: |
| `raw_noisy` | `0.07207` | `[0.06731, 0.07675]` | `0.00%` | `1.0` |
| `global_rescale` | `0.05894` | `[0.05519, 0.06304]` | `18.21%` | `1.0` |
| `ZNE` | `0.02043` | `[0.01890, 0.02215]` | `71.65%` | `3.0` |
| `depth_rescale` | `0.01375` | `[0.01279, 0.01475]` | `80.93%` | `1.0` |
| **`ML` (`ridge\|F3\|direct`)** | **`0.01162`** | `[0.01076, 0.01248]` | **`83.87%`** | **`1.0`** |
| `CDR` | `0.00743` | `[0.00696, 0.00789]` | `89.69%` | `41.0` (+`40` ideal sims) |

### `realistic` Profile (Spread + $T_1/T_2$ + Coherent ZZ + Readout)
| Method | Test MAE | 95% Bootstrap CI | Improvement vs Raw | Noisy Runs / Value |
| --- | ---: | --- | ---: | ---: |
| `raw_noisy` | `0.09631` | `[0.09028, 0.10230]` | `0.00%` | `1.0` |
| `global_rescale` | `0.07298` | `[0.06862, 0.07796]` | `24.22%` | `1.0` |
| `ZNE` | `0.04996` | `[0.04659, 0.05326]` | `48.13%` | `3.0` |
| `depth_rescale` | `0.03775` | `[0.03524, 0.04064]` | `60.80%` | `1.0` |
| **`ML` (`ridge\|F3\|direct`)** | **`0.03188`** | `[0.02985, 0.03401]` | **`66.90%`** | **`1.0`** |
| `CDR` | `0.03058` | `[0.02868, 0.03228]` | `68.24%` | `41.0` (+`40` ideal sims) |

**Key Experiment Takeaways (`E1`–`E5`):**
- **E1 (Noise realism):** Under realistic noise, `ZNE` loses accuracy faster (`48.13%` vs `71.65%`), while `1x`-cost `ML` (`0.03188`) stays within `0.00130` MAE of `41x`-cost `CDR` (`0.03058`; paired CI crosses `0`) and beats `depth_rescale` (`0.03775`) by `15.55%` relative MAE.
- **E2 (Sample efficiency):** With just `10%` of training data (`280` circuits on `default`) or `5%` (`140` circuits on `realistic`), ML already outperforms both `raw_noisy` and `ZNE`.
- **E3 (Depth extrapolation):** ML trained on `2..8` stays better than `raw_noisy` across all test depths (`10..20`, breaking depth `= none`).
- **E4 (Noise drift sensitivity):** Applying the `default`-trained model to mismatched noise (`low`: `0.03975`, `high`: `0.07841`, `realistic`: `0.05015`) degrades substantially compared to retraining on the target noise (`0.00321`, `0.03568`, `0.03177`).
- **E5 (Finite shots):** At `100` shots, the theoretical shot-noise floor is `0.09885` and `ML` (`0.12280`) amplifies variance worse than `raw_noisy` (`0.10818`); at `1,000` shots (`floor=0.03126`) and `10,000` shots (`floor=0.00988`), `ML` recovers (`0.04067` and `0.01674`) vs `raw_noisy` (`0.07721` and `0.07266`).

---

## Folder Structure

```text
QC_PROJECT/
├── .streamlit/config.toml        # Base Streamlit theme & headless config
├── config/config.yaml            # Single source of truth for all stages & UI
├── requirements.txt              # Pinned packages for .venv
├── README.md
├── app/
│   ├── app.py                    # Streamlit entry point & sidebar controls
│   ├── data_access.py            # Schema/profile/hash-validated disk loader
│   ├── state.py                  # Centralized session_state keys
│   ├── live/engine.py            # Real-time Qiskit + Mitiq + ML Live Lab engine
│   ├── ui/
│   │   ├── theme.py              # Config-driven CSS generator (dark & light)
│   │   ├── hero.html.j2          # Three.js interactive qubit-orb banner
│   │   ├── components.py         # KPI cards, glass cards, tab guard
│   │   └── charts.py             # Config-coloured Plotly chart builders
│   └── tabs/                     # overview, live_lab, compare, depth,
│                                 # experiments, data_explorer, about
├── src/                          # Core simulation, ML & Mitiq modules
│   ├── config_loader.py, utils.py, circuits.py, noise.py, observables.py,
│   │   simulate.py, dataset.py, features.py, models.py, validation.py,
│   │   metrics.py, plotting.py, executors.py, baseline_utils.py,
│   │   zne_baseline.py, cdr_baseline.py
├── scripts/                      # CLI entry points
│   ├── generate_dataset.py, check_dataset.py, train_models.py,
│   │   evaluate_models.py, mitiq_smoke_test.py, tune_baselines.py,
│   │   run_baselines.py, compare_methods.py, run_pipeline.py,
│   │   run_experiments.py
├── tests/                        # 45 pytest tests across 5 test files
│   ├── test_smoke.py             # Stage 1 dataset & simulator checks (6 tests)
│   ├── test_ml.py                # Stage 2 leak-free ML & validation checks (10 tests)
│   ├── test_baselines.py         # Stage 3 Mitiq ZNE/CDR & executor checks (9 tests)
│   ├── test_stage4.py            # Stage 4 realistic noise, E1-E5 & profile checks (10 tests)
│   └── test_dashboard.py         # Stage 5 UI, data_access, Live Lab & static scans (10 tests)
├── data/
│   ├── raw/                      # <profile>_train.csv, <profile>_test.csv, *_meta.json
│   └── processed/<profile>/      # Baseline 550-circuit subset & ZNE/CDR predictions
├── models/<profile>/             # Serialized best_model.pkl + per-seed models
├── results/
│   ├── tables/                   # experiments_summary.json + per-profile CSVs/JSONs
│   │                             # (best_params.json, baseline_params.json, final_*.csv, exp_E1..E5_*.csv)
│   └── figures/                  # Per-profile HTML figures, E1-E5 HTML plots & dashboard screenshots
├── notebooks/                    # Reserved for exploratory Jupyter notebooks (currently empty)
└── report/                       # Reserved for final project writeup / PDF (currently empty)
```

---

## Full Command Reference (Windows PowerShell)

### Setup Virtual Environment (One-Time)
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Run Backend Pipelines & Individual Stages
```powershell
# Full end-to-end pipeline for a profile (dataset -> train -> eval -> tune -> baselines -> compare)
.venv\Scripts\python.exe scripts/run_pipeline.py --config config/config.yaml --profile default
.venv\Scripts\python.exe scripts/run_pipeline.py --config config/config.yaml --profile realistic

# Resume cleanly without recomputing stages whose outputs already exist
.venv\Scripts\python.exe scripts/run_pipeline.py --config config/config.yaml --profile default --skip-existing

# Optional fast smoke mode (uses reduced ml.fast / baselines.fast / experiments.fast grids; for tests only)
.venv\Scripts\python.exe scripts/run_pipeline.py --config config/config.yaml --profile default --fast
.venv\Scripts\python.exe scripts/run_experiments.py --config config/config.yaml --only E1 E2 E3 E4 E5 --fast

# Run Stage-4 Experiments E1-E5
.venv\Scripts\python.exe scripts/run_experiments.py --config config/config.yaml --only E1 E2 E3 E4 E5

# Run individual stages manually
.venv\Scripts\python.exe scripts/generate_dataset.py --config config/config.yaml --profile default --splits train test
.venv\Scripts\python.exe scripts/check_dataset.py --config config/config.yaml --profile default
.venv\Scripts\python.exe scripts/train_models.py --config config/config.yaml --profile default
.venv\Scripts\python.exe scripts/evaluate_models.py --config config/config.yaml --profile default
.venv\Scripts\python.exe scripts/mitiq_smoke_test.py --config config/config.yaml --profile default
.venv\Scripts\python.exe scripts/tune_baselines.py --config config/config.yaml --profile default
.venv\Scripts\python.exe scripts/run_baselines.py --config config/config.yaml --profile default
.venv\Scripts\python.exe scripts/compare_methods.py --config config/config.yaml --profile default
```

### Run Dashboard & Tests
```powershell
# Launch Streamlit dashboard (use --server.port 8502 if 8501 is in use)
.venv\Scripts\python.exe -m streamlit run app/app.py --server.port 8501

# Run full pytest suite (45 tests)
.venv\Scripts\python.exe -m pytest -v
```

### Wipe Everything & Rebuild from Zero (Optional)
```powershell
Remove-Item -Recurse -Force data\raw\*, data\processed\*, models\*, results\tables\*, results\figures\* -ErrorAction SilentlyContinue
.venv\Scripts\python.exe scripts/run_pipeline.py --config config/config.yaml --profile default
.venv\Scripts\python.exe scripts/run_pipeline.py --config config/config.yaml --profile realistic
.venv\Scripts\python.exe scripts/run_experiments.py --config config/config.yaml --only E1 E2 E3 E4 E5
```

---

## Troubleshooting Notes
- **`ModuleNotFoundError: No module named 'streamlit'` / `qiskit`:** Always run commands via `.venv\Scripts\python.exe` rather than global `python`, especially if PowerShell blocks `.\.venv\Scripts\Activate.ps1`.
- **Port `8501` already in use:** Run on another port with `.venv\Scripts\python.exe -m streamlit run app/app.py --server.port 8502`.
- **`check_dataset.py` on `default_shots100` / `1000` / `10000`:** Expect `FileNotFoundError` because Experiment E5 generates only `*_test.csv` splits for finite-shot profiles, whereas [scripts/check_dataset.py](scripts/check_dataset.py) validates paired `train` + `test` splits (`default`, `realistic`, `low`, `high`).
