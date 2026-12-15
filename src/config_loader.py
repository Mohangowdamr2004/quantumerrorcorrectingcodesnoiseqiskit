"""Configuration loading and strict validation for QC_PROJECT.

Why this module exists:
Quantum experiments have many interdependent settings (qubit count, observable
names, depth ranges, noise rates, and seeds). Validating them once at startup
prevents silent bugs such as measuring qubit 5 on a 4-qubit circuit or building
a dataset whose target observable is missing from the simulated observables.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

# Matches terms like "Z0", "Z0Z1", "X2Y3" so we can verify every qubit index
# against circuit.n_qubits before running any expensive quantum simulations.
_PAULI_TERM_PATTERN = re.compile(r"([IXYZ])(\d+)")


def _require_keys(mapping: dict[str, Any], keys: list[str], context: str) -> None:
    """Ensure all expected keys exist in a configuration mapping."""
    for key in keys:
        if key not in mapping:
            raise ValueError(f"Missing required config key '{key}' in {context}.")


def validate_observable_spec(obs_str: str, n_qubits: int) -> None:
    """Validate an observable label such as 'Z0' or 'Z0Z1' against n_qubits.

    Why: If an observable mentions a qubit index >= n_qubits, Qiskit would either
    fail later mid-simulation or apply the Pauli to the wrong wire.
    """
    if not isinstance(obs_str, str) or not obs_str.strip():
        raise ValueError(f"Observable must be a non-empty string, got {obs_str!r}.")

    matches = list(_PAULI_TERM_PATTERN.finditer(obs_str))
    reconstructed = "".join(m.group(0) for m in matches)
    if not matches or reconstructed != obs_str:
        raise ValueError(
            f"Invalid observable format {obs_str!r}. Expected concatenated Pauli+qubit "
            "terms like 'Z0' or 'Z0Z1'."
        )

    seen_qubits: set[int] = set()
    for match in matches:
        qubit_idx = int(match.group(2))
        if qubit_idx < 0 or qubit_idx >= n_qubits:
            raise ValueError(
                f"Observable {obs_str!r} references qubit {qubit_idx}, which is out of "
                f"bounds for n_qubits={n_qubits} (valid indices: 0..{n_qubits - 1})."
            )
        if qubit_idx in seen_qubits:
            raise ValueError(
                f"Observable {obs_str!r} specifies qubit {qubit_idx} more than once."
            )
        seen_qubits.add(qubit_idx)


_VALID_FEATURE_SETS = {"F1", "F2", "F3"}
_VALID_TARGET_FORMS = {"direct", "residual"}
_VALID_MODELS = {"ridge", "random_forest", "hist_gb", "mlp"}
_VALID_BASELINE_METHODS = {"zne", "cdr"}
_VALID_ZNE_FOLDS = {"global"}
_EXTRAPOLATOR_MIN_POINTS = {
    "linear": 2,
    "richardson": 2,
    "exponential": 3,
    "poly2": 3,
}
_VALID_CDR_FITS = {"linear"}


def _validate_ml_config(ml_cfg: Any, n_train_depths: int) -> None:
    """Validate the 'ml' configuration section and cross-field constraints.

    Why: Catching typos in model names, invalid search bounds, or a holdout
    window larger than the training depth range prevents silent failures during
    multi-minute hyperparameter searches.
    """
    if not isinstance(ml_cfg, dict):
        raise ValueError("ml section must be a mapping/dictionary.")

    _require_keys(
        ml_cfg,
        [
            "clip",
            "feature_sets",
            "target_forms",
            "models",
            "validation",
            "search",
            "seeds",
            "bootstrap",
            "learning_curve_fractions",
            "error_buckets",
            "fast",
        ],
        "ml",
    )

    # Clip bounds
    clip = ml_cfg["clip"]
    if (
        not isinstance(clip, list)
        or len(clip) != 2
        or not all(isinstance(v, (int, float)) for v in clip)
        or float(clip[0]) >= float(clip[1])
    ):
        raise ValueError(f"ml.clip must be [low, high] with low < high, got {clip!r}.")

    # Feature sets, target forms, and model families
    feature_sets = ml_cfg["feature_sets"]
    if not isinstance(feature_sets, list) or not feature_sets:
        raise ValueError("ml.feature_sets must be a non-empty list.")
    unknown_fs = set(feature_sets) - _VALID_FEATURE_SETS
    if unknown_fs:
        raise ValueError(
            f"Unknown feature_sets {sorted(unknown_fs)}; allowed: {sorted(_VALID_FEATURE_SETS)}."
        )

    target_forms = ml_cfg["target_forms"]
    if not isinstance(target_forms, list) or not target_forms:
        raise ValueError("ml.target_forms must be a non-empty list.")
    unknown_tf = set(target_forms) - _VALID_TARGET_FORMS
    if unknown_tf:
        raise ValueError(
            f"Unknown target_forms {sorted(unknown_tf)}; allowed: {sorted(_VALID_TARGET_FORMS)}."
        )

    models = ml_cfg["models"]
    if not isinstance(models, list) or not models:
        raise ValueError("ml.models must be a non-empty list.")
    unknown_models = set(models) - _VALID_MODELS
    if unknown_models:
        raise ValueError(
            f"Unknown model name(s) {sorted(unknown_models)}; allowed: {sorted(_VALID_MODELS)}."
        )

    # Validation settings
    val_cfg = ml_cfg["validation"]
    if not isinstance(val_cfg, dict):
        raise ValueError("ml.validation must be a mapping.")
    _require_keys(val_cfg, ["holdout_top_depths", "cv_folds"], "ml.validation")
    holdout = val_cfg["holdout_top_depths"]
    if not isinstance(holdout, int) or holdout <= 0 or holdout >= n_train_depths:
        raise ValueError(
            f"ml.validation.holdout_top_depths must be in [1, {n_train_depths - 1}] "
            f"(must be < number of train depths={n_train_depths}), got {holdout!r}."
        )
    cv_folds = val_cfg["cv_folds"]
    if not isinstance(cv_folds, int) or cv_folds < 2:
        raise ValueError(f"ml.validation.cv_folds must be >= 2, got {cv_folds!r}.")

    # Hyperparameter search settings
    search_cfg = ml_cfg["search"]
    if not isinstance(search_cfg, dict):
        raise ValueError("ml.search must be a mapping.")
    _require_keys(search_cfg, ["n_iter"] + list(models), "ml.search")
    if not isinstance(search_cfg["n_iter"], int) or search_cfg["n_iter"] <= 0:
        raise ValueError(f"ml.search.n_iter must be > 0, got {search_cfg['n_iter']!r}.")

    for model_name in models:
        model_search = search_cfg[model_name]
        if not isinstance(model_search, dict) or not model_search:
            raise ValueError(f"ml.search.{model_name} must be a non-empty mapping.")
        for param_name, spec in model_search.items():
            if isinstance(spec, dict):
                if "log_uniform" not in spec:
                    raise ValueError(
                        f"ml.search.{model_name}.{param_name} dict must use 'log_uniform'."
                    )
                bounds = spec["log_uniform"]
                if (
                    not isinstance(bounds, list)
                    or len(bounds) != 2
                    or not all(isinstance(b, (int, float)) for b in bounds)
                    or float(bounds[0]) <= 0.0
                    or float(bounds[0]) >= float(bounds[1])
                ):
                    raise ValueError(
                        f"ml.search.{model_name}.{param_name}.log_uniform must be "
                        f"[low, high] with 0 < low < high, got {bounds!r}."
                    )
            elif isinstance(spec, list):
                if not spec:
                    raise ValueError(
                        f"ml.search.{model_name}.{param_name} list cannot be empty."
                    )
            else:
                raise ValueError(
                    f"ml.search.{model_name}.{param_name} must be a list or log_uniform dict."
                )

    # Seeds
    seeds = ml_cfg["seeds"]
    if not isinstance(seeds, list) or not seeds or not all(isinstance(s, int) for s in seeds):
        raise ValueError(f"ml.seeds must be a non-empty list of integers, got {seeds!r}.")

    # Bootstrap settings
    boot_cfg = ml_cfg["bootstrap"]
    if not isinstance(boot_cfg, dict):
        raise ValueError("ml.bootstrap must be a mapping.")
    _require_keys(boot_cfg, ["n_resamples", "ci"], "ml.bootstrap")
    if not isinstance(boot_cfg["n_resamples"], int) or boot_cfg["n_resamples"] <= 0:
        raise ValueError("ml.bootstrap.n_resamples must be a positive integer.")
    ci = boot_cfg["ci"]
    if not isinstance(ci, (int, float)) or not (0.0 < float(ci) < 1.0):
        raise ValueError(f"ml.bootstrap.ci must be in (0, 1), got {ci!r}.")

    # Learning curve fractions
    fracs = ml_cfg["learning_curve_fractions"]
    if (
        not isinstance(fracs, list)
        or not fracs
        or not all(isinstance(f, (int, float)) and 0.0 < float(f) <= 1.0 for f in fracs)
    ):
        raise ValueError(
            f"ml.learning_curve_fractions must be a non-empty list of floats in (0, 1], got {fracs!r}."
        )

    # Error buckets
    buckets = ml_cfg["error_buckets"]
    if (
        not isinstance(buckets, list)
        or len(buckets) < 2
        or not all(isinstance(b, (int, float)) for b in buckets)
        or any(float(buckets[i]) >= float(buckets[i + 1]) for i in range(len(buckets) - 1))
    ):
        raise ValueError(
            f"ml.error_buckets must be a strictly increasing list of >=2 bounds, got {buckets!r}."
        )

    # Fast mode settings
    fast_cfg = ml_cfg["fast"]
    if not isinstance(fast_cfg, dict):
        raise ValueError("ml.fast must be a mapping.")
    _require_keys(fast_cfg, ["n_iter", "seeds", "bootstrap_resamples"], "ml.fast")
    if not isinstance(fast_cfg["n_iter"], int) or fast_cfg["n_iter"] <= 0:
        raise ValueError("ml.fast.n_iter must be a positive integer.")
    if (
        not isinstance(fast_cfg["seeds"], list)
        or not fast_cfg["seeds"]
        or not all(isinstance(s, int) for s in fast_cfg["seeds"])
    ):
        raise ValueError("ml.fast.seeds must be a non-empty list of integers.")
    if (
        not isinstance(fast_cfg["bootstrap_resamples"], int)
        or fast_cfg["bootstrap_resamples"] <= 0
    ):
        raise ValueError("ml.fast.bootstrap_resamples must be a positive integer.")


def _validate_zne_sets_and_extrapolators(
    scale_factor_sets: Any,
    extrapolators: Any,
    context: str,
) -> None:
    """Validate ZNE scale_factor_sets, extrapolators, and minimum point counts."""
    if not isinstance(scale_factor_sets, list) or not scale_factor_sets:
        raise ValueError(f"{context}.scale_factor_sets must be a non-empty list.")
    max_set_len = 0
    for s_idx, sf_set in enumerate(scale_factor_sets):
        if not isinstance(sf_set, list) or not sf_set:
            raise ValueError(f"{context}.scale_factor_sets[{s_idx}] must be a non-empty list.")
        if not all(isinstance(v, (int, float)) and float(v) >= 1.0 for v in sf_set):
            raise ValueError(
                f"{context}.scale_factor_sets[{s_idx}] values must be >= 1.0, got {sf_set!r}."
            )
        if len(set(float(v) for v in sf_set)) != len(sf_set):
            raise ValueError(
                f"{context}.scale_factor_sets[{s_idx}] contains duplicate scale factors: {sf_set!r}."
            )
        max_set_len = max(max_set_len, len(sf_set))

    if not isinstance(extrapolators, list) or not extrapolators:
        raise ValueError(f"{context}.extrapolators must be a non-empty list.")
    unknown_ext = set(extrapolators) - set(_EXTRAPOLATOR_MIN_POINTS.keys())
    if unknown_ext:
        raise ValueError(
            f"Unknown extrapolator(s) {sorted(unknown_ext)} in {context}; "
            f"allowed: {sorted(_EXTRAPOLATOR_MIN_POINTS.keys())}."
        )
    for ext in extrapolators:
        min_pts = _EXTRAPOLATOR_MIN_POINTS[ext]
        if max_set_len < min_pts:
            raise ValueError(
                f"Extrapolator {ext!r} in {context} needs at least {min_pts} scale factors, "
                f"but max scale_factor_set length is {max_set_len}."
            )


def _validate_baselines_config(base_cfg: Any) -> None:
    """Validate the 'baselines' configuration section for ZNE and CDR."""
    if not isinstance(base_cfg, dict):
        raise ValueError("baselines section must be a mapping/dictionary.")

    _require_keys(
        base_cfg,
        ["methods", "n_jobs", "qasm_check_rows", "subset", "zne", "cdr", "fast"],
        "baselines",
    )

    methods = base_cfg["methods"]
    if not isinstance(methods, list) or not methods:
        raise ValueError("baselines.methods must be a non-empty list.")
    unknown_methods = set(methods) - _VALID_BASELINE_METHODS
    if unknown_methods:
        raise ValueError(
            f"Unknown baseline method(s) {sorted(unknown_methods)}; "
            f"allowed: {sorted(_VALID_BASELINE_METHODS)}."
        )

    n_jobs = base_cfg["n_jobs"]
    if not isinstance(n_jobs, int) or n_jobs == 0:
        raise ValueError(f"baselines.n_jobs must be a non-zero integer, got {n_jobs!r}.")

    qasm_check_rows = base_cfg["qasm_check_rows"]
    if not isinstance(qasm_check_rows, int) or qasm_check_rows <= 0:
        raise ValueError(
            f"baselines.qasm_check_rows must be a positive integer, got {qasm_check_rows!r}."
        )

    subset = base_cfg["subset"]
    if not isinstance(subset, dict):
        raise ValueError("baselines.subset must be a mapping.")
    _require_keys(subset, ["test_per_depth", "tuning_per_depth"], "baselines.subset")
    if subset["test_per_depth"] is not None and (
        not isinstance(subset["test_per_depth"], int) or subset["test_per_depth"] <= 0
    ):
        raise ValueError("baselines.subset.test_per_depth must be null or a positive integer.")
    if not isinstance(subset["tuning_per_depth"], int) or subset["tuning_per_depth"] <= 0:
        raise ValueError("baselines.subset.tuning_per_depth must be a positive integer.")

    zne_cfg = base_cfg["zne"]
    if not isinstance(zne_cfg, dict):
        raise ValueError("baselines.zne must be a mapping.")
    _require_keys(zne_cfg, ["fold", "scale_factor_sets", "extrapolators"], "baselines.zne")
    if zne_cfg["fold"] not in _VALID_ZNE_FOLDS:
        raise ValueError(
            f"Unknown ZNE fold method {zne_cfg['fold']!r}; allowed: {sorted(_VALID_ZNE_FOLDS)}."
        )
    _validate_zne_sets_and_extrapolators(
        zne_cfg["scale_factor_sets"], zne_cfg["extrapolators"], "baselines.zne"
    )

    cdr_cfg = base_cfg["cdr"]
    if not isinstance(cdr_cfg, dict):
        raise ValueError("baselines.cdr must be a mapping.")
    _require_keys(
        cdr_cfg, ["num_training_circuits", "fraction_non_clifford", "fit"], "baselines.cdr"
    )
    ntc = cdr_cfg["num_training_circuits"]
    if not isinstance(ntc, list) or not ntc or not all(isinstance(v, int) and v > 0 for v in ntc):
        raise ValueError("baselines.cdr.num_training_circuits must be a non-empty list of ints > 0.")
    fnc = cdr_cfg["fraction_non_clifford"]
    if (
        not isinstance(fnc, list)
        or not fnc
        or not all(isinstance(v, (int, float)) and 0.0 < float(v) <= 1.0 for v in fnc)
    ):
        raise ValueError(
            "baselines.cdr.fraction_non_clifford must be a non-empty list of floats in (0, 1]."
        )
    if cdr_cfg["fit"] not in _VALID_CDR_FITS:
        raise ValueError(
            f"Unknown CDR fit {cdr_cfg['fit']!r}; allowed: {sorted(_VALID_CDR_FITS)}."
        )

    fast_cfg = base_cfg["fast"]
    if not isinstance(fast_cfg, dict):
        raise ValueError("baselines.fast must be a mapping.")
    _require_keys(
        fast_cfg,
        [
            "test_per_depth",
            "tuning_per_depth",
            "scale_factor_sets",
            "extrapolators",
            "num_training_circuits",
            "fraction_non_clifford",
        ],
        "baselines.fast",
    )
    if fast_cfg["test_per_depth"] is not None and (
        not isinstance(fast_cfg["test_per_depth"], int) or fast_cfg["test_per_depth"] <= 0
    ):
        raise ValueError("baselines.fast.test_per_depth must be null or a positive integer.")
    if not isinstance(fast_cfg["tuning_per_depth"], int) or fast_cfg["tuning_per_depth"] <= 0:
        raise ValueError("baselines.fast.tuning_per_depth must be a positive integer.")
    _validate_zne_sets_and_extrapolators(
        fast_cfg["scale_factor_sets"], fast_cfg["extrapolators"], "baselines.fast"
    )
    f_ntc = fast_cfg["num_training_circuits"]
    if not isinstance(f_ntc, list) or not f_ntc or not all(isinstance(v, int) and v > 0 for v in f_ntc):
        raise ValueError("baselines.fast.num_training_circuits must be a non-empty list of ints > 0.")
    f_fnc = fast_cfg["fraction_non_clifford"]
    if (
        not isinstance(f_fnc, list)
        or not f_fnc
        or not all(isinstance(v, (int, float)) and 0.0 < float(v) <= 1.0 for v in f_fnc)
    ):
        raise ValueError("baselines.fast.fraction_non_clifford must be a non-empty list in (0, 1].")


def _validate_optional_profile_fields(name: str, profile: dict[str, Any]) -> None:
    """Validate optional realistic-noise, readout, and shot settings on a profile."""
    if "per_qubit_spread" in profile and profile["per_qubit_spread"] is not None:
        spread = profile["per_qubit_spread"]
        if not isinstance(spread, (int, float)) or not (0.0 <= float(spread) < 1.0):
            raise ValueError(
                f"noise_profiles.{name}.per_qubit_spread must be in [0, 1), got {spread!r}."
            )

    if "thermal_relaxation" in profile and profile["thermal_relaxation"] is not None:
        tr = profile["thermal_relaxation"]
        if not isinstance(tr, dict):
            raise ValueError(f"noise_profiles.{name}.thermal_relaxation must be a mapping.")
        _require_keys(
            tr,
            ["t1_us", "t2_us", "gate_time_1q_ns", "gate_time_2q_ns"],
            f"noise_profiles.{name}.thermal_relaxation",
        )
        for key in ("t1_us", "t2_us", "gate_time_1q_ns", "gate_time_2q_ns"):
            val = tr[key]
            if not isinstance(val, (int, float)) or float(val) <= 0.0:
                raise ValueError(
                    f"noise_profiles.{name}.thermal_relaxation.{key} must be > 0, got {val!r}."
                )
        if float(tr["t2_us"]) > 2.0 * float(tr["t1_us"]):
            raise ValueError(
                f"noise_profiles.{name}.thermal_relaxation has t2_us ({tr['t2_us']}) "
                f"> 2 * t1_us ({2.0 * float(tr['t1_us'])})."
            )

    if "coherent" in profile and profile["coherent"] is not None:
        coh = profile["coherent"]
        if not isinstance(coh, dict):
            raise ValueError(f"noise_profiles.{name}.coherent must be a mapping.")
        _require_keys(coh, ["cx_zz_angle_rad"], f"noise_profiles.{name}.coherent")
        if not isinstance(coh["cx_zz_angle_rad"], (int, float)):
            raise ValueError(
                f"noise_profiles.{name}.coherent.cx_zz_angle_rad must be numeric."
            )

    if "readout" in profile and profile["readout"] is not None:
        ro = profile["readout"]
        if not isinstance(ro, dict):
            raise ValueError(f"noise_profiles.{name}.readout must be a mapping.")
        _require_keys(ro, ["p01", "p10"], f"noise_profiles.{name}.readout")
        for key in ("p01", "p10"):
            val = ro[key]
            if not isinstance(val, (int, float)) or not (0.0 <= float(val) <= 0.5):
                raise ValueError(
                    f"noise_profiles.{name}.readout.{key} must be in [0, 0.5], got {val!r}."
                )
        if "per_qubit_spread" in ro and ro["per_qubit_spread"] is not None:
            r_spread = ro["per_qubit_spread"]
            if not isinstance(r_spread, (int, float)) or not (0.0 <= float(r_spread) < 1.0):
                raise ValueError(
                    f"noise_profiles.{name}.readout.per_qubit_spread must be in [0, 1), got {r_spread!r}."
                )

    if "shots" in profile and profile["shots"] is not None:
        shots = profile["shots"]
        if isinstance(shots, bool) or not isinstance(shots, int) or shots <= 0:
            raise ValueError(
                f"noise_profiles.{name}.shots must be null or a positive int, got {shots!r}."
            )


def _validate_experiments_config(
    exp_cfg: Any,
    noise_profiles: dict[str, Any],
    train_min: int,
    train_max: int,
) -> None:
    """Validate the 'experiments' configuration section for Stage 4."""
    if not isinstance(exp_cfg, dict):
        raise ValueError("experiments section must be a mapping/dictionary.")

    _require_keys(
        exp_cfg,
        [
            "profiles_for_size_and_depth",
            "training_size",
            "depth_limit",
            "mismatch",
            "shots",
            "fast",
        ],
        "experiments",
    )

    profs = exp_cfg["profiles_for_size_and_depth"]
    if not isinstance(profs, list) or not profs:
        raise ValueError("experiments.profiles_for_size_and_depth must be a non-empty list.")
    for p in profs:
        if p not in noise_profiles:
            raise ValueError(f"Unknown profile {p!r} in experiments.profiles_for_size_and_depth.")

    ts = exp_cfg["training_size"]
    _require_keys(ts, ["fractions", "repeats"], "experiments.training_size")
    if (
        not isinstance(ts["fractions"], list)
        or not ts["fractions"]
        or not all(isinstance(f, (int, float)) and 0.0 < float(f) <= 1.0 for f in ts["fractions"])
    ):
        raise ValueError("experiments.training_size.fractions must be floats in (0, 1].")
    if not isinstance(ts["repeats"], int) or ts["repeats"] <= 0:
        raise ValueError("experiments.training_size.repeats must be a positive int.")

    dl = exp_cfg["depth_limit"]
    _require_keys(dl, ["train_max_depth_options"], "experiments.depth_limit")
    opts = dl["train_max_depth_options"]
    if (
        not isinstance(opts, list)
        or not opts
        or not all(isinstance(d, int) and d >= train_min for d in opts)
    ):
        raise ValueError(
            f"experiments.depth_limit.train_max_depth_options must be ints >= "
            f"train.min ({train_min}), got {opts!r}."
        )

    mm = exp_cfg["mismatch"]
    _require_keys(mm, ["train_profile", "test_profiles"], "experiments.mismatch")
    if mm["train_profile"] not in noise_profiles:
        raise ValueError(f"Unknown train_profile {mm['train_profile']!r} in experiments.mismatch.")
    if not isinstance(mm["test_profiles"], list) or not mm["test_profiles"]:
        raise ValueError("experiments.mismatch.test_profiles must be a non-empty list.")
    for p in mm["test_profiles"]:
        if p not in noise_profiles:
            raise ValueError(f"Unknown test_profile {p!r} in experiments.mismatch.test_profiles.")

    sh = exp_cfg["shots"]
    _require_keys(sh, ["profiles"], "experiments.shots")
    if not isinstance(sh["profiles"], list) or not sh["profiles"]:
        raise ValueError("experiments.shots.profiles must be a non-empty list.")
    for p in sh["profiles"]:
        if p not in noise_profiles:
            raise ValueError(f"Unknown profile {p!r} in experiments.shots.profiles.")

    fast = exp_cfg["fast"]
    _require_keys(fast, ["fractions", "repeats", "train_max_depth_options"], "experiments.fast")


_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
_VALID_DASHBOARD_METHODS = {
    "ideal",
    "raw_noisy",
    "global_rescale",
    "depth_rescale",
    "ZNE",
    "CDR",
    "ML",
}
_VALID_DASHBOARD_TABS = {
    "overview",
    "live_lab",
    "compare",
    "depth",
    "experiments",
    "data_explorer",
    "about",
}


def _validate_hex_color(value: Any, context: str) -> None:
    """Validate that a colour string is a 6-digit hex code like #10B981."""
    if not isinstance(value, str) or not _HEX_COLOR_RE.match(value):
        raise ValueError(f"Invalid hex colour {value!r} in {context}; expected '#RRGGBB'.")


def _validate_dashboard_config(
    dash_cfg: Any,
    noise_profiles: dict[str, Any],
    split_depth_min: int,
    split_depth_max: int,
) -> None:
    """Validate the 'dashboard' section so app/*.py never reads unvalidated settings."""
    if not isinstance(dash_cfg, dict):
        raise ValueError("dashboard section must be a mapping/dictionary.")

    _require_keys(
        dash_cfg,
        [
            "app_title",
            "tagline",
            "page_icon",
            "profiles",
            "default_profile",
            "tabs",
            "methods",
            "themes",
            "fonts",
            "animations",
            "hero",
            "live_lab",
            "data",
            "filenames",
            "text",
        ],
        "dashboard",
    )

    profiles = dash_cfg["profiles"]
    if not isinstance(profiles, list) or not profiles:
        raise ValueError("dashboard.profiles must be a non-empty list.")
    for p in profiles:
        if p not in noise_profiles:
            raise ValueError(f"dashboard.profiles references unknown profile {p!r}.")
    if dash_cfg["default_profile"] not in profiles:
        raise ValueError(
            f"dashboard.default_profile {dash_cfg['default_profile']!r} must be in dashboard.profiles."
        )

    tabs = dash_cfg["tabs"]
    if not isinstance(tabs, list) or not tabs:
        raise ValueError("dashboard.tabs must be a non-empty list.")
    seen_tab_keys: set[str] = set()
    for t in tabs:
        if not isinstance(t, dict):
            raise ValueError("Each item in dashboard.tabs must be a mapping.")
        _require_keys(t, ["key", "label"], "dashboard.tabs[]")
        key = t["key"]
        if key not in _VALID_DASHBOARD_TABS:
            raise ValueError(f"Unknown dashboard tab key {key!r}.")
        if key in seen_tab_keys:
            raise ValueError(f"Duplicate dashboard tab key {key!r}.")
        seen_tab_keys.add(key)

    methods = dash_cfg["methods"]
    if not isinstance(methods, dict) or not methods:
        raise ValueError("dashboard.methods must be a non-empty mapping.")
    unknown_methods = set(methods.keys()) - _VALID_DASHBOARD_METHODS
    if unknown_methods:
        raise ValueError(
            f"Unknown dashboard method key(s) {sorted(unknown_methods)}; "
            f"allowed: {sorted(_VALID_DASHBOARD_METHODS)}."
        )
    missing_methods = _VALID_DASHBOARD_METHODS - set(methods.keys())
    if missing_methods:
        raise ValueError(f"Missing required dashboard.methods key(s): {sorted(missing_methods)}.")
    for m_key, m_val in methods.items():
        if not isinstance(m_val, dict):
            raise ValueError(f"dashboard.methods.{m_key} must be a mapping.")
        _require_keys(m_val, ["label", "color"], f"dashboard.methods.{m_key}")
        _validate_hex_color(m_val["color"], f"dashboard.methods.{m_key}.color")

    themes = dash_cfg["themes"]
    _require_keys(themes, ["default", "dark", "light"], "dashboard.themes")
    if themes["default"] not in ("dark", "light"):
        raise ValueError(f"dashboard.themes.default must be 'dark' or 'light', got {themes['default']!r}.")
    required_palette_keys = [
        "bg_primary",
        "bg_secondary",
        "bg_blob_1",
        "bg_blob_2",
        "card_bg",
        "card_border",
        "card_shadow",
        "text_primary",
        "text_secondary",
        "accent",
        "grid_color",
        "success_color",
        "warning_color",
        "danger_color",
    ]
    for theme_name in ("dark", "light"):
        palette = themes[theme_name]
        _require_keys(palette, required_palette_keys, f"dashboard.themes.{theme_name}")
        for pk in required_palette_keys:
            _validate_hex_color(palette[pk], f"dashboard.themes.{theme_name}.{pk}")

    _require_keys(dash_cfg["fonts"], ["heading", "body", "mono"], "dashboard.fonts")
    _require_keys(
        dash_cfg["animations"],
        [
            "enabled_by_default",
            "fade_duration_ms",
            "stagger_delay_ms",
            "float_duration_s",
            "float_amplitude_px",
            "pulse_duration_s",
            "tilt_deg",
            "hover_lift_px",
            "countup_duration_ms",
            "plotly_frame_ms",
            "plotly_transition_ms",
        ],
        "dashboard.animations",
    )

    hero = dash_cfg["hero"]
    _require_keys(
        hero,
        [
            "threejs_version",
            "threejs_cdn_url",
            "height_px",
            "particle_count",
            "orb_count",
            "float_amplitude",
            "connection_distance",
        ],
        "dashboard.hero",
    )
    for k in ("height_px", "particle_count", "orb_count"):
        if not isinstance(hero[k], int) or hero[k] <= 0:
            raise ValueError(f"dashboard.hero.{k} must be a positive int, got {hero[k]!r}.")

    ll = dash_cfg["live_lab"]
    _require_keys(
        ll,
        [
            "depth_min",
            "depth_max",
            "default_depth",
            "time_limit_seconds",
            "circuit_max_layers",
            "toast_template",
            "confetti",
        ],
        "dashboard.live_lab",
    )
    d_min, d_max, d_def = ll["depth_min"], ll["depth_max"], ll["default_depth"]
    if not all(isinstance(v, int) for v in (d_min, d_max, d_def)):
        raise ValueError("dashboard.live_lab depth bounds must be integers.")
    if d_min > d_max:
        raise ValueError(f"dashboard.live_lab has depth_min ({d_min}) > depth_max ({d_max}).")
    if not (d_min <= d_def <= d_max):
        raise ValueError("dashboard.live_lab.default_depth must lie within [depth_min, depth_max].")
    if d_min < split_depth_min or d_max > split_depth_max:
        raise ValueError(
            f"dashboard.live_lab depth range [{d_min}, {d_max}] exceeds config splits "
            f"[{split_depth_min}, {split_depth_max}]."
        )

    data_cfg = dash_cfg["data"]
    _require_keys(data_cfg, ["max_scatter_points", "preview_rows", "cache_ttl_seconds"], "dashboard.data")
    for k in ("max_scatter_points", "preview_rows", "cache_ttl_seconds"):
        if not isinstance(data_cfg[k], int) or data_cfg[k] <= 0:
            raise ValueError(f"dashboard.data.{k} must be a positive integer.")

    _require_keys(
        dash_cfg["filenames"],
        [
            "final_comparison",
            "final_by_depth",
            "final_cost",
            "final_ci",
            "final_failures",
            "best_params",
            "baseline_params",
            "best_model",
            "test_results",
            "validation_scores",
            "experiments_summary",
            "exp_e1",
            "exp_e2",
            "exp_e3",
            "exp_e3_breaks",
            "exp_e4",
            "exp_e5",
        ],
        "dashboard.filenames",
    )
    _require_keys(
        dash_cfg["text"],
        ["missing_file_template", "about_overview", "honest_limits", "ai_use_note", "glossary", "citations"],
        "dashboard.text",
    )


def validate_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate all sections and cross-field constraints of the loaded config.

    Why: Catching invalid ranges (min > max, non-positive circuit counts) or
    mismatched names early saves hours of wasted simulation time.
    """
    if not isinstance(cfg, dict):
        raise ValueError("Configuration root must be a YAML mapping/dictionary.")

    required_top = [
        "project",
        "circuit",
        "noise_profiles",
        "active_noise_profile",
        "observables",
        "target_observable",
        "depth_split",
        "clifford_training",
        "paths",
        "runtime",
        "ml",
        "baselines",
        "experiments",
        "dashboard",
    ]
    _require_keys(cfg, required_top, "root config")

    # Project settings
    _require_keys(cfg["project"], ["seed"], "project")
    if not isinstance(cfg["project"]["seed"], int):
        raise ValueError("project.seed must be an integer.")

    # Circuit settings
    _require_keys(cfg["circuit"], ["n_qubits", "gate_set", "entangler"], "circuit")
    n_qubits = cfg["circuit"]["n_qubits"]
    if not isinstance(n_qubits, int) or n_qubits <= 0:
        raise ValueError(f"circuit.n_qubits must be a positive integer, got {n_qubits!r}.")

    # Noise profiles
    noise_profiles = cfg["noise_profiles"]
    if not isinstance(noise_profiles, dict) or not noise_profiles:
        raise ValueError("noise_profiles must be a non-empty mapping.")
    for name, profile in noise_profiles.items():
        _require_keys(profile, ["p1", "p2"], f"noise_profiles.{name}")
        for param_name in ("p1", "p2"):
            val = profile[param_name]
            if not isinstance(val, (int, float)) or not (0.0 <= float(val) <= 0.5):
                raise ValueError(
                    f"noise_profiles.{name}.{param_name} must be in [0, 0.5], got {val!r}."
                )
        _validate_optional_profile_fields(name, profile)

    active_profile = cfg["active_noise_profile"]
    if active_profile not in noise_profiles:
        raise ValueError(
            f"active_noise_profile {active_profile!r} not found in noise_profiles "
            f"({list(noise_profiles.keys())})."
        )

    # Observables and target
    observables = cfg["observables"]
    if not isinstance(observables, list) or not observables:
        raise ValueError("observables must be a non-empty list.")
    for obs in observables:
        validate_observable_spec(obs, n_qubits)

    target_obs = cfg["target_observable"]
    if target_obs not in observables:
        raise ValueError(
            f"target_observable {target_obs!r} must be listed in observables {observables}."
        )

    # Depth split settings
    depth_split = cfg["depth_split"]
    _require_keys(depth_split, ["train", "test"], "depth_split")
    for split_name in ("train", "test"):
        split_cfg = depth_split[split_name]
        _require_keys(
            split_cfg, ["min", "max", "circuits_per_depth"], f"depth_split.{split_name}"
        )
        d_min = split_cfg["min"]
        d_max = split_cfg["max"]
        cpd = split_cfg["circuits_per_depth"]
        if not isinstance(d_min, int) or not isinstance(d_max, int):
            raise ValueError(f"depth_split.{split_name} min/max must be integers.")
        if d_min <= 0 or d_max <= 0:
            raise ValueError(f"depth_split.{split_name} min/max must be positive.")
        if d_min > d_max:
            raise ValueError(
                f"depth_split.{split_name} has min ({d_min}) > max ({d_max})."
            )
        if not isinstance(cpd, int) or cpd <= 0:
            raise ValueError(
                f"depth_split.{split_name}.circuits_per_depth must be > 0, got {cpd!r}."
            )

    # Clifford training flag
    _require_keys(cfg["clifford_training"], ["enabled"], "clifford_training")
    if not isinstance(cfg["clifford_training"]["enabled"], bool):
        raise ValueError("clifford_training.enabled must be a boolean.")

    # Paths
    _require_keys(cfg["paths"], ["raw", "processed", "models", "results", "figures"], "paths")

    # Runtime settings
    _require_keys(
        cfg["runtime"],
        ["eta_after_circuits", "range_tolerance", "scatter_max_points"],
        "runtime",
    )

    # ML settings
    n_train_depths = depth_split["train"]["max"] - depth_split["train"]["min"] + 1
    _validate_ml_config(cfg["ml"], n_train_depths=n_train_depths)

    # Baselines settings
    _validate_baselines_config(cfg["baselines"])

    # Experiments settings
    _validate_experiments_config(
        cfg["experiments"],
        noise_profiles=noise_profiles,
        train_min=depth_split["train"]["min"],
        train_max=depth_split["train"]["max"],
    )

    # Dashboard settings
    split_min = min(depth_split["train"]["min"], depth_split["test"]["min"])
    split_max = max(depth_split["train"]["max"], depth_split["test"]["max"])
    _validate_dashboard_config(
        cfg["dashboard"],
        noise_profiles=noise_profiles,
        split_depth_min=split_min,
        split_depth_max=split_max,
    )

    return cfg


def expected_row_count(cfg: dict[str, Any], split_name: str) -> int:
    """Compute the expected number of dataset rows for a split from config.

    Why: Computing (max - min + 1) * circuits_per_depth dynamically guarantees
    scripts and checks stay accurate if the user changes depth ranges in YAML.
    """
    split_cfg = cfg["depth_split"][split_name]
    return (split_cfg["max"] - split_cfg["min"] + 1) * split_cfg["circuits_per_depth"]


def load_config(path: str | Path) -> dict[str, Any]:
    """Load YAML configuration from disk and validate all required fields.

    Why: Centralizing YAML loading and validation ensures every script and test
    sees the exact same validated configuration dictionary.
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        raw_cfg = yaml.safe_load(handle)

    return validate_config(raw_cfg)

