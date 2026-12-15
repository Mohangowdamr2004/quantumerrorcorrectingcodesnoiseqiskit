"""ML model pipelines, bundle wrapper, metadata hashing, and serialization.

Why this module exists:
Wrapping an sklearn Pipeline together with its feature schema, target form
(direct vs. residual), clipping bounds, and provenance metadata prevents silent
train/serve skew—such as passing shuffled columns, forgetting to add noisy_target
back in residual mode, or evaluating a model trained on a different noise profile.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.optimize import minimize_scalar
from scipy.stats import loguniform
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import build_features
from src.utils import ensure_dir, setup_logging, utc_timestamp

VALID_FAMILIES = ("ridge", "random_forest", "hist_gb", "mlp")
VALID_TARGET_FORMS = ("direct", "residual")


@dataclass
class MitigationModel:
    """Self-contained ML error-mitigation model bundle.

    Why: Bundling the feature_set, exact feature_names order, target_form,
    clipping bounds, and experiment metadata with the trained sklearn Pipeline
    guarantees that ``predict(df)`` behaves identically at validation, test, and
    future app inference time.
    """

    pipeline: Pipeline
    family: str
    feature_set: str
    target_form: str
    feature_names: list[str]
    clip: tuple[float, float]
    metadata: dict[str, Any] = field(default_factory=dict)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict mitigated ideal expectation values for rows in ``df``.

        Why:
        1. Rebuilds features by column name (ignoring DataFrame column order).
        2. Aligns columns to ``self.feature_names`` saved at training time.
        3. Adds ``noisy_target`` back when predicting in residual mode.
        4. Clips outputs to physical bounds ``self.clip`` (e.g., [-1, 1]).
        """
        X, _ = build_features(df, self.feature_set)
        missing = [col for col in self.feature_names if col not in X.columns]
        if missing:
            raise ValueError(
                f"Input DataFrame is missing required model features: {missing}"
            )
        X_ordered = X[self.feature_names]

        raw_pred = np.asarray(self.pipeline.predict(X_ordered), dtype=float)
        if self.target_form == "residual":
            if "noisy_target" not in df.columns:
                raise ValueError("Residual model requires 'noisy_target' column in df.")
            pred = df["noisy_target"].to_numpy(dtype=float) + raw_pred
        elif self.target_form == "direct":
            pred = raw_pred
        else:
            raise ValueError(f"Unknown target_form {self.target_form!r}.")

        return np.clip(pred, float(self.clip[0]), float(self.clip[1]))


def build_target(df: pd.DataFrame, target_form: str) -> np.ndarray:
    """Construct the supervised training target y for direct or residual learning.

    Why:
    - ``direct`` predicts <O>_ideal directly.
    - ``residual`` predicts the noise correction (<O>_ideal - <O>_noisy),
      which can be easier to extrapolate to deeper circuits because the identity
      baseline <O>_noisy is already built in.
    """
    if "ideal_target" not in df.columns:
        raise ValueError("DataFrame must contain 'ideal_target'.")
    ideal = df["ideal_target"].to_numpy(dtype=float)

    if target_form == "direct":
        return ideal
    if target_form == "residual":
        if "noisy_target" not in df.columns:
            raise ValueError("DataFrame must contain 'noisy_target' for residual target.")
        return ideal - df["noisy_target"].to_numpy(dtype=float)
    raise ValueError(
        f"Unknown target_form {target_form!r}; expected one of {VALID_TARGET_FORMS}."
    )


def build_pipeline(
    family: str,
    seed: int,
    params: dict[str, Any] | None = None,
    rf_n_jobs: int = 1,
) -> Pipeline:
    """Instantiate an sklearn Pipeline for a supported model family.

    Why:
    - Linear (Ridge) and neural (MLP) models need ``StandardScaler`` because
      gate counts (e.g., n_cx up to 60) have a much larger scale than Pauli
      expectation values in [-1, 1].
    - Tree ensembles (RandomForest, HistGradientBoosting) are scale-invariant
      and do not require scaling.
    - ``MLPRegressor(early_stopping=True)`` holds out an internal validation
      fraction to avoid overfitting small shallow-circuit datasets.
    """
    if family not in VALID_FAMILIES:
        raise ValueError(
            f"Unknown model family {family!r}; expected one of {VALID_FAMILIES}."
        )

    if family == "ridge":
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", Ridge(random_state=seed)),
            ]
        )
    elif family == "random_forest":
        pipe = Pipeline(
            [
                ("model", RandomForestRegressor(random_state=seed, n_jobs=rf_n_jobs)),
            ]
        )
    elif family == "hist_gb":
        pipe = Pipeline(
            [
                ("model", HistGradientBoostingRegressor(random_state=seed)),
            ]
        )
    else:  # mlp
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", MLPRegressor(early_stopping=True, random_state=seed)),
            ]
        )

    if params:
        pipe.set_params(**params)
    return pipe


def build_param_distributions(
    family: str,
    search_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Convert YAML search bounds/choices into RandomizedSearchCV distributions.

    Why: Translating ``{log_uniform: [lo, hi]}`` and ``hidden_layer_sizes`` lists
    from config.yaml keeps all search spaces declarative with zero hardcoded bounds.
    """
    if family not in search_cfg:
        raise ValueError(f"Missing search configuration for family {family!r}.")

    raw_space = search_cfg[family]
    distributions: dict[str, Any] = {}
    for param_name, spec in raw_space.items():
        full_key = f"model__{param_name}"
        if isinstance(spec, dict) and "log_uniform" in spec:
            lo, hi = spec["log_uniform"]
            distributions[full_key] = loguniform(float(lo), float(hi))
        elif isinstance(spec, list):
            if param_name == "hidden_layer_sizes":
                # Convert YAML lists like [64, 64] into tuples expected by MLPRegressor.
                distributions[full_key] = [tuple(int(x) for x in item) for item in spec]
            else:
                distributions[full_key] = list(spec)
        else:
            raise ValueError(
                f"Unsupported search spec for {family}.{param_name}: {spec!r}"
            )
    return distributions


def fit_global_rescale_k(df: pd.DataFrame) -> float:
    """Fit baseline scalar factor k in ideal_target ~ k * noisy_target via OLS.

    Why: Global depolarizing noise shrinks expectation values by a uniform factor
    on average. Fitting k through the origin on training data only gives a simple
    physics-inspired linear baseline without intercept bias.
    """
    x = df["noisy_target"].to_numpy(dtype=float)
    y = df["ideal_target"].to_numpy(dtype=float)
    denom = float(np.dot(x, x))
    if denom == 0.0:
        return 1.0
    return float(np.dot(x, y) / denom)


def predict_global_rescale(
    df: pd.DataFrame,
    k: float,
    clip: tuple[float, float],
) -> np.ndarray:
    """Apply fitted global rescale factor k and clip to physical bounds."""
    raw = df["noisy_target"].to_numpy(dtype=float) * float(k)
    return np.clip(raw, float(clip[0]), float(clip[1]))


def fit_depth_rescale_alpha(
    df: pd.DataFrame,
    clip: tuple[float, float],
) -> float:
    """Fit per-layer survival factor alpha in (0.5, 1.0] for ideal ~ noisy / alpha**depth.

    Why: Under uniform depolarizing noise, expectation values decay exponentially
    with circuit depth (~ alpha**depth). Fitting this single scalar parameter
    on the training split provides a physics-based depth-aware linear baseline.
    """
    noisy = df["noisy_target"].to_numpy(dtype=float)
    ideal = df["ideal_target"].to_numpy(dtype=float)
    depths = df["depth"].to_numpy(dtype=float)

    def _loss(alpha: float) -> float:
        preds = np.clip(noisy / (alpha ** depths), float(clip[0]), float(clip[1]))
        return float(np.mean((preds - ideal) ** 2))

    res = minimize_scalar(_loss, bounds=(0.5, 1.0), method="bounded")
    return float(res.x)


def predict_depth_rescale(
    df: pd.DataFrame,
    alpha: float,
    clip: tuple[float, float],
) -> np.ndarray:
    """Apply fitted depth-dependent exponential rescaling noisy / alpha**depth."""
    noisy = df["noisy_target"].to_numpy(dtype=float)
    depths = df["depth"].to_numpy(dtype=float)
    raw = noisy / (float(alpha) ** depths)
    return np.clip(raw, float(clip[0]), float(clip[1]))


def compute_config_hash(cfg: dict[str, Any]) -> str:
    """Compute SHA-256 hash of ML, circuit, noise, and observable config sections.

    Why: Any change to model search space, circuit topology, noise profiles, or
    observables changes the hash, flagging stale artifacts immediately.
    """
    relevant = {
        key: cfg[key]
        for key in ("ml", "circuit", "noise_profiles", "observables", "target_observable")
    }
    payload = json.dumps(relevant, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_file_hash(path: str | Path) -> str:
    """Compute SHA-256 hash of a file (e.g., training CSV) in chunks."""
    file_path = Path(path)
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def collect_package_versions() -> dict[str, str]:
    """Record runtime Python and core library versions for artifact provenance."""
    versions: dict[str, str] = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
    }
    try:
        versions["qiskit-aer"] = importlib.metadata.version("qiskit-aer")
    except importlib.metadata.PackageNotFoundError:
        versions["qiskit-aer"] = "not-installed"
    return versions


def build_model_metadata(
    cfg: dict[str, Any],
    profile_name: str,
    train_depth_range: tuple[int, int],
    data_hash: str,
    seed: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble provenance metadata stored inside each saved MitigationModel."""
    metadata: dict[str, Any] = {
        "noise_profile": profile_name,
        "target_observable": cfg["target_observable"],
        "train_depth_range": [int(train_depth_range[0]), int(train_depth_range[1])],
        "config_hash": compute_config_hash(cfg),
        "data_hash": data_hash,
        "package_versions": collect_package_versions(),
        "seed": int(seed),
        "timestamp": utc_timestamp(),
    }
    if extra:
        metadata.update(extra)
    return metadata


def save_model(model: MitigationModel, path: str | Path) -> Path:
    """Persist a MitigationModel bundle to disk via joblib."""
    out_path = Path(path)
    ensure_dir(out_path.parent)
    joblib.dump(model, out_path)
    return out_path


def load_model(
    path: str | Path,
    expected_profile: str | None = None,
    expected_target_observable: str | None = None,
    allow_profile_mismatch: bool = False,
) -> MitigationModel:
    """Load a saved MitigationModel and enforce version/profile/observable guards.

    Why:
    - Warns if scikit-learn version changed since training (pickle compatibility).
    - Raises if target_observable differs (predicting Z0 with a Z0Z1 model is invalid).
    - Raises if noise_profile differs unless ``allow_profile_mismatch=True``
      is passed explicitly (reserved for later noise-mismatch experiments).
    """
    logger = setup_logging()
    model_path = Path(path)
    if not model_path.exists():
        raise FileNotFoundError(f"Saved model not found: {model_path}")

    model: MitigationModel = joblib.load(model_path)
    meta = model.metadata or {}

    saved_sklearn = meta.get("package_versions", {}).get("scikit-learn")
    if saved_sklearn and saved_sklearn != sklearn.__version__:
        msg = (
            f"scikit-learn version mismatch: model trained with {saved_sklearn}, "
            f"loaded with {sklearn.__version__}."
        )
        warnings.warn(msg, UserWarning, stacklevel=2)
        logger.warning(msg)

    saved_obs = meta.get("target_observable")
    if (
        expected_target_observable is not None
        and saved_obs != expected_target_observable
    ):
        raise ValueError(
            f"Target observable mismatch: model was trained for {saved_obs!r}, "
            f"but requested {expected_target_observable!r}."
        )

    saved_profile = meta.get("noise_profile")
    if (
        expected_profile is not None
        and saved_profile != expected_profile
        and not allow_profile_mismatch
    ):
        raise ValueError(
            f"Noise profile mismatch: model was trained on {saved_profile!r}, "
            f"but requested {expected_profile!r}. Pass allow_profile_mismatch=True "
            "only for explicit cross-noise generalization tests."
        )

    return model

