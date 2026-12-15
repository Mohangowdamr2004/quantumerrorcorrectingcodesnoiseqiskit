"""Feature engineering for ML quantum error mitigation.

Why this module exists:
An ML error-mitigation model takes noisy observable measurements (and
optionally circuit size descriptors like depth and CX gate count) and predicts
the noiseless target expectation value. Selecting features strictly by name,
sorting base observable columns, and enforcing anti-leakage guards ensures
predictions are independent of DataFrame column order and never see ideal_* data.
"""

from __future__ import annotations

import pandas as pd

VALID_FEATURE_SETS = ("F1", "F2", "F3")


def build_features(
    df: pd.DataFrame,
    feature_set: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Build the feature matrix X and ordered feature-name list for a feature set.

    Feature sets:
    - F1: Every ``noisy_*`` column except ``noisy_target`` (which duplicates the
      target observable's own ``noisy_<obs>`` column). Using all nearby qubit
      observables lets the model exploit correlated noise across wires.
    - F2: F1 + ``depth`` + ``n_cx``. Tells the model how deep and noisy the
      circuit was so it can learn depth-dependent attenuation.
    - F3: F2 + ``noisy_target * n_cx`` + ``noisy_target * depth``. Physics hint:
      depolarizing noise shrinks expectation values multiplicatively, and the
      shrinkage factor grows with gate count and depth.

    Why:
    - Columns are selected strictly by name (never positional ``iloc``), and
      sorted deterministically so shuffling DataFrame columns never changes X.
    - Hard anti-leakage guard raises immediately if any ``ideal_*`` column is
      ever included in X.
    """
    if feature_set not in VALID_FEATURE_SETS:
        raise ValueError(
            f"Unknown feature_set {feature_set!r}; expected one of {VALID_FEATURE_SETS}."
        )

    base_noisy_cols = sorted(
        col for col in df.columns if col.startswith("noisy_") and col != "noisy_target"
    )
    if not base_noisy_cols:
        raise ValueError(
            "DataFrame must contain at least one 'noisy_*' observable column "
            "(excluding 'noisy_target')."
        )

    # Start with F1 (selected explicitly by column name).
    x_dict: dict[str, pd.Series] = {col: df[col].astype(float) for col in base_noisy_cols}

    if feature_set in ("F2", "F3"):
        for required_col in ("depth", "n_cx"):
            if required_col not in df.columns:
                raise ValueError(
                    f"Feature set {feature_set!r} requires column {required_col!r}."
                )
        x_dict["depth"] = df["depth"].astype(float)
        x_dict["n_cx"] = df["n_cx"].astype(float)

    if feature_set == "F3":
        if "noisy_target" not in df.columns:
            raise ValueError("Feature set 'F3' requires column 'noisy_target'.")
        noisy_target = df["noisy_target"].astype(float)
        x_dict["noisy_target_x_n_cx"] = noisy_target * df["n_cx"].astype(float)
        x_dict["noisy_target_x_depth"] = noisy_target * df["depth"].astype(float)

    X = pd.DataFrame(x_dict, index=df.index)
    feature_names = list(X.columns)

    # Hard anti-leakage guard: ideal_* values are ground truth and must NEVER enter X.
    leaked_cols = [col for col in feature_names if col.startswith("ideal_")]
    if leaked_cols:
        raise ValueError(f"Data leakage detected: ideal columns in X: {leaked_cols}")

    return X, feature_names

