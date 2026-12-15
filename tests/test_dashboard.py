"""Dashboard tests using Streamlit AppTest, schema checks, and static source scans.

Why this module exists:
Verifies that the Streamlit app starts cleanly for every configured profile,
renders all 7 tabs, degrades gracefully when a results file is missing, keeps
all colours/paths/labels strictly inside config.yaml, and matches offline
metric and Live Lab values.
"""

from __future__ import annotations

import copy
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from streamlit.testing.v1 import AppTest

from app import data_access
from app.live.engine import run_live_circuit, verify_dataset_row_consistency
from app.ui.charts import (
    fig_compare_mae_bars,
    fig_depth_curves_animated,
    fig_live_comparison_bars,
)
from app.ui.theme import build_css
from src.config_loader import load_config, validate_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"
APP_PATH = PROJECT_ROOT / "app" / "app.py"


def test_app_starts_and_renders_all_tabs_for_every_profile() -> None:
    """1 & 2. App starts cleanly for every configured profile and builds all tabs."""
    cfg = load_config(CONFIG_PATH)
    expected_tabs = [str(t["label"]) for t in cfg["dashboard"]["tabs"]]

    for prof in cfg["dashboard"]["profiles"]:
        at = AppTest.from_file(str(APP_PATH), default_timeout=30)
        at.run()
        assert not at.exception, f"App raised exception on initial load: {at.exception}"

        # Switch sidebar profile selectbox and re-run.
        at.sidebar.selectbox[0].set_value(prof).run()
        assert not at.exception, f"App raised exception for profile={prof}: {at.exception}"
        rendered_labels = [t.label for t in at.tabs]
        assert set(expected_tabs).issubset(set(rendered_labels))


def test_missing_file_mode_shows_friendly_card_not_exception(tmp_path: Path) -> None:
    """3. Missing final_comparison.csv renders a friendly card instead of crashing."""
    cfg = copy.deepcopy(load_config(CONFIG_PATH))
    temp_results = tmp_path / "results"
    shutil.copytree(PROJECT_ROOT / "results", temp_results)
    # Rename default/final_comparison.csv to simulate a missing file.
    target_csv = temp_results / "tables" / "default" / "final_comparison.csv"
    target_csv.rename(target_csv.with_suffix(".csv.bak"))

    cfg["paths"]["results"] = str(temp_results)
    cfg["paths"]["figures"] = str(temp_results / "figures")
    tmp_cfg_path = tmp_path / "config.yaml"
    tmp_cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    old_env = os.environ.get("QC_PROJECT_CONFIG")
    os.environ["QC_PROJECT_CONFIG"] = str(tmp_cfg_path)
    try:
        at = AppTest.from_file(str(APP_PATH), default_timeout=30)
        at.run()
        assert not at.exception
        rendered_md = "\n".join(m.value for m in at.markdown)
        assert "Data Unavailable" in rendered_md
        assert "final_comparison.csv" in rendered_md
    finally:
        if old_env is None:
            os.environ.pop("QC_PROJECT_CONFIG", None)
        else:
            os.environ["QC_PROJECT_CONFIG"] = old_env


def test_metric_cards_match_final_comparison_csv() -> None:
    """4. Overview metric cards match exact values read independently from final_comparison.csv."""
    cfg = load_config(CONFIG_PATH)
    default_prof = cfg["dashboard"]["default_profile"]
    csv_path = PROJECT_ROOT / "results" / "tables" / default_prof / "final_comparison.csv"
    comp_df = pd.read_csv(csv_path).set_index("method")

    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    rendered_md = "\n".join(m.value for m in at.markdown)
    for m_key in ("raw_noisy", "ZNE", "CDR", "ML"):
        mae_val = float(comp_df.loc[m_key, "mae"])
        assert f"MAE {mae_val:.5f}" in rendered_md


def test_chart_trace_colors_come_from_config() -> None:
    """5. Every method colour in chart traces matches config.dashboard.methods."""
    cfg = load_config(CONFIG_PATH)
    methods_cfg = cfg["dashboard"]["methods"]
    theme_name = cfg["dashboard"]["themes"]["default"]

    comp_res = data_access.load_final_comparison(cfg, "default")
    assert comp_res.ok
    fig_bar = fig_compare_mae_bars(comp_res.data, cfg, theme_name)
    for trace, (_, row) in zip(fig_bar.data, comp_res.data.iterrows()):
        assert trace.marker.color == methods_cfg[str(row["method"])]["color"]

    depth_res = data_access.load_final_by_depth(cfg, "default")
    assert depth_res.ok
    fig_depth = fig_depth_curves_animated(depth_res.data, 8, 10, None, cfg, theme_name)
    for trace in fig_depth.data:
        matching_keys = [k for k, v in methods_cfg.items() if v["label"] == trace.name]
        if matching_keys:
            assert trace.line.color == methods_cfg[matching_keys[0]]["color"]


def test_data_access_rejects_missing_column_and_wrong_profile(tmp_path: Path) -> None:
    """6. data_access rejects CSVs missing required columns or belonging to another profile."""
    cfg = copy.deepcopy(load_config(CONFIG_PATH))
    cfg["paths"]["results"] = str(tmp_path / "results")
    cfg["paths"]["raw"] = str(tmp_path / "raw")

    bad_comp_dir = tmp_path / "results" / "tables" / "default"
    bad_comp_dir.mkdir(parents=True)
    pd.DataFrame({"method": ["raw_noisy"], "mae": [0.1]}).to_csv(
        bad_comp_dir / "final_comparison.csv", index=False
    )
    res_comp = data_access.load_final_comparison(cfg, "default")
    assert not res_comp.ok
    assert "Missing required columns" in (res_comp.error or "")

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "id": ["x_0"],
            "split": ["train"],
            "depth": [2],
            "noise_profile": ["realistic"],
            "noisy_target": [0.2],
            "ideal_target": [0.3],
        }
    ).to_csv(raw_dir / "default_train.csv", index=False)
    res_ds = data_access.load_dataset_split(cfg, "default", "train")
    assert not res_ds.ok
    assert "Wrong profile" in (res_ds.error or "")


def test_loading_other_profile_model_raises_in_app_path() -> None:
    """7. App model loader strictly raises on noise profile mismatch."""
    cfg = load_config(CONFIG_PATH)
    default_model_path = PROJECT_ROOT / "models" / "default" / "best_model.pkl"
    with pytest.raises(ValueError, match="Noise profile mismatch"):
        data_access.load_model_strict(cfg, "realistic", model_path=default_model_path)


def test_live_lab_reproducibility_clip_bounds_and_dataset_consistency() -> None:
    """8 & 9. Live Lab matches for fixed seed, stays in ml.clip, and matches CSV within 1e-9."""
    cfg = load_config(CONFIG_PATH)
    profile = "default"
    bp_res = data_access.load_baseline_params(cfg, profile)
    model_res = data_access.load_profile_model(cfg, profile)
    assert bp_res.ok and model_res.ok

    res_a = run_live_circuit(
        cfg=cfg,
        profile=profile,
        depth=4,
        counter=3,
        baseline_params=bp_res.data,
        ml_model=model_res.data,
    )
    res_b = run_live_circuit(
        cfg=cfg,
        profile=profile,
        depth=4,
        counter=3,
        baseline_params=bp_res.data,
        ml_model=model_res.data,
    )
    assert res_a.circuit_seed == res_b.circuit_seed
    assert res_a.raw == pytest.approx(res_b.raw, abs=1e-12)
    assert res_a.ml == pytest.approx(res_b.ml, abs=1e-12)

    clip_lo, clip_hi = float(cfg["ml"]["clip"][0]), float(cfg["ml"]["clip"][1])
    for val in (res_a.raw, res_a.zne, res_a.cdr, res_a.ml):
        if np.isfinite(val):
            assert clip_lo <= val <= clip_hi

    # Consistency check against saved dataset row.
    ds_res = data_access.load_dataset_split(cfg, profile, "test")
    assert ds_res.ok
    check = verify_dataset_row_consistency(cfg, profile, ds_res.data.iloc[0])
    assert check["within_1e9"] is True

    # Also check Live Lab comparison chart uses exact config colors.
    fig_live = fig_live_comparison_bars(res_a, cfg, "dark")
    assert list(fig_live.data[0].marker.color) == [
        cfg["dashboard"]["methods"][k]["color"] for k in ("raw_noisy", "ZNE", "CDR", "ML")
    ]


def test_animation_toggle_off_has_no_keyframes_and_themes_build() -> None:
    """10 & 13. Animations off omits @keyframes; dark & light CSS define all variables."""
    cfg = load_config(CONFIG_PATH)
    css_off = build_css(cfg, theme_name="dark", animations_enabled=False)
    assert "@keyframes" not in css_off

    for theme_name in ("dark", "light"):
        css_on = build_css(cfg, theme_name=theme_name, animations_enabled=True)
        assert "@keyframes" in css_on
        assert "$" not in css_on
        assert "--qc-bg-primary:" in css_on
        assert "--qc-text-primary:" in css_on
        assert "--qc-accent:" in css_on


def test_dashboard_config_validation_rejects_bad_values() -> None:
    """11. Config validation catches bad hex colours, slider min > max, and unknown methods."""
    base = load_config(CONFIG_PATH)

    bad_hex = copy.deepcopy(base)
    bad_hex["dashboard"]["methods"]["ML"]["color"] = "green"
    with pytest.raises(ValueError, match="hex colour"):
        validate_config(bad_hex)

    bad_slider = copy.deepcopy(base)
    bad_slider["dashboard"]["live_lab"]["depth_min"] = 18
    bad_slider["dashboard"]["live_lab"]["depth_max"] = 10
    with pytest.raises(ValueError, match="depth_min"):
        validate_config(bad_slider)

    bad_method = copy.deepcopy(base)
    bad_method["dashboard"]["methods"]["PEC"] = {"label": "PEC", "color": "#FFFFFF"}
    with pytest.raises(ValueError, match="Unknown dashboard method"):
        validate_config(bad_method)


def test_no_hardcoded_hex_tab_names_or_paths_in_app_sources() -> None:
    """12. Static scan: app/*.py must not hardcode hex colours, tab labels, or file paths."""
    cfg = load_config(CONFIG_PATH)
    tab_labels = {str(t["label"]) for t in cfg["dashboard"]["tabs"]}
    forbidden_path_tokens = [
        "data/raw",
        "data/processed",
        "results/tables",
        "results/figures",
        "final_comparison.csv",
        "best_model.pkl",
        "experiments_summary.json",
        "config/config.yaml",
    ]
    hex_re = re.compile(r"#[0-9A-Fa-f]{6}\b")

    for py_file in (PROJECT_ROOT / "app").rglob("*.py"):
        src_text = py_file.read_text(encoding="utf-8")
        assert not hex_re.findall(src_text), f"Hardcoded hex colour found in {py_file}"
        for tok in forbidden_path_tokens:
            assert tok not in src_text, f"Hardcoded path token {tok!r} found in {py_file}"
        for label in tab_labels:
            # Tab labels must come from config, not quoted string literals in app/*.py.
            assert f'"{label}"' not in src_text and f"'{label}'" not in src_text, (
                f"Hardcoded tab label {label!r} found in {py_file}"
            )

