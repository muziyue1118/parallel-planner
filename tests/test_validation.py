import json
import math

import pytest

from parallel_planner import validation as v
from parallel_planner.config import normalize
from parallel_planner.search import prepare


def test_frozen_inputs_and_no_label_leakage():
    rows = json.loads(v.SAMPLE.read_text(encoding="utf-8"))["rows"]
    assert len(rows) == len({r["id"] for r in rows}) == 29
    assert sum(r["observed"] is None for r in rows) == 4
    for row in rows:
        raw = v._config(row)
        assert raw == v._config({**row, "observed": 1e50, "bandwidth": 1e40, "observed_alloc_gib": 9e10})
        s = prepare(normalize(raw))
        assert row["gbs"] == s["dp"] * s["microbatches"] * s["mbs"]


def test_label_units_step_inverse_and_ceiling():
    # The allocation column is rank-zero GiB, while simulator capacities are decimal GB.
    row = dict(observed=100, seq=200, gbs=4, dp=2, pp=2, tp=1, observed_alloc_gib=10)
    pred = dict(
        feasible=True,
        predicted=200,
        peak_gb=3 + 15 * 2**30 / 1e9,
        rank0_peak_gb=3 + 10 * 2**30 / 1e9,
        ceiling_tps_gpu=99,
    )
    info = v._measurements(row, pred, 3)
    assert info["observed_step_s"] == pytest.approx(2)
    assert info["step_ape"] == pytest.approx(0.5)
    assert info["alloc_ape"] == pytest.approx(0, abs=1e-10)
    assert info["worst_rank_alloc_ape"] == pytest.approx(0.5)
    assert info["observed_over_ceiling"] is True
    pred.update(feasible=False, predicted=None)
    failed = v._measurements(row, pred, 3)
    assert failed["step_ape"] is None and failed["alloc_ape"] is not None
    assert failed["observed_over_ceiling"] is True
    assert v._exceeds(None, 100) is None and v._exceeds(100, 100) is False
    assert v._diagnostics([info, failed])["ceiling_exceeded"] == 2


def test_ranking_is_not_filtered_by_actual_feasibility():
    rows = [dict(id=str(i), feasible=True, observed=i, predicted=i, group="g") for i in range(1, 6)]
    assert v._rho(rows) == pytest.approx(1.0)
    assert v._ranks([1, 4, 4, 3]) == [1.0, 3.5, 3.5, 2.0]
    rows.append(dict(id="oom", feasible=True, observed=None, predicted=6, group="g"))
    (group,) = v._rank_groups(rows)
    assert group["selection_oom"] and group["loss"] == 1.0
    rows[-1]["feasible"] = False
    rows[-2]["feasible"] = False
    (group,) = v._rank_groups(rows)
    assert group["selection"] == "4" and group["best"] == "5"
    assert group["loss"] == pytest.approx(0.2)
    for row in rows:
        row["feasible"] = False
    (group,) = v._rank_groups(rows)
    assert group["selection"] is None and group["loss"] == 1.0


def test_calibration_folds_withhold_all_matching_widths():
    rows = [
        dict(
            feasible=True,
            hidden=h,
            strategy={"tp": 4},
            observed=10 if h == 1 else 100,
            predicted=100,
            ceiling_tps_gpu=200,
        )
        for h in (1, 2, 3)
        for _ in range(5)
    ]
    result = v._bias(rows)
    assert result["transfer_rows"] == 15
    assert result["uncorrected_ape"] == 0
    assert result["transfer_ape"] == pytest.approx(0.45)


def test_examples_match_installed_data():
    scenarios = json.loads(v.BUNDLED.read_text(encoding="utf-8"))
    assert scenarios == {
        p.stem: json.loads(p.read_text(encoding="utf-8")) for p in v.PUBLISHED.glob("*.json")
    }
    assert len(scenarios) == 7
    evidence = scenarios["deepseek_h800_pretraining"]["evidence"]
    assert evidence["observed"] == pytest.approx(14.8e12 / (2.664e6 * 3600))
    for name, raw in scenarios.items():
        assert prepare(normalize(raw))
        assert v._alternatives(name)


def test_end_to_end_offline(tmp_path):
    d = v.validate("public", out=tmp_path)
    assert json.loads((tmp_path / "validation.json").read_text(encoding="utf-8")) == d
    assert "Nanotron" in (tmp_path / "validation.md").read_text(encoding="utf-8")
    summary = d["nanotron"]["summary"]
    assert (summary["success"], summary["oom"], summary["groups"]) == (25, 4, 5)
    assert summary["rejected"] == 0 and math.isfinite(summary["median_ape"])
    assert summary["step_paired"] == summary["paired"] and summary["alloc_paired"] == 0
    assert summary["missed_oom_rate"] == summary["missed_oom"] / 4
    assert summary["ceiling_checked"] == 25
    assert sum(g["ceiling_checked"] for g in d["nanotron"]["all_workloads"]) == 25
    assert d["report_checks"]["ceiling_checked"] == 7
    for report in d["reports"]:
        assert "error" not in report["original"]
        assert report["original"]["ceiling_tps_gpu"] > 0
        ref = report["recompute_trials"][report["reference_recompute"]]
        if report["no_overlap"]["feasible"] and ref["feasible"]:
            assert report["overlap_gain"] == pytest.approx(
                ref["predicted"] / report["no_overlap"]["predicted"] - 1
            )
        else:
            assert report["overlap_gain"] is None
        if report["comparable_prediction"] is None:
            assert report["projected_gain"] is None
            assert report["alternative_in_public_units"] is None
        else:
            assert report["relative_error"] == pytest.approx(
                report["comparable_prediction"] / report["observed"] - 1
            )


def test_bad_cache_or_suite_rejected(tmp_path, monkeypatch):
    bad = tmp_path / "test.json"
    bad.write_text('{"rows": []}', encoding="utf-8")
    monkeypatch.setenv("PARALLEL_PLANNER_VALIDATION_CACHE", str(bad))
    with pytest.raises(ValueError, match="cache mismatch"):
        v.validate("full")
    with pytest.raises(ValueError, match="Unsupported validation suite"):
        v.validate("typo")
