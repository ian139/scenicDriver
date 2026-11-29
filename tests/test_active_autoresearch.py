"""Focused tests for Stage-Two autoresearch orchestration helpers."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from scenicdriver.scenic_scorer.active_training import ActiveTrainingConfig
from scripts.modeling.run_active_scenic_autoresearch import (
    EXPOSURE_MIN_FRESH_TEST_ROWS,
    EXPOSURE_REJECTION_REASON,
    FIXED_VALIDATION_SELECTION_ROWS,
    DeadlineExceededError,
    admitted_checkpoint_hidden_dim,
    build_candidate_ladder,
    build_exposure_annotation_request,
    build_human_finetune_candidate_ladder,
    compute_experiment_digest,
    compute_sha256,
    confirmation_exp_id,
    deadline_guard,
    detect_heldout_test_exposure,
    determine_aggregate_run_state,
    has_validation_evidence,
    is_valid_resumable_experiment,
    load_existing_experiments,
    parse_args,
    resolve_stage_one_handoff,
    sanitize_command,
    select_validation_finalist,
    validate_confirmation_summary,
    validate_experiment_record,
    validate_handoff_content,
    validate_prepared_dataset_manifest,
    write_prepared_dataset_manifest,
)


@pytest.fixture(autouse=True)
def _mock_validate_handoff_default(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    def _mock_preflight(p: Path) -> dict[str, int]:
        return {
            "artifacts": 1,
            "candidate_rows": 10,
            "split_rows": 10,
            "expanded_rows": 5,
            "control_rows": 5,
            "leakage_violations": 0,
        }

    monkeypatch.setattr(mod, "validate_handoff", _mock_preflight)


def _handoff(path: Path, *, ready: bool = True) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "ready_for_stage2": ready,
        "blockers": [] if ready else ["incomplete"],
        "artifacts": {},
    }
    result = path / "stage1_handoff.json"
    result.write_text(json.dumps(payload), encoding="utf-8")
    return result


def test_explicit_handoff_requires_ready_state(tmp_path: Path) -> None:
    handoff = _handoff(tmp_path / "run", ready=False)
    resolved, payload = resolve_stage_one_handoff(str(handoff))
    assert resolved == handoff
    with pytest.raises(ValueError, match="not marked ready"):
        validate_handoff_content(resolved, payload)


def test_implicit_handoff_rejects_ambiguous_ready_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "data" / "processed" / "active_learning"
    _handoff(root / "a")
    _handoff(root / "b")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="Ambiguous"):
        resolve_stage_one_handoff()


def _create_valid_exp_files(
    tmp_path: Path,
    exp_id: str,
    *,
    all_gates_pass: bool = True,
    baseline_sha256: str = "base_sha",
    validation_metrics: dict[str, Any] | None = None,
) -> tuple[Path, Path, Path, str]:
    exp_dir = tmp_path / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = exp_dir / "candidate_model.pt"
    ckpt_path.write_bytes(f"model_data_{exp_id}".encode())
    ckpt_hash = compute_sha256(ckpt_path)

    eval_path = exp_dir / "eval_decision.json"
    eval_data = {
        "all_gates_pass": all_gates_pass,
        "candidate": {"checkpoint": str(ckpt_path), "sha256": ckpt_hash},
        "baseline": {"checkpoint": "base.pt", "sha256": baseline_sha256},
    }
    eval_path.write_text(json.dumps(eval_data), encoding="utf-8")

    metrics = dict(validation_metrics) if validation_metrics else {"mse": 0.05}

    validation_path = exp_dir / "validation_decision.json"
    validation_data = {
        "candidate": {"checkpoint": str(ckpt_path), "sha256": ckpt_hash},
        "baseline": {"checkpoint": "base.pt", "sha256": baseline_sha256},
        "candidate_metrics": metrics,
    }
    validation_path.write_text(json.dumps(validation_data), encoding="utf-8")
    return ckpt_path, eval_path, validation_path, ckpt_hash


def _write_regression_checkpoint(
    path: Path, *, hidden_dim: int = 8, declared_hidden_dim: int | None = None
) -> Path:
    """Write a loadable active regression checkpoint with the given capacity."""
    import torch

    from scenicdriver.scenic_scorer.regression import ScenicRegressionModel

    model = ScenicRegressionModel(
        vit_dim=4, terrain_dim=2, num_classes=3, hidden_dim=hidden_dim
    )
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "vit_dim": 4,
        "terrain_dim": 2,
        "num_classes": 3,
    }
    if declared_hidden_dim is not None:
        payload["hidden_dim"] = declared_hidden_dim
    torch.save(payload, path)
    return path


def _build_run_env(tmp_path: Path) -> dict[str, Any]:
    """Create registry, handoff, benchmark inputs, and thresholds for main()."""
    reg_dir = tmp_path / "data" / "processed" / "regression"
    reg_dir.mkdir(parents=True, exist_ok=True)
    ckpt = _write_regression_checkpoint(
        reg_dir / "baseline.pt", hidden_dim=8, declared_hidden_dim=8
    )
    reg_file = reg_dir / "model_registry.json"
    reg_file.write_text(
        json.dumps({"active": {"checkpoint": str(ckpt)}}), encoding="utf-8"
    )

    handoff = _handoff(tmp_path / "handoff")

    val_rows = "".join(f"val,img_val_{i}.jpg,{5.0 + i * 0.5}\n" for i in range(5))
    exp_csv = tmp_path / "exp.csv"
    exp_csv.write_text(
        "split,image_path,scenic_human_mean\n" + val_rows, encoding="utf-8"
    )
    ctrl_csv = tmp_path / "ctrl.csv"
    ctrl_csv.write_text("split,image_path,scenic_human_mean\n", encoding="utf-8")
    route_json = tmp_path / "route.json"
    route_json.write_text("{}", encoding="utf-8")
    thresh_json = tmp_path / "thresholds.json"
    thresh_json.write_text(
        json.dumps({"min_expanded_validation_samples": 5}), encoding="utf-8"
    )
    supplemental_annotations = tmp_path / "supplemental_annotations.csv"
    supplemental_annotations.write_text(
        "image_path,scenic_human,skip\nimg_train.jpg,5.0,False\n",
        encoding="utf-8",
    )

    return {
        "handoff": handoff,
        "exp_csv": exp_csv,
        "ctrl_csv": ctrl_csv,
        "route_json": route_json,
        "thresh_json": thresh_json,
        "reg_file": reg_file,
        "baseline_ckpt": ckpt,
        "expanded_benchmark": exp_csv,
        "control_benchmark": ctrl_csv,
        "control_dataset": ctrl_csv,
        "route_qa": route_json,
        "thresholds": thresh_json,
        "supplemental_annotations": supplemental_annotations,
        "supplemental_annotations_sha256": compute_sha256(supplemental_annotations),
        "supplemental_benchmark_sha256": compute_sha256(exp_csv),
    }


def _run_args(
    env: dict[str, Any], run_name: str, *, max_experiments: int = 2
) -> list[str]:
    return [
        "run_active_scenic_autoresearch.py",
        "--handoff",
        str(env["handoff"]),
        "--run-name",
        run_name,
        "--max-experiments",
        str(max_experiments),
        "--expanded-benchmark-csv",
        str(env["exp_csv"]),
        "--control-benchmark-csv",
        str(env["ctrl_csv"]),
        "--control-dataset",
        str(env["ctrl_csv"]),
        "--route-qa-json",
        str(env["route_json"]),
        "--thresholds-json",
        str(env["thresh_json"]),
    ]


def _mock_prepare(
    h_path: Path,
    out_path: Path,
    *,
    supplemental_benchmark_sha256: str | None = None,
) -> dict[str, Any]:
    """Realistic prepare mock: materialize NPZ plus split CSV sidecar."""
    out_path.write_bytes(b"dataset_npz_data")
    split_csv = out_path.parent / "prepared_split.csv"
    split_csv.write_text("split,image_path\n", encoding="utf-8")
    return {
        "schema_version": 1,
        "state": "prepared",
        "dataset_path": str(out_path),
        "dataset_sha256": compute_sha256(out_path),
        "split_path": str(split_csv),
        "split_sha256": compute_sha256(split_csv),
        "handoff_sha256": compute_sha256(h_path),
        "changed_rows": 1,
        "counts": {
            "rows": 6,
            "train": 1,
            "val": 5,
            "test": 0,
            "human": 1,
            "weak": 5,
        },
        "supplemental_benchmark": (
            {
                "path": "supp.csv",
                "sha256": supplemental_benchmark_sha256,
                "expected_sha256": supplemental_benchmark_sha256,
                "rows": 6,
                "train": 1,
                "val": 5,
                "test": 0,
            }
            if supplemental_benchmark_sha256 is not None
            else None
        ),
    }


def _write_completed_candidate(exp_dir: Path) -> Path:
    """Write candidate.pt plus a completed training sidecar for ``exp_dir``."""
    ckpt = exp_dir / "candidate.pt"
    ckpt.write_bytes(f"ckpt_{exp_dir.name}".encode())
    (exp_dir / "training_summary.json").write_text(
        json.dumps({"state": "completed"}), encoding="utf-8"
    )
    return ckpt


def _bound_improvement(candidate_mse: float, improvement: float) -> dict[str, Any]:
    """Validation-artifact fields whose improvement derives from its own MSEs."""
    baseline_mse = candidate_mse + improvement
    return {
        "baseline_metrics": {"mse": baseline_mse},
        "mse_improvement": baseline_mse - candidate_mse,
    }


def _reused_completed_candidate(exp_dir: Path, resume: bool) -> dict[str, Any] | None:
    """Mirror train_active_model's resume reuse of an already completed candidate."""
    ckpt = exp_dir / "candidate.pt"
    summary = exp_dir / "training_summary.json"
    if resume and ckpt.is_file() and summary.is_file():
        if json.loads(summary.read_text(encoding="utf-8")).get("state") == "completed":
            return {
                "state": "completed",
                "candidate_checkpoint": str(ckpt),
                "reused": True,
            }
    return None


def _make_train_mock(train_calls: dict[str, Any]):
    """Train mock writing candidate.pt + completed training summary per exp dir.

    Resume calls that reuse a completed candidate do not count as training.
    """

    def _mock_train(*, dataset_path, split_csv, output_dir, config, resume):
        exp_dir = Path(output_dir)
        reused = _reused_completed_candidate(exp_dir, resume)
        if reused is not None:
            return reused
        exp_name = exp_dir.name
        train_calls[exp_name] = {"resume": resume}
        ckpt = exp_dir / "candidate.pt"
        ckpt.write_bytes(f"candidate_{exp_name}".encode())
        (exp_dir / "training_summary.json").write_text(
            json.dumps({"state": "completed"}), encoding="utf-8"
        )
        return {"state": "completed", "candidate_checkpoint": str(ckpt)}

    return _mock_train


def _make_validation_mock(mse_by_exp: dict[str, float]):
    """Validation mock writing a truthful validation_decision.json per candidate."""

    def _mock_evaluate_candidate_validation(**kwargs: Any) -> dict[str, Any]:
        cand = str(kwargs["candidate_checkpoint"])
        exp_name = Path(cand).parent.name
        mse = float(mse_by_exp.get(exp_name, 0.5))
        payload = {
            "timestamp": "2026-08-09T00:00:00Z",
            "candidate": {"checkpoint": cand, "sha256": compute_sha256(cand)},
            "baseline": {
                "checkpoint": str(kwargs["baseline_checkpoint"]),
                "sha256": compute_sha256(kwargs["baseline_checkpoint"]),
            },
            "candidate_metrics": {
                "samples": 64,
                "mse": mse,
                "mae": mse**0.5,
                "rmse": mse**0.5,
                "r2": 0.9,
                "pearson_corr": 0.95,
                "spearman_corr": 0.94,
            },
            "baseline_metrics": {"mse": mse + 0.1},
            "mse_improvement": (mse + 0.1) - mse,
        }
        out = Path(kwargs["output_path"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload), encoding="utf-8")
        return payload

    return _mock_evaluate_candidate_validation


def _make_stage_two_mock(
    stage_two_calls: list[dict[str, Any]], *, all_gates_pass: bool = True
):
    """Full stage-two mock writing a truthful eval_decision.json for the winner."""

    def _mock_stage_two(**kwargs: Any) -> dict[str, Any]:
        cand = str(kwargs["candidate_checkpoint"])
        stage_two_calls.append({"candidate_checkpoint": cand})
        out = Path(kwargs["output_path"])
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "all_gates_pass": all_gates_pass,
            "candidate": {"checkpoint": cand, "sha256": compute_sha256(cand)},
            "baseline": {"sha256": compute_sha256(kwargs["baseline_checkpoint"])},
            "expanded_human_benchmark": {
                "candidate_metrics": {
                    "samples": 68,
                    "mse": 0.9,
                    "mae": 0.5,
                    "rmse": 0.95,
                    "pearson_corr": 0.9,
                }
            },
        }
        out.write_text(json.dumps(payload), encoding="utf-8")
        return payload

    return _mock_stage_two


def test_resume_loads_only_completed_and_valid_records(tmp_path: Path) -> None:
    ckpt1, eval1, val1, _ = _create_valid_exp_files(
        tmp_path, "exp_01", validation_metrics={"mse": 0.05}
    )
    ckpt3, eval3, val3, _ = _create_valid_exp_files(
        tmp_path, "exp_03", validation_metrics={"mse": 0.07}
    )

    records = [
        {
            "exp_id": "exp_01",
            "status": "completed",
            "candidate_checkpoint": str(ckpt1),
            "eval_decision_path": str(eval1),
            "validation_decision_path": str(val1),
            "validation_metrics": {"mse": 0.05},
            "all_gates_pass": True,
        },
        {"exp_id": "exp_02", "status": "failed"},
        {
            "exp_id": "exp_03",
            "status": "retained",
            "candidate_checkpoint": str(ckpt3),
            "validation_decision_path": str(val3),
            "validation_metrics": {"mse": 0.07},
            "eval_decision_path": str(eval3),
            "all_gates_pass": True,
        },
        {
            "exp_id": "exp_04",
            "status": "completed",
            "candidate_checkpoint": str(tmp_path / "nonexistent.pt"),
            "eval_decision_path": str(eval1),
            "validation_decision_path": str(val1),
            "validation_metrics": {"mse": 0.09},
            "all_gates_pass": True,
        },
    ]
    path = tmp_path / "experiments.jsonl"
    path.write_text(
        "".join(json.dumps(item) + "\n" for item in records), encoding="utf-8"
    )
    completed, all_records = load_existing_experiments(path)
    assert set(completed) == {"exp_01", "exp_03"}
    assert len(all_records) == 4


def test_parse_args_max_seconds_default_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    test_args = [
        "run_active_scenic_autoresearch.py",
        "--expanded-benchmark-csv",
        "exp.csv",
        "--control-benchmark-csv",
        "ctrl.csv",
        "--control-dataset",
        "ctrl.csv",
        "--route-qa-json",
        "route.json",
    ]
    monkeypatch.setattr(sys, "argv", test_args)
    parsed = parse_args()
    assert parsed.max_seconds == 1800.0

    monkeypatch.setattr(
        sys,
        "argv",
        test_args + ["--max-seconds", "-10"],
    )
    with pytest.raises(ValueError, match="must be positive"):
        parse_args()


def test_validate_experiment_record_contract(tmp_path: Path) -> None:
    ckpt, eval_p, val_p, hash_val = _create_valid_exp_files(
        tmp_path, "exp_val", baseline_sha256="expected_base"
    )
    rec = {
        "exp_id": "exp_val",
        "status": "completed",
        "candidate_checkpoint": str(ckpt),
        "eval_decision_path": str(eval_p),
        "validation_decision_path": str(val_p),
        "validation_metrics": {"mse": 0.05},
        "all_gates_pass": True,
    }
    # Legacy 'completed' records lacking validation evidence never bypass validation
    legacy_no_metrics = {k: v for k, v in rec.items() if k != "validation_metrics"}
    assert validate_experiment_record(legacy_no_metrics) is False
    legacy_no_path = {k: v for k, v in rec.items() if k != "validation_decision_path"}
    assert validate_experiment_record(legacy_no_path) is False
    # 'validated' records are reusable with validation evidence alone
    validated_rec = dict(rec, status="validated")
    del validated_rec["eval_decision_path"]
    del validated_rec["all_gates_pass"]
    assert (
        validate_experiment_record(
            validated_rec, expected_baseline_sha256="expected_base"
        )
        is True
    )
    # Validation decision file candidate hash must match the checkpoint
    bad_val_path = tmp_path / "bad_val.json"
    bad_val_path.write_text(
        json.dumps(
            {
                "candidate": {"checkpoint": str(ckpt), "sha256": "wrong_hash"},
                "baseline": {"sha256": "expected_base"},
            }
        ),
        encoding="utf-8",
    )
    bad_val_rec = dict(rec, validation_decision_path=str(bad_val_path))
    assert validate_experiment_record(bad_val_rec) is False
    # Valid
    assert (
        validate_experiment_record(rec, expected_baseline_sha256="expected_base")
        is True
    )
    # Baseline mismatch
    assert (
        validate_experiment_record(rec, expected_baseline_sha256="other_base") is False
    )
    # Gate pass mismatch
    bad_gate_rec = dict(rec, all_gates_pass=False)
    assert (
        validate_experiment_record(
            bad_gate_rec, expected_baseline_sha256="expected_base"
        )
        is False
    )
    # Missing all_gates_pass in rec
    no_gate_rec = {k: v for k, v in rec.items() if k != "all_gates_pass"}
    assert (
        validate_experiment_record(
            no_gate_rec, expected_baseline_sha256="expected_base"
        )
        is False
    )
    # Missing checkpoint file
    bad_ckpt_rec = dict(rec, candidate_checkpoint=str(tmp_path / "missing.pt"))
    assert validate_experiment_record(bad_ckpt_rec) is False
    # Missing eval decision file
    bad_eval_rec = dict(rec, eval_decision_path=str(tmp_path / "missing.json"))
    assert validate_experiment_record(bad_eval_rec) is False

    # Missing all_gates_pass in eval_decision JSON
    no_eval_gate_path = tmp_path / "no_eval_gate.json"
    no_eval_gate_path.write_text(
        json.dumps({"candidate": {"checkpoint": str(ckpt), "sha256": hash_val}}),
        encoding="utf-8",
    )
    no_eval_gate_rec = dict(rec, eval_decision_path=str(no_eval_gate_path))
    assert validate_experiment_record(no_eval_gate_rec) is False

    # Missing baseline mapping in decision JSON
    no_base_path = tmp_path / "no_base.json"
    no_base_path.write_text(
        json.dumps(
            {
                "all_gates_pass": True,
                "candidate": {"checkpoint": str(ckpt), "sha256": hash_val},
            }
        ),
        encoding="utf-8",
    )
    no_base_rec = dict(rec, eval_decision_path=str(no_base_path))
    assert (
        validate_experiment_record(
            no_base_rec, expected_baseline_sha256="expected_base"
        )
        is False
    )

    # Empty baseline sha in decision JSON
    empty_base_path = tmp_path / "empty_base.json"
    empty_base_path.write_text(
        json.dumps(
            {
                "all_gates_pass": True,
                "candidate": {"checkpoint": str(ckpt), "sha256": hash_val},
                "baseline": {"sha256": ""},
            }
        ),
        encoding="utf-8",
    )
    empty_base_rec = dict(rec, eval_decision_path=str(empty_base_path))
    assert (
        validate_experiment_record(
            empty_base_rec, expected_baseline_sha256="expected_base"
        )
        is False
    )


def test_validate_experiment_record_binds_mse_improvement_to_artifact(
    tmp_path: Path,
) -> None:
    ckpt, _, val_p, _ = _create_valid_exp_files(
        tmp_path, "exp_imp", validation_metrics={"mse": 0.3}
    )
    artifact = json.loads(val_p.read_text(encoding="utf-8"))
    artifact.update(_bound_improvement(0.3, 0.1))
    val_p.write_text(json.dumps(artifact), encoding="utf-8")
    rec = {
        "exp_id": "exp_imp",
        "status": "validated",
        "candidate_checkpoint": str(ckpt),
        "validation_decision_path": str(val_p),
        "validation_metrics": {"mse": 0.3},
        "mse_improvement": artifact["mse_improvement"],
    }
    assert validate_experiment_record(rec) is True

    # A resumed record cannot claim more improvement than its artifact shows.
    assert validate_experiment_record(dict(rec, mse_improvement=0.5)) is False

    # The artifact's own improvement must derive from its baseline/candidate MSE.
    artifact["baseline_metrics"]["mse"] = 0.9
    val_p.write_text(json.dumps(artifact), encoding="utf-8")
    assert validate_experiment_record(rec) is False


def test_validate_experiment_record_rejects_tampered_validation_metrics(
    tmp_path: Path,
) -> None:
    metrics = {
        "samples": 64,
        "mse": 0.05,
        "mae": 0.22,
        "rmse": 0.22,
        "pearson_corr": 0.9,
        "spearman_corr": 0.88,
    }
    ckpt, eval_p, val_p, _ = _create_valid_exp_files(
        tmp_path, "exp_tamper", validation_metrics=metrics
    )
    rec = {
        "exp_id": "exp_tamper",
        "status": "completed",
        "candidate_checkpoint": str(ckpt),
        "eval_decision_path": str(eval_p),
        "validation_decision_path": str(val_p),
        "validation_metrics": dict(metrics),
        "all_gates_pass": True,
    }
    # Untampered record passes: JSONL metrics exactly match the artifact.
    assert validate_experiment_record(rec) is True

    # Tampered JSONL mse no longer equals the decision artifact.
    tampered_mse = dict(rec, validation_metrics=dict(metrics, mse=0.01))
    assert validate_experiment_record(tampered_mse) is False

    # Tampered JSONL pearson_corr no longer equals the decision artifact.
    tampered_corr = dict(rec, validation_metrics=dict(metrics, pearson_corr=0.99))
    assert validate_experiment_record(tampered_corr) is False

    # Missing selection key in the record (artifact-backed samples stripped).
    missing_samples = dict(
        rec,
        validation_metrics={k: v for k, v in metrics.items() if k != "samples"},
    )
    assert validate_experiment_record(missing_samples) is False

    # Missing selection key in the decision artifact (stale artifact).
    stale_val_path = tmp_path / "stale_val.json"
    stale_val_path.write_text(
        json.dumps(
            {
                "candidate": {
                    "checkpoint": str(ckpt),
                    "sha256": compute_sha256(ckpt),
                },
                "baseline": {"sha256": "base_sha"},
                "candidate_metrics": {
                    k: v for k, v in metrics.items() if k != "pearson_corr"
                },
            }
        ),
        encoding="utf-8",
    )
    stale_rec = dict(rec, validation_decision_path=str(stale_val_path))
    assert validate_experiment_record(stale_rec) is False

    # Decision artifact without candidate_metrics entirely (missing evidence).
    no_metrics_path = tmp_path / "no_metrics_val.json"
    no_metrics_path.write_text(
        json.dumps(
            {
                "candidate": {
                    "checkpoint": str(ckpt),
                    "sha256": compute_sha256(ckpt),
                },
                "baseline": {"sha256": "base_sha"},
            }
        ),
        encoding="utf-8",
    )
    no_metrics_rec = dict(rec, validation_decision_path=str(no_metrics_path))
    assert validate_experiment_record(no_metrics_rec) is False

    # Tampered artifact metrics (stale artifact with rewritten mse).
    tampered_artifact_path = tmp_path / "tampered_artifact_val.json"
    tampered_artifact_path.write_text(
        json.dumps(
            {
                "candidate": {
                    "checkpoint": str(ckpt),
                    "sha256": compute_sha256(ckpt),
                },
                "baseline": {"sha256": "base_sha"},
                "candidate_metrics": dict(metrics, mse=0.09),
            }
        ),
        encoding="utf-8",
    )
    tampered_artifact_rec = dict(
        rec, validation_decision_path=str(tampered_artifact_path)
    )
    assert validate_experiment_record(tampered_artifact_rec) is False


def test_validate_experiment_record_rejects_nonfinite_metrics(
    tmp_path: Path,
) -> None:
    base_metrics = {
        "samples": 64,
        "mse": 0.05,
        "mae": 0.22,
        "rmse": 0.22,
        "pearson_corr": 0.9,
        "spearman_corr": 0.88,
    }
    ckpt, eval_p, val_p, _ = _create_valid_exp_files(
        tmp_path, "exp_finite", validation_metrics=dict(base_metrics)
    )
    rec = {
        "exp_id": "exp_finite",
        "status": "completed",
        "candidate_checkpoint": str(ckpt),
        "eval_decision_path": str(eval_p),
        "validation_decision_path": str(val_p),
        "validation_metrics": dict(base_metrics),
        "all_gates_pass": True,
    }
    assert validate_experiment_record(rec) is True

    # NaN mse in the record is never usable selection evidence.
    nan_mse = dict(rec, validation_metrics=dict(base_metrics, mse=float("nan")))
    assert validate_experiment_record(nan_mse) is False

    # Infinite mse in the record is rejected.
    inf_mse = dict(rec, validation_metrics=dict(base_metrics, mse=float("inf")))
    assert validate_experiment_record(inf_mse) is False

    # Non-finite mae (present selection metric) is rejected.
    nan_mae = dict(rec, validation_metrics=dict(base_metrics, mae=float("nan")))
    assert validate_experiment_record(nan_mae) is False

    # Non-finite samples count is rejected.
    nan_samples = dict(rec, validation_metrics=dict(base_metrics, samples=float("nan")))
    assert validate_experiment_record(nan_samples) is False

    # Non-finite pearson correlation is rejected.
    inf_corr = dict(
        rec,
        validation_metrics=dict(base_metrics, pearson_corr=float("inf")),
    )
    assert validate_experiment_record(inf_corr) is False

    # Non-finite artifact candidate_metrics value is rejected even when the
    # record itself is finite (NaN != NaN makes the equality check fail).
    nan_artifact_path = tmp_path / "nan_artifact_val.json"
    nan_artifact_path.write_text(
        json.dumps(
            {
                "candidate": {
                    "checkpoint": str(ckpt),
                    "sha256": compute_sha256(ckpt),
                },
                "baseline": {"sha256": "base_sha"},
                "candidate_metrics": dict(base_metrics, mse=float("nan")),
            }
        ),
        encoding="utf-8",
    )
    nan_artifact_rec = dict(rec, validation_decision_path=str(nan_artifact_path))
    assert validate_experiment_record(nan_artifact_rec) is False

    # 'validated' records with finite matching metrics remain reusable.
    validated_rec = dict(rec, status="validated")
    del validated_rec["eval_decision_path"]
    del validated_rec["all_gates_pass"]
    assert validate_experiment_record(validated_rec) is True


def test_string_gates_are_not_reusable(tmp_path: Path) -> None:
    ckpt, eval_p, val_p, hash_val = _create_valid_exp_files(
        tmp_path, "exp_str_gate", baseline_sha256="expected_base"
    )
    rec = {
        "exp_id": "exp_str_gate",
        "status": "completed",
        "candidate_checkpoint": str(ckpt),
        "eval_decision_path": str(eval_p),
        "validation_decision_path": str(val_p),
        "validation_metrics": {"mse": 0.05},
        "all_gates_pass": True,
    }

    str_gate_rec = dict(rec, all_gates_pass="false")
    assert (
        validate_experiment_record(
            str_gate_rec, expected_baseline_sha256="expected_base"
        )
        is False
    )

    str_eval_path = tmp_path / "str_eval.json"
    str_eval_path.write_text(
        json.dumps(
            {
                "all_gates_pass": "false",
                "candidate": {"checkpoint": str(ckpt), "sha256": hash_val},
                "baseline": {"sha256": "expected_base"},
            }
        ),
        encoding="utf-8",
    )
    str_eval_rec = dict(rec, eval_decision_path=str(str_eval_path))
    assert (
        validate_experiment_record(
            str_eval_rec, expected_baseline_sha256="expected_base"
        )
        is False
    )


def test_candidate_ladder_is_bounded_and_deterministic() -> None:
    from scripts.modeling.run_active_scenic_autoresearch import ActiveTrainingConfig

    config = ActiveTrainingConfig(seed=7)
    ladder = build_candidate_ladder(config, 3)
    assert [item["exp_id"] for item in ladder] == [
        "exp_01_baseline_control",
        "exp_02_region_balanced",
        "exp_03_robust_huber_loss",
    ]


def test_resolve_registry_checkpoint_prefers_existing_and_reports_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)
    registry_dir = tmp_path / "data" / "processed" / "regression"
    registry_dir.mkdir(parents=True)
    registry = registry_dir / "model_registry.json"
    registry.write_text("{}", encoding="utf-8")

    # Registry-relative checkpoints/<sha>.pt resolves via the registry directory
    sha = "ab" * 32
    reg_ckpt = registry_dir / "checkpoints" / f"{sha}.pt"
    reg_ckpt.parent.mkdir(parents=True)
    reg_ckpt.write_bytes(b"checkpoint")

    def resolved(value: str) -> Path:
        return mod._resolve_registry_checkpoint(registry, value).resolve()

    assert resolved(f"checkpoints/{sha}.pt") == reg_ckpt.resolve()

    # Project-root-relative models/... resolves via the working directory
    model_ckpt = tmp_path / "models" / "baseline.pt"
    model_ckpt.parent.mkdir(parents=True)
    model_ckpt.write_bytes(b"model")
    assert resolved("models/baseline.pt") == model_ckpt.resolve()

    # When multiple candidates exist, the earliest in the ordered list wins
    # (value as-is first, then registry-relative, then working-directory)
    both_ckpt = tmp_path / "checkpoints" / f"{sha}.pt"
    both_ckpt.parent.mkdir(parents=True)
    both_ckpt.write_bytes(b"other")
    assert resolved(f"checkpoints/{sha}.pt") == both_ckpt.resolve()

    # Registry-relative still resolves when no working-directory copy exists
    both_ckpt.unlink()
    assert resolved(f"checkpoints/{sha}.pt") == reg_ckpt.resolve()

    # Missing checkpoint reports every tried candidate
    with pytest.raises(FileNotFoundError, match="tried:"):
        mod._resolve_registry_checkpoint(registry, "checkpoints/missing.pt")


def test_command_sanitization_redacts_secrets() -> None:
    rendered = sanitize_command("train --api_key=secret-value --device=cpu")
    assert "secret-value" not in rendered
    assert "api_key=[REDACTED]" in rendered


def test_deadline_guard_raises_on_timeout() -> None:
    with pytest.raises(DeadlineExceededError):
        with deadline_guard(0.05):
            time.sleep(0.2)


def test_deadline_guard_allows_fast_execution() -> None:
    with deadline_guard(1.0):
        pass


def test_deadline_guard_raises_immediately_if_expired() -> None:
    with pytest.raises(DeadlineExceededError):
        with deadline_guard(0.0):
            pass


def test_parse_args_validates_run_name(monkeypatch: pytest.MonkeyPatch) -> None:
    test_args = [
        "run_active_scenic_autoresearch.py",
        "--run-name",
        "valid_run_1",
        "--expanded-benchmark-csv",
        "exp.csv",
        "--control-benchmark-csv",
        "ctrl.csv",
        "--control-dataset",
        "ctrl.csv",
        "--route-qa-json",
        "route.json",
    ]
    monkeypatch.setattr(sys, "argv", test_args)
    parsed = parse_args()
    assert parsed.run_name == "valid_run_1"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_active_scenic_autoresearch.py",
            "--run-name",
            "../traversal_run",
            "--expanded-benchmark-csv",
            "exp.csv",
            "--control-benchmark-csv",
            "ctrl.csv",
            "--control-dataset",
            "ctrl.csv",
            "--route-qa-json",
            "route.json",
        ],
    )
    with pytest.raises(ValueError, match="traversal"):
        parse_args()


def test_experiment_digest_changes_on_config_or_input_change() -> None:
    d1 = compute_experiment_digest(
        exp_id="exp_01",
        config={"seed": 42, "lr": 1e-4},
        handoff_sha256="h1",
        dataset_sha256="d1",
        control_dataset_sha256="control-dataset",
        expanded_benchmark_sha256="eb1",
        control_benchmark_sha256="cb1",
        route_qa_sha256="rq1",
        baseline_checkpoint_sha256="base1",
    )
    d2 = compute_experiment_digest(
        exp_id="exp_01",
        config={"seed": 43, "lr": 1e-4},
        handoff_sha256="h1",
        dataset_sha256="d1",
        control_dataset_sha256="control-dataset",
        expanded_benchmark_sha256="eb1",
        control_benchmark_sha256="cb1",
        route_qa_sha256="rq1",
        baseline_checkpoint_sha256="base1",
    )
    assert d1 != d2


def test_resume_rejects_mismatched_input_digest(tmp_path: Path) -> None:
    ckpt, eval_p, val_p, _ = _create_valid_exp_files(tmp_path, "exp_dig")
    rec = {
        "exp_id": "exp_dig",
        "status": "completed",
        "candidate_checkpoint": str(ckpt),
        "eval_decision_path": str(eval_p),
        "validation_decision_path": str(val_p),
        "validation_metrics": {"mse": 0.05},
        "all_gates_pass": True,
        "input_digest": "correct_digest_123",
    }
    path = tmp_path / "experiments.jsonl"
    path.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    completed_map, _ = load_existing_experiments(
        path, expected_input_digests={"exp_dig": "correct_digest_123"}
    )
    assert "exp_dig" in completed_map

    completed_map_mismatch, _ = load_existing_experiments(
        path, expected_input_digests={"exp_dig": "different_digest_456"}
    )
    assert "exp_dig" not in completed_map_mismatch


def test_run_dir_isolation_rejects_clobbering_without_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)

    run_dir = tmp_path / "data" / "processed" / "modeling_autoresearch" / "isolated_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_manifest.json").write_text("{}", encoding="utf-8")

    handoff = _handoff(tmp_path / "handoff")

    exp_csv = tmp_path / "exp.csv"
    exp_csv.write_text("header", encoding="utf-8")
    ctrl_csv = tmp_path / "ctrl.csv"
    ctrl_csv.write_text("header", encoding="utf-8")
    route_json = tmp_path / "route.json"
    route_json.write_text("{}", encoding="utf-8")

    test_args = [
        "run_active_scenic_autoresearch.py",
        "--handoff",
        str(handoff),
        "--run-name",
        "isolated_run",
        "--expanded-benchmark-csv",
        str(exp_csv),
        "--control-benchmark-csv",
        str(ctrl_csv),
        "--control-dataset",
        str(ctrl_csv),
        "--route-qa-json",
        str(route_json),
    ]
    monkeypatch.setattr(sys, "argv", test_args)

    with pytest.raises(FileExistsError, match="already exists with run artifacts"):
        mod.main()


def test_dry_run_never_creates_prepared_dataset_npz(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)

    reg_dir = tmp_path / "data" / "processed" / "regression"
    reg_dir.mkdir(parents=True, exist_ok=True)
    ckpt = reg_dir / "baseline.pt"
    ckpt.write_bytes(b"baseline_checkpoint_data")
    reg_file = reg_dir / "model_registry.json"
    reg_file.write_text(
        json.dumps({"active": {"checkpoint": str(ckpt)}}), encoding="utf-8"
    )

    handoff = _handoff(tmp_path / "handoff")

    exp_csv = tmp_path / "exp.csv"
    exp_csv.write_text("header", encoding="utf-8")
    ctrl_csv = tmp_path / "ctrl.csv"
    ctrl_csv.write_text("header", encoding="utf-8")
    route_json = tmp_path / "route.json"
    route_json.write_text("{}", encoding="utf-8")

    test_args = [
        "run_active_scenic_autoresearch.py",
        "--handoff",
        str(handoff),
        "--run-name",
        "dry_run_test",
        "--dry-run",
        "--expanded-benchmark-csv",
        str(exp_csv),
        "--control-benchmark-csv",
        str(ctrl_csv),
        "--control-dataset",
        str(ctrl_csv),
        "--route-qa-json",
        str(route_json),
    ]
    monkeypatch.setattr(sys, "argv", test_args)

    with pytest.raises(SystemExit) as exc_info:
        mod.main()

    assert exc_info.value.code == 0

    run_dir = tmp_path / "data" / "processed" / "modeling_autoresearch" / "dry_run_test"
    assert (run_dir / "run_manifest.json").exists()
    assert (run_dir / "experiments.jsonl").exists()
    assert not (run_dir / "prepared_dataset.npz").exists()


def test_determine_aggregate_run_state() -> None:
    recs_completed = [{"status": "completed"}, {"status": "completed"}]
    assert determine_aggregate_run_state(recs_completed, 2) == "completed"

    recs_stopped = [{"status": "completed"}, {"status": "stopped"}]
    assert determine_aggregate_run_state(recs_stopped, 2) == "timed_out"

    assert determine_aggregate_run_state(recs_completed, 5) == "timed_out"
    assert (
        determine_aggregate_run_state(recs_completed, 2, timed_out=True) == "timed_out"
    )

    recs_failed = [{"status": "completed"}, {"status": "failed"}]
    assert determine_aggregate_run_state(recs_failed, 2) == "failed"

    recs_paused = [{"status": "completed"}, {"status": "paused"}]
    assert determine_aggregate_run_state(recs_paused, 2) == "paused"

    recs_validated = [{"status": "validated"}, {"status": "completed"}]
    assert determine_aggregate_run_state(recs_validated, 2) == "completed"
    recs_validated_paused = [{"status": "validated"}, {"status": "paused"}]
    assert determine_aggregate_run_state(recs_validated_paused, 2) == "paused"


def test_is_valid_resumable_experiment_follows_authoritative_resume_checkpoint(
    tmp_path: Path,
) -> None:
    exp_dir = tmp_path / "exp_01"
    assert not is_valid_resumable_experiment(exp_dir)

    exp_dir.mkdir(parents=True, exist_ok=True)
    resume_pt = exp_dir / "resume.pt"
    summary_json = exp_dir / "training_summary.json"
    candidate_pt = exp_dir / "candidate.pt"

    # A paused sidecar without a committed generation is not resumable.
    summary_json.write_text(json.dumps({"state": "paused"}), encoding="utf-8")
    assert not is_valid_resumable_experiment(exp_dir)

    # Hard kill after the generation commit, before sidecar publication:
    # resume.pt alone is authoritative and recoverable.
    summary_json.unlink()
    resume_pt.write_bytes(b"generation")
    assert is_valid_resumable_experiment(exp_dir)

    # A stale or torn sidecar does not veto the committed generation;
    # train_active_model performs the real validation.
    summary_json.write_text("{torn", encoding="utf-8")
    assert is_valid_resumable_experiment(exp_dir)
    summary_json.write_text(json.dumps({"state": "paused"}), encoding="utf-8")
    assert is_valid_resumable_experiment(exp_dir)

    # Failure admission belongs to train_active_model: the sidecar may refer
    # to an older run and must never force fresh checkpoint replacement.
    summary_json.write_text(json.dumps({"state": "failed"}), encoding="utf-8")
    assert is_valid_resumable_experiment(exp_dir)

    # Without resume.pt only a completed sidecar plus its candidate qualifies.
    resume_pt.unlink()
    summary_json.write_text(json.dumps({"state": "completed"}), encoding="utf-8")
    assert not is_valid_resumable_experiment(exp_dir)
    candidate_pt.write_bytes(b"candidate")
    assert is_valid_resumable_experiment(exp_dir)


@pytest.mark.parametrize(
    "sidecar", ["missing", "outdated", "superseded_failed", "same_run_failed"]
)
def test_resume_generation_admission_survives_stale_sidecar(
    tmp_path: Path, sidecar: str
) -> None:
    import dataclasses

    import numpy as np

    from scenicdriver.scenic_scorer.active_training import (
        ActiveTrainingError,
        train_active_model,
    )

    dataset = tmp_path / "prepared.npz"
    splits = tmp_path / "splits.csv"
    np.savez(
        dataset,
        vit_embeddings=np.ones((4, 2), dtype=np.float32),
        terrain_features=np.ones((4, 1), dtype=np.float32),
        class_logits=np.ones((4, 2), dtype=np.float32),
        scenic_scores=np.array([2, 4, 6, 8], dtype=np.float32),
        sample_weights=np.ones(4, dtype=np.float32),
        image_paths=np.array(["a", "b", "c", "d"]),
        label_sources=np.array(["human"] * 4),
        regions=np.array(["region"] * 4),
        splits=np.array(["train", "train", "val", "test"]),
    )
    splits.write_text(
        "image_path,split\na,train\nb,train\nc,val\nd,test\n", encoding="utf-8"
    )
    output = tmp_path / "experiment"
    config = ActiveTrainingConfig(
        epochs=1, batch_size=1, hidden_dim=8, max_steps=1, device="cpu"
    )
    paused = train_active_model(dataset, splits, output, config)
    assert paused["state"] == "paused"
    summary_path = output / "training_summary.json"
    if sidecar == "missing":
        summary_path.unlink()
    else:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if sidecar == "outdated":
            summary["resume_generation"] -= 1
        else:
            summary["state"] = "failed"
            if sidecar == "superseded_failed":
                summary["run_id"] = "superseded-run"
        summary_path.write_text(json.dumps(summary), encoding="utf-8")

    # Eligibility must delegate to the authoritative generation, not start
    # fresh and overwrite it because a superseded sidecar records a failure.
    assert is_valid_resumable_experiment(output)
    resumed_config = dataclasses.replace(config, max_steps=8)
    if sidecar == "same_run_failed":
        with pytest.raises(ActiveTrainingError, match="failed training run"):
            train_active_model(dataset, splits, output, resumed_config, resume=True)
    else:
        resumed = train_active_model(
            dataset, splits, output, resumed_config, resume=True
        )
        assert resumed["state"] == "completed"
        assert resumed["run_id"] == paused["run_id"]
        assert resumed["global_step"] == 2


def test_resume_passes_resume_false_to_fresh_later_experiments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)

    reg_dir = tmp_path / "data" / "processed" / "regression"
    reg_dir.mkdir(parents=True, exist_ok=True)
    ckpt = reg_dir / "baseline.pt"
    ckpt.write_bytes(b"baseline_checkpoint_data")
    reg_file = reg_dir / "model_registry.json"
    reg_file.write_text(
        json.dumps({"active": {"checkpoint": str(ckpt)}}), encoding="utf-8"
    )

    handoff = _handoff(tmp_path / "handoff")

    exp_csv = tmp_path / "exp.csv"
    exp_csv.write_text("header", encoding="utf-8")
    ctrl_csv = tmp_path / "ctrl.csv"
    ctrl_csv.write_text("header", encoding="utf-8")
    route_json = tmp_path / "route.json"
    route_json.write_text("{}", encoding="utf-8")
    thresh_json = tmp_path / "thresholds.json"
    thresh_json.write_text("{}", encoding="utf-8")

    run_dir = (
        tmp_path / "data" / "processed" / "modeling_autoresearch" / "run_resume_test"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "run_name": "run_resume_test",
        "created_at": "2026-08-04T00:00:00Z",
        "stage1_handoff_path": str(handoff),
        "stage1_handoff_sha256": compute_sha256(handoff),
        "baseline_registry_path": str(reg_file),
        "baseline_registry_sha256": compute_sha256(reg_file),
        "baseline_checkpoint_path": str(ckpt),
        "baseline_checkpoint_sha256": compute_sha256(ckpt),
        "expanded_benchmark_sha256": compute_sha256(exp_csv),
        "control_benchmark_sha256": compute_sha256(ctrl_csv),
        "control_dataset_sha256": compute_sha256(ctrl_csv),
        "route_qa_sha256": compute_sha256(route_json),
        "thresholds_sha256": compute_sha256(thresh_json),
        "dry_run": False,
        "promote_requested": False,
        "mode": "standard",
        "config": {
            "seed": 42,
            "device": "cpu",
            "max_experiments": 2,
            "max_steps": None,
            "max_seconds": 1800.0,
            "expanded_benchmark_csv": str(exp_csv),
            "control_benchmark_csv": str(ctrl_csv),
            "control_dataset": str(ctrl_csv),
            "route_qa_json": str(route_json),
            "thresholds_json": str(thresh_json),
        },
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    exp01_dir = run_dir / "exp_01_baseline_control"
    exp01_dir.mkdir(parents=True, exist_ok=True)
    (exp01_dir / "resume.pt").write_bytes(b"checkpoint_state")
    (exp01_dir / "training_summary.json").write_text(
        json.dumps({"state": "paused"}), encoding="utf-8"
    )

    dataset_npz = run_dir / "prepared_dataset.npz"
    write_prepared_dataset_manifest(
        run_dir / "prepared_dataset_manifest.json",
        mode="standard",
        run_name="run_resume_test",
        handoff_sha256=compute_sha256(handoff),
        supplemental_benchmark_sha256=None,
        dataset_info=_mock_prepare(handoff, dataset_npz),
    )

    def _no_preparation(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise AssertionError("verified prepared dataset must be reused on resume")

    monkeypatch.setattr(mod, "prepare_active_dataset", _no_preparation)

    train_resume_calls: dict[str, bool] = {}

    def mock_train_active_model(*, dataset_path, split_csv, output_dir, config, resume):
        exp_name = Path(output_dir).name
        train_resume_calls[exp_name] = resume
        return {
            "state": "completed",
            "candidate_checkpoint": str(Path(output_dir) / "candidate.pt"),
        }

    monkeypatch.setattr(mod, "train_active_model", mock_train_active_model)

    def mock_evaluate_stage_two(**kwargs):
        return {
            "all_gates_pass": True,
            "expanded_human_benchmark": {
                "candidate_metrics": {"mae": 0.1, "rmse": 0.2, "pearson_corr": 0.9}
            },
        }

    monkeypatch.setattr(mod, "evaluate_stage_two", mock_evaluate_stage_two)
    monkeypatch.setattr(mod, "evaluate_candidate_validation", _make_validation_mock({}))

    thresh_json = tmp_path / "thresholds.json"
    thresh_json.write_text("{}", encoding="utf-8")

    test_args = [
        "run_active_scenic_autoresearch.py",
        "--handoff",
        str(handoff),
        "--run-name",
        "run_resume_test",
        "--resume",
        "--max-experiments",
        "2",
        "--expanded-benchmark-csv",
        str(exp_csv),
        "--control-benchmark-csv",
        str(ctrl_csv),
        "--control-dataset",
        str(ctrl_csv),
        "--route-qa-json",
        str(route_json),
        "--thresholds-json",
        str(thresh_json),
    ]

    monkeypatch.setattr(sys, "argv", test_args)
    mod.main()

    assert train_resume_calls.get("exp_01_baseline_control") is True
    assert train_resume_calls.get("exp_02_region_balanced") is False


def test_resume_rejects_changed_material_config_or_input_without_manifest_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)

    reg_dir = tmp_path / "data" / "processed" / "regression"
    reg_dir.mkdir(parents=True, exist_ok=True)
    ckpt = reg_dir / "baseline.pt"
    ckpt.write_bytes(b"baseline_checkpoint_data")
    reg_file = reg_dir / "model_registry.json"
    reg_file.write_text(
        json.dumps({"active": {"checkpoint": str(ckpt)}}), encoding="utf-8"
    )

    handoff = _handoff(tmp_path / "handoff")
    exp_csv = tmp_path / "exp.csv"
    exp_csv.write_text("header", encoding="utf-8")
    ctrl_csv = tmp_path / "ctrl.csv"
    ctrl_csv.write_text("header", encoding="utf-8")
    route_json = tmp_path / "route.json"
    route_json.write_text("{}", encoding="utf-8")

    init_args = [
        "run_active_scenic_autoresearch.py",
        "--handoff",
        str(handoff),
        "--run-name",
        "test_reject_drift",
        "--dry-run",
        "--seed",
        "42",
        "--expanded-benchmark-csv",
        str(exp_csv),
        "--control-benchmark-csv",
        str(ctrl_csv),
        "--control-dataset",
        str(ctrl_csv),
        "--route-qa-json",
        str(route_json),
    ]
    monkeypatch.setattr(sys, "argv", init_args)

    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code == 0

    run_dir = (
        tmp_path / "data" / "processed" / "modeling_autoresearch" / "test_reject_drift"
    )
    manifest_path = run_dir / "run_manifest.json"
    original_manifest_text = manifest_path.read_text(encoding="utf-8")

    resume_changed_seed_args = [
        "run_active_scenic_autoresearch.py",
        "--handoff",
        str(handoff),
        "--run-name",
        "test_reject_drift",
        "--resume",
        "--seed",
        "999",
        "--expanded-benchmark-csv",
        str(exp_csv),
        "--control-benchmark-csv",
        str(ctrl_csv),
        "--control-dataset",
        str(ctrl_csv),
        "--route-qa-json",
        str(route_json),
    ]
    monkeypatch.setattr(sys, "argv", resume_changed_seed_args)

    with pytest.raises(
        ValueError, match="manifest validation failed|config.seed mismatch"
    ):
        mod.main()

    assert manifest_path.read_text(encoding="utf-8") == original_manifest_text

    exp_csv.write_text("header_modified_data", encoding="utf-8")

    resume_changed_input_args = [
        "run_active_scenic_autoresearch.py",
        "--handoff",
        str(handoff),
        "--run-name",
        "test_reject_drift",
        "--resume",
        "--seed",
        "42",
        "--expanded-benchmark-csv",
        str(exp_csv),
        "--control-benchmark-csv",
        str(ctrl_csv),
        "--control-dataset",
        str(ctrl_csv),
        "--route-qa-json",
        str(route_json),
    ]
    monkeypatch.setattr(sys, "argv", resume_changed_input_args)

    with pytest.raises(
        ValueError,
        match="manifest validation failed|expanded_benchmark_sha256 mismatch",
    ):
        mod.main()

    assert manifest_path.read_text(encoding="utf-8") == original_manifest_text


def test_resume_allows_varying_max_seconds_timing_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)

    reg_dir = tmp_path / "data" / "processed" / "regression"
    reg_dir.mkdir(parents=True, exist_ok=True)
    ckpt = reg_dir / "baseline.pt"
    ckpt.write_bytes(b"baseline_checkpoint_data")
    reg_file = reg_dir / "model_registry.json"
    reg_file.write_text(
        json.dumps({"active": {"checkpoint": str(ckpt)}}), encoding="utf-8"
    )

    handoff = _handoff(tmp_path / "handoff")
    exp_csv = tmp_path / "exp.csv"
    exp_csv.write_text("header", encoding="utf-8")
    ctrl_csv = tmp_path / "ctrl.csv"
    ctrl_csv.write_text("header", encoding="utf-8")
    route_json = tmp_path / "route.json"
    route_json.write_text("{}", encoding="utf-8")

    init_args = [
        "run_active_scenic_autoresearch.py",
        "--handoff",
        str(handoff),
        "--run-name",
        "test_timing_budget",
        "--dry-run",
        "--max-seconds",
        "1000",
        "--expanded-benchmark-csv",
        str(exp_csv),
        "--control-benchmark-csv",
        str(ctrl_csv),
        "--control-dataset",
        str(ctrl_csv),
        "--route-qa-json",
        str(route_json),
    ]
    monkeypatch.setattr(sys, "argv", init_args)

    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code == 0

    run_dir = (
        tmp_path / "data" / "processed" / "modeling_autoresearch" / "test_timing_budget"
    )
    manifest_path = run_dir / "run_manifest.json"
    original_manifest_text = manifest_path.read_text(encoding="utf-8")

    resume_timing_args = [
        "run_active_scenic_autoresearch.py",
        "--handoff",
        str(handoff),
        "--run-name",
        "test_timing_budget",
        "--dry-run",
        "--resume",
        "--max-seconds",
        "3600",
        "--expanded-benchmark-csv",
        str(exp_csv),
        "--control-benchmark-csv",
        str(ctrl_csv),
        "--control-dataset",
        str(ctrl_csv),
        "--route-qa-json",
        str(route_json),
    ]
    monkeypatch.setattr(sys, "argv", resume_timing_args)

    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code == 0

    assert manifest_path.read_text(encoding="utf-8") == original_manifest_text


def test_resume_requires_existing_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)

    reg_dir = tmp_path / "data" / "processed" / "regression"
    reg_dir.mkdir(parents=True, exist_ok=True)
    ckpt = reg_dir / "baseline.pt"
    ckpt.write_bytes(b"baseline_checkpoint_data")
    reg_file = reg_dir / "model_registry.json"
    reg_file.write_text(
        json.dumps({"active": {"checkpoint": str(ckpt)}}), encoding="utf-8"
    )

    handoff = _handoff(tmp_path / "handoff")
    exp_csv = tmp_path / "exp.csv"
    exp_csv.write_text("header", encoding="utf-8")
    ctrl_csv = tmp_path / "ctrl.csv"
    ctrl_csv.write_text("header", encoding="utf-8")
    route_json = tmp_path / "route.json"
    route_json.write_text("{}", encoding="utf-8")

    run_dir = (
        tmp_path
        / "data"
        / "processed"
        / "modeling_autoresearch"
        / "missing_manifest_run"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "experiments.jsonl").write_text("", encoding="utf-8")

    resume_args = [
        "run_active_scenic_autoresearch.py",
        "--handoff",
        str(handoff),
        "--run-name",
        "missing_manifest_run",
        "--resume",
        "--expanded-benchmark-csv",
        str(exp_csv),
        "--control-benchmark-csv",
        str(ctrl_csv),
        "--control-dataset",
        str(ctrl_csv),
        "--route-qa-json",
        str(route_json),
    ]
    monkeypatch.setattr(sys, "argv", resume_args)

    with pytest.raises(FileNotFoundError, match="run manifest missing"):
        mod.main()


def test_resume_rejects_deleted_manifest_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)

    reg_dir = tmp_path / "data" / "processed" / "regression"
    reg_dir.mkdir(parents=True, exist_ok=True)
    ckpt = reg_dir / "baseline.pt"
    ckpt.write_bytes(b"baseline_checkpoint_data")
    reg_file = reg_dir / "model_registry.json"
    reg_file.write_text(
        json.dumps({"active": {"checkpoint": str(ckpt)}}), encoding="utf-8"
    )

    handoff = _handoff(tmp_path / "handoff")
    exp_csv = tmp_path / "exp.csv"
    exp_csv.write_text("header", encoding="utf-8")
    ctrl_csv = tmp_path / "ctrl.csv"
    ctrl_csv.write_text("header", encoding="utf-8")
    route_json = tmp_path / "route.json"
    route_json.write_text("{}", encoding="utf-8")

    init_args = [
        "run_active_scenic_autoresearch.py",
        "--handoff",
        str(handoff),
        "--run-name",
        "test_del_keys",
        "--dry-run",
        "--expanded-benchmark-csv",
        str(exp_csv),
        "--control-benchmark-csv",
        str(ctrl_csv),
        "--control-dataset",
        str(ctrl_csv),
        "--route-qa-json",
        str(route_json),
    ]
    monkeypatch.setattr(sys, "argv", init_args)

    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code == 0

    run_dir = (
        tmp_path / "data" / "processed" / "modeling_autoresearch" / "test_del_keys"
    )
    manifest_path = run_dir / "run_manifest.json"

    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest_data["config"]["seed"]
    corrupted_text = json.dumps(manifest_data)
    manifest_path.write_text(corrupted_text, encoding="utf-8")

    resume_args = [
        "run_active_scenic_autoresearch.py",
        "--handoff",
        str(handoff),
        "--run-name",
        "test_del_keys",
        "--resume",
        "--expanded-benchmark-csv",
        str(exp_csv),
        "--control-benchmark-csv",
        str(ctrl_csv),
        "--control-dataset",
        str(ctrl_csv),
        "--route-qa-json",
        str(route_json),
    ]
    monkeypatch.setattr(sys, "argv", resume_args)

    with pytest.raises(
        ValueError,
        match="manifest validation failed|missing config key in manifest: seed",
    ):
        mod.main()

    assert manifest_path.read_text(encoding="utf-8") == corrupted_text


def test_resume_uses_immutable_manifest_baseline_sha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    monkeypatch.chdir(tmp_path)

    reg_dir = tmp_path / "data" / "processed" / "regression"
    reg_dir.mkdir(parents=True, exist_ok=True)
    ckpt = reg_dir / "baseline.pt"
    ckpt.write_bytes(b"baseline_checkpoint_data")
    baseline_sha = compute_sha256(ckpt)
    reg_file = reg_dir / "model_registry.json"
    reg_file.write_text(
        json.dumps({"active": {"checkpoint": str(ckpt)}}), encoding="utf-8"
    )

    handoff = _handoff(tmp_path / "handoff")
    exp_csv = tmp_path / "exp.csv"
    exp_csv.write_text("header", encoding="utf-8")
    ctrl_csv = tmp_path / "ctrl.csv"
    ctrl_csv.write_text("header", encoding="utf-8")
    route_json = tmp_path / "route.json"
    route_json.write_text("{}", encoding="utf-8")

    run_dir = (
        tmp_path / "data" / "processed" / "modeling_autoresearch" / "test_manifest_base"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "run_name": "test_manifest_base",
        "created_at": "2026-08-04T00:00:00Z",
        "stage1_handoff_path": str(handoff),
        "stage1_handoff_sha256": compute_sha256(handoff),
        "baseline_registry_path": str(reg_file),
        "baseline_registry_sha256": compute_sha256(reg_file),
        "baseline_checkpoint_path": str(ckpt),
        "baseline_checkpoint_sha256": baseline_sha,
        "expanded_benchmark_sha256": compute_sha256(exp_csv),
        "control_benchmark_sha256": compute_sha256(ctrl_csv),
        "route_qa_sha256": compute_sha256(route_json),
        "thresholds_sha256": None,
        "dry_run": False,
        "promote_requested": False,
        "config": {
            "seed": 42,
            "device": "cpu",
            "max_experiments": 1,
            "max_steps": None,
            "max_seconds": 1800.0,
            "expanded_benchmark_csv": str(exp_csv),
            "control_benchmark_csv": str(ctrl_csv),
            "route_qa_json": str(route_json),
            "thresholds_json": None,
        },
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    exp_dir = run_dir / "exp_01_baseline_control"
    exp_dir.mkdir(parents=True, exist_ok=True)
    exp_ckpt = exp_dir / "candidate.pt"
    exp_ckpt.write_bytes(b"cand_data")
    exp_ckpt_sha = compute_sha256(exp_ckpt)

    eval_dec = exp_dir / "eval_decision.json"
    eval_dec.write_text(
        json.dumps(
            {
                "all_gates_pass": True,
                "candidate": {"checkpoint": str(exp_ckpt), "sha256": exp_ckpt_sha},
                "baseline": {"sha256": baseline_sha},
            }
        ),
        encoding="utf-8",
    )

    val_dec = exp_dir / "validation_decision.json"
    val_dec.write_text(
        json.dumps(
            {
                "candidate": {"checkpoint": str(exp_ckpt), "sha256": exp_ckpt_sha},
                "baseline": {"sha256": baseline_sha},
                "candidate_metrics": {
                    "mse": 0.05,
                    "mae": 0.1,
                    "rmse": 0.2,
                    "pearson_corr": 0.9,
                },
            }
        ),
        encoding="utf-8",
    )

    exp_digest = compute_experiment_digest(
        exp_id="exp_01_baseline_control",
        config=build_candidate_ladder(ActiveTrainingConfig(seed=42), 1)[0]["config"],
        handoff_sha256=compute_sha256(handoff),
        dataset_sha256=compute_sha256(run_dir / "prepared_dataset.npz")
        if (run_dir / "prepared_dataset.npz").exists()
        else "pending_preparation",
        control_dataset_sha256="control-dataset",
        expanded_benchmark_sha256=compute_sha256(exp_csv),
        control_benchmark_sha256=compute_sha256(ctrl_csv),
        route_qa_sha256=compute_sha256(route_json),
        baseline_checkpoint_sha256=baseline_sha,
        thresholds_sha256=None,
    )

    exp_record = {
        "exp_id": "exp_01_baseline_control",
        "status": "completed",
        "candidate_checkpoint": str(exp_ckpt),
        "eval_decision_path": str(eval_dec),
        "validation_decision_path": str(val_dec),
        "validation_metrics": {
            "mse": 0.05,
            "mae": 0.1,
            "rmse": 0.2,
            "pearson_corr": 0.9,
        },
        "all_gates_pass": True,
        "metrics": {"mae": 0.1, "rmse": 0.2, "pearson_corr": 0.9},
        "input_digest": exp_digest,
    }
    (run_dir / "experiments.jsonl").write_text(
        json.dumps(exp_record) + "\n", encoding="utf-8"
    )

    completed_map, _ = load_existing_experiments(
        run_dir / "experiments.jsonl",
        expected_baseline_sha256=manifest["baseline_checkpoint_sha256"],
        expected_input_digests={"exp_01_baseline_control": exp_digest},
    )
    assert "exp_01_baseline_control" in completed_map


def test_parse_args_max_experiments_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    test_args = [
        "run_active_scenic_autoresearch.py",
        "--expanded-benchmark-csv",
        "exp.csv",
        "--control-benchmark-csv",
        "ctrl.csv",
        "--control-dataset",
        "ctrl.csv",
        "--route-qa-json",
        "route.json",
        "--max-experiments",
        "0",
    ]
    monkeypatch.setattr(sys, "argv", test_args)
    with pytest.raises(ValueError, match="--max-experiments must be between 1 and 5"):
        parse_args()

    test_args[10] = "6"
    monkeypatch.setattr(sys, "argv", test_args)
    with pytest.raises(ValueError, match="--max-experiments must be between 1 and 5"):
        parse_args()

    test_args[10] = "3"
    monkeypatch.setattr(sys, "argv", test_args)
    parsed = parse_args()
    assert parsed.max_experiments == 3


def test_resume_rejects_dry_run_or_promote_intent_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)

    reg_dir = tmp_path / "data" / "processed" / "regression"
    reg_dir.mkdir(parents=True, exist_ok=True)
    ckpt = reg_dir / "baseline.pt"
    ckpt.write_bytes(b"baseline_checkpoint_data")
    reg_file = reg_dir / "model_registry.json"
    reg_file.write_text(
        json.dumps({"active": {"checkpoint": str(ckpt)}}), encoding="utf-8"
    )

    handoff = _handoff(tmp_path / "handoff")
    exp_csv = tmp_path / "exp.csv"
    exp_csv.write_text("header", encoding="utf-8")
    ctrl_csv = tmp_path / "ctrl.csv"
    ctrl_csv.write_text("header", encoding="utf-8")
    route_json = tmp_path / "route.json"
    route_json.write_text("{}", encoding="utf-8")

    # Create dry_run manifest
    init_args = [
        "run_active_scenic_autoresearch.py",
        "--handoff",
        str(handoff),
        "--run-name",
        "mode_drift_test",
        "--dry-run",
        "--expanded-benchmark-csv",
        str(exp_csv),
        "--control-benchmark-csv",
        str(ctrl_csv),
        "--control-dataset",
        str(ctrl_csv),
        "--route-qa-json",
        str(route_json),
    ]
    monkeypatch.setattr(sys, "argv", init_args)
    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code == 0

    # Attempt to resume dry_run plan into real training without --dry-run
    resume_non_dry_args = [
        "run_active_scenic_autoresearch.py",
        "--handoff",
        str(handoff),
        "--run-name",
        "mode_drift_test",
        "--resume",
        "--expanded-benchmark-csv",
        str(exp_csv),
        "--control-benchmark-csv",
        str(ctrl_csv),
        "--control-dataset",
        str(ctrl_csv),
        "--route-qa-json",
        str(route_json),
    ]
    monkeypatch.setattr(sys, "argv", resume_non_dry_args)
    with pytest.raises(ValueError, match="manifest validation failed|dry_run mismatch"):
        mod.main()

    # Attempt to resume with --promote when manifest had promote_requested=False
    resume_promote_args = [
        "run_active_scenic_autoresearch.py",
        "--handoff",
        str(handoff),
        "--run-name",
        "mode_drift_test",
        "--dry-run",
        "--resume",
        "--promote",
        "--expanded-benchmark-csv",
        str(exp_csv),
        "--control-benchmark-csv",
        str(ctrl_csv),
        "--control-dataset",
        str(ctrl_csv),
        "--route-qa-json",
        str(route_json),
    ]
    monkeypatch.setattr(sys, "argv", resume_promote_args)
    with pytest.raises(
        ValueError, match="manifest validation failed|promote_requested mismatch"
    ):
        mod.main()


def test_resume_with_completed_summary_without_eval_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)

    reg_dir = tmp_path / "data" / "processed" / "regression"
    reg_dir.mkdir(parents=True, exist_ok=True)
    ckpt = reg_dir / "baseline.pt"
    ckpt.write_bytes(b"baseline_checkpoint_data")
    reg_file = reg_dir / "model_registry.json"
    reg_file.write_text(
        json.dumps({"active": {"checkpoint": str(ckpt)}}), encoding="utf-8"
    )

    handoff = _handoff(tmp_path / "handoff")
    exp_csv = tmp_path / "exp.csv"
    exp_csv.write_text(
        "image_path,split,scenic_human_mean\n"
        + "".join(f"img{i}.jpg,val,5.0\n" for i in range(5)),
        encoding="utf-8",
    )
    ctrl_csv = tmp_path / "ctrl.csv"
    ctrl_csv.write_text("header", encoding="utf-8")
    route_json = tmp_path / "route.json"
    route_json.write_text("{}", encoding="utf-8")
    thresh_json = tmp_path / "thresholds.json"
    thresh_json.write_text("{}", encoding="utf-8")

    run_dir = (
        tmp_path
        / "data"
        / "processed"
        / "modeling_autoresearch"
        / "run_completed_no_eval"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "run_name": "run_completed_no_eval",
        "created_at": "2026-08-04T00:00:00Z",
        "stage1_handoff_path": str(handoff),
        "stage1_handoff_sha256": compute_sha256(handoff),
        "baseline_registry_path": str(reg_file),
        "baseline_registry_sha256": compute_sha256(reg_file),
        "baseline_checkpoint_path": str(ckpt),
        "baseline_checkpoint_sha256": compute_sha256(ckpt),
        "expanded_benchmark_sha256": compute_sha256(exp_csv),
        "control_benchmark_sha256": compute_sha256(ctrl_csv),
        "control_dataset_sha256": compute_sha256(ctrl_csv),
        "route_qa_sha256": compute_sha256(route_json),
        "thresholds_sha256": compute_sha256(thresh_json),
        "dry_run": False,
        "promote_requested": False,
        "mode": "standard",
        "config": {
            "seed": 42,
            "device": "cpu",
            "max_experiments": 1,
            "max_steps": None,
            "max_seconds": 1800.0,
            "expanded_benchmark_csv": str(exp_csv),
            "control_benchmark_csv": str(ctrl_csv),
            "control_dataset": str(ctrl_csv),
            "route_qa_json": str(route_json),
            "thresholds_json": str(thresh_json),
        },
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    exp01_dir = run_dir / "exp_01_baseline_control"
    exp01_dir.mkdir(parents=True, exist_ok=True)
    (exp01_dir / "candidate.pt").write_bytes(b"candidate_state")
    (exp01_dir / "training_summary.json").write_text(
        json.dumps({"state": "completed"}), encoding="utf-8"
    )

    dataset_npz = run_dir / "prepared_dataset.npz"
    write_prepared_dataset_manifest(
        run_dir / "prepared_dataset_manifest.json",
        mode="standard",
        run_name="run_completed_no_eval",
        handoff_sha256=compute_sha256(handoff),
        supplemental_benchmark_sha256=None,
        dataset_info=_mock_prepare(handoff, dataset_npz),
    )

    train_resume_calls: dict[str, bool] = {}

    def mock_train_active_model(*, dataset_path, split_csv, output_dir, config, resume):
        # Stands in for train_active_model's validated completed-candidate reuse.
        exp_name = Path(output_dir).name
        train_resume_calls[exp_name] = resume
        return {
            "state": "completed",
            "candidate_checkpoint": str((Path(output_dir) / "candidate.pt").resolve()),
        }

    monkeypatch.setattr(mod, "train_active_model", mock_train_active_model)

    def mock_evaluate_stage_two(**kwargs):
        return {
            "all_gates_pass": True,
            "expanded_human_benchmark": {
                "candidate_metrics": {"mae": 0.1, "rmse": 0.2, "pearson_corr": 0.9}
            },
        }

    monkeypatch.setattr(mod, "evaluate_stage_two", mock_evaluate_stage_two)
    monkeypatch.setattr(mod, "evaluate_candidate_validation", _make_validation_mock({}))

    thresh_json = tmp_path / "thresholds.json"
    thresh_json.write_text("{}", encoding="utf-8")

    test_args = [
        "run_active_scenic_autoresearch.py",
        "--handoff",
        str(handoff),
        "--run-name",
        "run_completed_no_eval",
        "--resume",
        "--max-experiments",
        "1",
        "--expanded-benchmark-csv",
        str(exp_csv),
        "--control-benchmark-csv",
        str(ctrl_csv),
        "--control-dataset",
        str(ctrl_csv),
        "--route-qa-json",
        str(route_json),
        "--thresholds-json",
        str(thresh_json),
    ]

    monkeypatch.setattr(sys, "argv", test_args)
    mod.main()

    # Completed training output is never trusted by presence: it is re-admitted
    # through train_active_model(resume=True), then only validation runs.
    assert train_resume_calls == {"exp_01_baseline_control": True}
    exp_records = [
        json.loads(line)
        for line in (run_dir / "experiments.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert [r["status"] for r in exp_records] == ["validated", "completed"]
    assert exp_records[0]["candidate_checkpoint"] == str(exp01_dir / "candidate.pt")
    assert exp_records[0]["validation_metrics"]["mse"] == 0.5
    assert (run_dir / "final_summary.json").is_file()


def test_status_mode_fails_closed_on_missing_or_malformed_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)

    reg_dir = tmp_path / "data" / "processed" / "regression"
    reg_dir.mkdir(parents=True, exist_ok=True)
    ckpt = reg_dir / "baseline.pt"
    ckpt.write_bytes(b"baseline_checkpoint_data")
    reg_file = reg_dir / "model_registry.json"
    reg_file.write_text(
        json.dumps({"active": {"checkpoint": str(ckpt)}}), encoding="utf-8"
    )

    handoff = _handoff(tmp_path / "handoff")
    exp_csv = tmp_path / "exp.csv"
    exp_csv.write_text("header", encoding="utf-8")
    ctrl_csv = tmp_path / "ctrl.csv"
    ctrl_csv.write_text("header", encoding="utf-8")
    route_json = tmp_path / "route.json"
    route_json.write_text("{}", encoding="utf-8")

    run_dir = (
        tmp_path
        / "data"
        / "processed"
        / "modeling_autoresearch"
        / "status_missing_manifest"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "experiments.jsonl").write_text("", encoding="utf-8")

    status_args = [
        "run_active_scenic_autoresearch.py",
        "--handoff",
        str(handoff),
        "--run-name",
        "status_missing_manifest",
        "--status",
        "--expanded-benchmark-csv",
        str(exp_csv),
        "--control-benchmark-csv",
        str(ctrl_csv),
        "--control-dataset",
        str(ctrl_csv),
        "--route-qa-json",
        str(route_json),
    ]
    monkeypatch.setattr(sys, "argv", status_args)

    with pytest.raises(FileNotFoundError, match="manifest missing"):
        mod.main()

    # Write malformed manifest
    (run_dir / "run_manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(
        ValueError, match="malformed or lacks baseline_checkpoint_sha256"
    ):
        mod.main()


def test_status_mode_after_promotion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)

    reg_dir = tmp_path / "data" / "processed" / "regression"
    reg_dir.mkdir(parents=True, exist_ok=True)
    original_ckpt = reg_dir / "baseline_orig.pt"
    original_ckpt.write_bytes(b"original_baseline_data")
    original_base_sha = compute_sha256(original_ckpt)

    reg_file = reg_dir / "model_registry.json"
    reg_file.write_text(
        json.dumps({"active": {"checkpoint": str(original_ckpt)}}), encoding="utf-8"
    )

    handoff = _handoff(tmp_path / "handoff")
    exp_csv = tmp_path / "exp.csv"
    exp_csv.write_text("header", encoding="utf-8")
    ctrl_csv = tmp_path / "ctrl.csv"
    ctrl_csv.write_text("header", encoding="utf-8")
    route_json = tmp_path / "route.json"
    route_json.write_text("{}", encoding="utf-8")

    run_dir = (
        tmp_path / "data" / "processed" / "modeling_autoresearch" / "status_post_promo"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "run_name": "status_post_promo",
        "created_at": "2026-08-04T00:00:00Z",
        "stage1_handoff_path": str(handoff),
        "stage1_handoff_sha256": compute_sha256(handoff),
        "baseline_registry_path": str(reg_file),
        "baseline_registry_sha256": compute_sha256(reg_file),
        "baseline_checkpoint_path": str(original_ckpt),
        "baseline_checkpoint_sha256": original_base_sha,
        "expanded_benchmark_sha256": compute_sha256(exp_csv),
        "control_benchmark_sha256": compute_sha256(ctrl_csv),
        "route_qa_sha256": compute_sha256(route_json),
        "thresholds_sha256": None,
        "dry_run": False,
        "promote_requested": False,
        "config": {
            "seed": 42,
            "device": "cpu",
            "max_experiments": 1,
            "max_steps": None,
            "max_seconds": 1800.0,
            "expanded_benchmark_csv": str(exp_csv),
            "control_benchmark_csv": str(ctrl_csv),
            "route_qa_json": str(route_json),
            "thresholds_json": None,
        },
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Completed experiment recorded under original_base_sha
    exp_dir = run_dir / "exp_01_baseline_control"
    exp_dir.mkdir(parents=True, exist_ok=True)
    cand_ckpt = exp_dir / "candidate.pt"
    cand_ckpt.write_bytes(b"candidate_data")
    cand_sha = compute_sha256(cand_ckpt)

    eval_dec = exp_dir / "eval_decision.json"
    eval_dec.write_text(
        json.dumps(
            {
                "all_gates_pass": True,
                "candidate": {"checkpoint": str(cand_ckpt), "sha256": cand_sha},
                "baseline": {"sha256": original_base_sha},
            }
        ),
        encoding="utf-8",
    )

    val_dec = exp_dir / "validation_decision.json"
    val_dec.write_text(
        json.dumps(
            {
                "candidate": {"checkpoint": str(cand_ckpt), "sha256": cand_sha},
                "baseline": {"sha256": original_base_sha},
                "candidate_metrics": {
                    "mse": 0.05,
                    "mae": 0.1,
                    "rmse": 0.2,
                    "pearson_corr": 0.9,
                },
            }
        ),
        encoding="utf-8",
    )

    exp_digest = compute_experiment_digest(
        exp_id="exp_01_baseline_control",
        config=build_candidate_ladder(ActiveTrainingConfig(seed=42), 1)[0]["config"],
        handoff_sha256=compute_sha256(handoff),
        dataset_sha256="pending_preparation",
        control_dataset_sha256="control-dataset",
        expanded_benchmark_sha256=compute_sha256(exp_csv),
        control_benchmark_sha256=compute_sha256(ctrl_csv),
        route_qa_sha256=compute_sha256(route_json),
        baseline_checkpoint_sha256=original_base_sha,
        thresholds_sha256=None,
    )

    exp_record = {
        "exp_id": "exp_01_baseline_control",
        "status": "completed",
        "candidate_checkpoint": str(cand_ckpt),
        "eval_decision_path": str(eval_dec),
        "validation_decision_path": str(val_dec),
        "validation_metrics": {
            "mse": 0.05,
            "mae": 0.1,
            "rmse": 0.2,
            "pearson_corr": 0.9,
        },
        "all_gates_pass": True,
        "metrics": {"mae": 0.1, "rmse": 0.2, "pearson_corr": 0.9},
        "input_digest": exp_digest,
    }
    (run_dir / "experiments.jsonl").write_text(
        json.dumps(exp_record) + "\n", encoding="utf-8"
    )

    # Now update registry to point to a NEW promoted active checkpoint (simulating post-promotion state)
    new_promoted_ckpt = reg_dir / "promoted_active.pt"
    new_promoted_ckpt.write_bytes(b"promoted_active_data")
    reg_file.write_text(
        json.dumps({"active": {"checkpoint": str(new_promoted_ckpt)}}), encoding="utf-8"
    )

    status_args = [
        "run_active_scenic_autoresearch.py",
        "--handoff",
        str(handoff),
        "--run-name",
        "status_post_promo",
        "--status",
        "--expanded-benchmark-csv",
        str(exp_csv),
        "--control-benchmark-csv",
        str(ctrl_csv),
        "--control-dataset",
        str(ctrl_csv),
        "--route-qa-json",
        str(route_json),
    ]
    monkeypatch.setattr(sys, "argv", status_args)

    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code == 0

    captured = capsys.readouterr().out
    assert "Completed Experiments: 1" in captured
    assert f"Recorded Run Baseline Checkpoint SHA256: {original_base_sha}" in captured


def test_validate_handoff_preflight_called(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)
    handoff = _handoff(tmp_path / "handoff")

    def _fail_preflight(p: Path) -> dict[str, int]:
        raise ValueError("Deep preflight validation failed")

    monkeypatch.setattr(mod, "validate_handoff", _fail_preflight)

    test_args = [
        "run_active_scenic_autoresearch.py",
        "--handoff",
        str(handoff),
        "--run-name",
        "preflight_fail_test",
        "--dry-run",
        "--expanded-benchmark-csv",
        "exp.csv",
        "--control-benchmark-csv",
        "ctrl.csv",
        "--control-dataset",
        "ctrl.csv",
        "--route-qa-json",
        "route.json",
    ]
    monkeypatch.setattr(sys, "argv", test_args)

    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code == 1


def test_thresholds_missing_fails_before_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)
    handoff = _handoff(tmp_path / "handoff")

    reg_dir = tmp_path / "data" / "processed" / "regression"
    reg_dir.mkdir(parents=True, exist_ok=True)
    ckpt = reg_dir / "baseline.pt"
    ckpt.write_bytes(b"baseline_checkpoint_data")
    reg_file = reg_dir / "model_registry.json"
    reg_file.write_text(
        json.dumps({"active": {"checkpoint": str(ckpt)}}), encoding="utf-8"
    )

    exp_csv = tmp_path / "exp.csv"
    exp_csv.write_text("split,image_path,target\n", encoding="utf-8")
    ctrl_csv = tmp_path / "ctrl.csv"
    ctrl_csv.write_text("split,image_path,target\n", encoding="utf-8")
    route_json = tmp_path / "route.json"
    route_json.write_text("{}", encoding="utf-8")

    prep_called = []

    def mock_prep(*args: Any, **kwargs: Any) -> dict[str, Any]:
        prep_called.append(True)
        return {
            "dataset_path": tmp_path / "dataset.npz",
            "split_path": tmp_path / "split.csv",
        }

    monkeypatch.setattr(mod, "prepare_active_dataset", mock_prep)

    test_args = [
        "run_active_scenic_autoresearch.py",
        "--handoff",
        str(handoff),
        "--run-name",
        "thresh_missing_test",
        "--expanded-benchmark-csv",
        str(exp_csv),
        "--control-benchmark-csv",
        str(ctrl_csv),
        "--control-dataset",
        str(ctrl_csv),
        "--route-qa-json",
        str(route_json),
    ]
    monkeypatch.setattr(sys, "argv", test_args)

    with pytest.raises(
        ValueError, match="--thresholds-json is required for non-dry execution"
    ):
        mod.main()

    assert len(prep_called) == 0


def test_count_expanded_val_samples(tmp_path: Path) -> None:
    from scripts.modeling.run_active_scenic_autoresearch import (
        count_expanded_val_samples,
    )

    exp_csv = tmp_path / "expanded_benchmark.csv"
    exp_csv.write_text(
        "split,image_path,scenic_human_mean\n"
        "val,img1.jpg,7.5\n"
        "val,img2.jpg,4.0\n"
        "val,img1.jpg,8.0\n"
        "val,img3.jpg,15.0\n"
        "val,img4.jpg,nan\n"
        "train,img5.jpg,5.0\n",
        encoding="utf-8",
    )
    count = count_expanded_val_samples(exp_csv)
    assert count == 2


def test_data_limited_mode_skips_eval_and_promotion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)
    handoff = _handoff(tmp_path / "handoff")

    reg_dir = tmp_path / "data" / "processed" / "regression"
    reg_dir.mkdir(parents=True, exist_ok=True)
    ckpt = reg_dir / "baseline.pt"
    ckpt.write_bytes(b"baseline_checkpoint_data")
    reg_file = reg_dir / "model_registry.json"
    reg_file.write_text(
        json.dumps({"active": {"checkpoint": str(ckpt)}}), encoding="utf-8"
    )

    exp_csv = tmp_path / "exp.csv"
    exp_csv.write_text(
        "split,image_path,scenic_human_mean\nval,img_val1.jpg,6.5\n", encoding="utf-8"
    )
    ctrl_csv = tmp_path / "ctrl.csv"
    ctrl_csv.write_text("split,image_path,scenic_human_mean\n", encoding="utf-8")
    route_json = tmp_path / "route.json"
    route_json.write_text("{}", encoding="utf-8")

    thresh_json = tmp_path / "thresholds.json"
    thresh_json.write_text(
        json.dumps({"min_expanded_validation_samples": 5}), encoding="utf-8"
    )

    def mock_prep(h_path: Path, out_path: Path) -> dict[str, Any]:
        out_path.write_bytes(b"dataset_npz_data")
        split_csv = out_path.parent / "dataset_splits.csv"
        split_csv.write_text("split,image_path\n", encoding="utf-8")
        return {"dataset_path": out_path, "split_path": split_csv}

    monkeypatch.setattr(mod, "prepare_active_dataset", mock_prep)

    cand_ckpt_path = tmp_path / "candidate_trained.pt"
    cand_ckpt_path.write_bytes(b"cand_ckpt_data")

    def mock_train(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {
            "state": "completed",
            "candidate_checkpoint": str(cand_ckpt_path),
            "candidate_checkpoint_sha256": "mock_cand_sha256",
            "metrics": {"train_loss": 0.05, "val_loss": 0.10},
        }

    eval_called = []
    promo_called = []

    def mock_eval(*args: Any, **kwargs: Any) -> dict[str, Any]:
        eval_called.append(True)
        raise AssertionError(
            "evaluate_stage_two should NEVER be called in data-limited mode!"
        )

    def mock_promo(*args: Any, **kwargs: Any) -> dict[str, Any]:
        promo_called.append(True)
        raise AssertionError(
            "promote_from_decision should NEVER be called in data-limited mode!"
        )

    def mock_validation(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise AssertionError(
            "evaluate_candidate_validation should NEVER be called in data-limited mode!"
        )

    monkeypatch.setattr(mod, "train_active_model", mock_train)
    monkeypatch.setattr(mod, "evaluate_stage_two", mock_eval)
    monkeypatch.setattr(mod, "evaluate_candidate_validation", mock_validation)
    monkeypatch.setattr(mod, "promote_from_decision", mock_promo)

    test_args = [
        "run_active_scenic_autoresearch.py",
        "--handoff",
        str(handoff),
        "--run-name",
        "data_limited_run",
        "--max-experiments",
        "2",
        "--expanded-benchmark-csv",
        str(exp_csv),
        "--control-benchmark-csv",
        str(ctrl_csv),
        "--control-dataset",
        str(ctrl_csv),
        "--route-qa-json",
        str(route_json),
        "--thresholds-json",
        str(thresh_json),
        "--promote",
    ]
    monkeypatch.setattr(sys, "argv", test_args)

    mod.main()

    assert len(eval_called) == 0
    assert len(promo_called) == 0

    run_dir = (
        tmp_path / "data" / "processed" / "modeling_autoresearch" / "data_limited_run"
    )
    assert (run_dir / "run_manifest.json").exists()
    manifest_data = json.loads(
        (run_dir / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest_data.get("data_limited") is True
    assert manifest_data.get("expanded_val_support") == 1
    assert manifest_data.get("min_expanded_validation_samples") == 5

    exp_records = [
        json.loads(line)
        for line in (run_dir / "experiments.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(exp_records) == 2
    for r in exp_records:
        assert r["status"] == "rejected"
        assert r["all_gates_pass"] is False
        assert r["rejection_reason"] == "insufficient_expanded_human_validation_support"
        assert "metrics" in r

    decision_data = json.loads(
        (run_dir / "promotion_decision.json").read_text(encoding="utf-8")
    )
    assert decision_data["data_limited"] is True
    assert decision_data["all_gates_pass"] is False
    assert decision_data["retained_candidate"] is None
    assert decision_data["registry_status"] == "unchanged"
    assert decision_data["observed_expanded_val_samples"] == 1
    assert decision_data["min_expanded_validation_samples"] == 5
    req_batch = decision_data["requested_annotation_batch"]
    assert req_batch["target_validation_human_rows"] >= 5
    assert req_batch["target_test_human_rows"] >= 20

    summary_data = json.loads(
        (run_dir / "final_summary.json").read_text(encoding="utf-8")
    )
    assert summary_data["data_limited"] is True
    assert summary_data["retained_exp_id"] is None
    assert summary_data["promoted"] is False
    assert summary_data["registry_status"] == "unchanged"
    assert summary_data["observed_expanded_val_samples"] == 1
    assert summary_data["min_expanded_validation_samples"] == 5


def test_supplemental_args_all_or_none(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.modeling.run_active_scenic_autoresearch import parse_args

    base_args = [
        "run_active_scenic_autoresearch.py",
        "--expanded-benchmark-csv",
        "exp.csv",
        "--control-benchmark-csv",
        "ctrl.csv",
        "--control-dataset",
        "ctrl.npz",
        "--route-qa-json",
        "route.json",
    ]
    # 1 provided -> ValueError
    monkeypatch.setattr(
        sys,
        "argv",
        base_args + ["--supplemental-annotations", "supp.csv"],
    )
    with pytest.raises(ValueError, match="must be provided together or all omitted"):
        parse_args()

    # 2 provided -> ValueError
    monkeypatch.setattr(
        sys,
        "argv",
        base_args
        + [
            "--supplemental-annotations",
            "supp.csv",
            "--supplemental-annotations-sha256",
            "hash1",
        ],
    )
    with pytest.raises(ValueError, match="must be provided together or all omitted"):
        parse_args()

    # 3 provided -> Success
    monkeypatch.setattr(
        sys,
        "argv",
        base_args
        + [
            "--supplemental-annotations",
            "supp.csv",
            "--supplemental-annotations-sha256",
            "hash1",
            "--supplemental-benchmark-sha256",
            "hash2",
        ],
    )
    parsed = parse_args()
    assert str(parsed.supplemental_annotations) == "supp.csv"
    assert parsed.supplemental_annotations_sha256 == "hash1"
    assert parsed.supplemental_benchmark_sha256 == "hash2"

    # 0 provided -> Success
    monkeypatch.setattr(sys, "argv", base_args)
    parsed_zero = parse_args()
    assert parsed_zero.supplemental_annotations is None
    assert parsed_zero.supplemental_annotations_sha256 is None
    assert parsed_zero.supplemental_benchmark_sha256 is None


def test_supplemental_failure_exits_before_run_dir_or_prep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    root = tmp_path / "data" / "processed" / "active_learning"
    _handoff(root / "run_01")
    monkeypatch.chdir(tmp_path)

    exp_csv = tmp_path / "exp.csv"
    exp_csv.write_text(
        "split,image_path,scenic_human_mean\nval,1.jpg,5.0\n" * 5, encoding="utf-8"
    )
    ctrl_csv = tmp_path / "ctrl.csv"
    ctrl_csv.write_text("split,image_path\n", encoding="utf-8")
    ctrl_npz = tmp_path / "ctrl.npz"
    ctrl_npz.write_bytes(b"data")
    route_json = tmp_path / "route.json"
    route_json.write_text("{}", encoding="utf-8")
    supp_csv = tmp_path / "supp.csv"
    supp_csv.write_text("supp_data", encoding="utf-8")

    supp_sha = compute_sha256(supp_csv)
    bench_sha = compute_sha256(exp_csv)

    def _failing_validate_supplemental(**kwargs: Any) -> dict[str, int]:
        raise ValueError("Supplemental validation schema mismatch")

    monkeypatch.setattr(mod, "validate_supplemental", _failing_validate_supplemental)

    run_name = "run_supp_fail"
    run_dir = tmp_path / "data" / "processed" / "modeling_autoresearch" / run_name

    test_args = [
        "run_active_scenic_autoresearch.py",
        "--run-name",
        run_name,
        "--dry-run",
        "--expanded-benchmark-csv",
        str(exp_csv),
        "--control-benchmark-csv",
        str(ctrl_csv),
        "--control-dataset",
        str(ctrl_npz),
        "--route-qa-json",
        str(route_json),
        "--supplemental-annotations",
        str(supp_csv),
        "--supplemental-annotations-sha256",
        supp_sha,
        "--supplemental-benchmark-sha256",
        bench_sha,
    ]
    monkeypatch.setattr(sys, "argv", test_args)

    with pytest.raises(ValueError, match="Supplemental validation schema mismatch"):
        mod.main()

    # Verify run directory was NOT created before failure
    assert not run_dir.exists()


def test_supplemental_manifest_and_digest_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    # Test compute_experiment_digest changes when supplemental hashes change
    d1 = compute_experiment_digest(
        exp_id="exp_01",
        config={"seed": 42},
        handoff_sha256="h",
        dataset_sha256="d",
        control_dataset_sha256="cd",
        expanded_benchmark_sha256="eb",
        control_benchmark_sha256="cb",
        route_qa_sha256="rq",
        baseline_checkpoint_sha256="bc",
        supplemental_annotations_sha256="supp_hash1",
        supplemental_benchmark_sha256="bench_hash1",
    )
    d2 = compute_experiment_digest(
        exp_id="exp_01",
        config={"seed": 42},
        handoff_sha256="h",
        dataset_sha256="d",
        control_dataset_sha256="cd",
        expanded_benchmark_sha256="eb",
        control_benchmark_sha256="cb",
        route_qa_sha256="rq",
        baseline_checkpoint_sha256="bc",
        supplemental_annotations_sha256="supp_hash2",
        supplemental_benchmark_sha256="bench_hash1",
    )
    assert d1 != d2

    # Test manifest binding during dry-run
    root = tmp_path / "data" / "processed" / "active_learning"
    _handoff(root / "run_01")
    monkeypatch.chdir(tmp_path)

    # Setup dummy baseline model registry & checkpoint
    reg_dir = tmp_path / "data" / "processed" / "regression"
    reg_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = reg_dir / "base.pt"
    ckpt_file.write_bytes(b"baseline")
    reg_file = reg_dir / "model_registry.json"
    reg_file.write_text(
        json.dumps({"active": {"checkpoint": str(ckpt_file)}}), encoding="utf-8"
    )

    exp_csv = tmp_path / "exp.csv"
    exp_csv.write_text(
        "split,image_path,scenic_human_mean\nval,1.jpg,5.0\n" * 5, encoding="utf-8"
    )
    ctrl_csv = tmp_path / "ctrl.csv"
    ctrl_csv.write_text("split,image_path\n", encoding="utf-8")
    ctrl_npz = tmp_path / "ctrl.npz"
    ctrl_npz.write_bytes(b"data")
    route_json = tmp_path / "route.json"
    route_json.write_text("{}", encoding="utf-8")
    supp_csv = tmp_path / "supp.csv"
    supp_csv.write_text("supp_data", encoding="utf-8")

    supp_sha = compute_sha256(supp_csv)
    bench_sha = compute_sha256(exp_csv)

    metrics_mock = {
        "row_count": 20,
        "val_count": 5,
        "test_count": 15,
        "skipped_count": 0,
    }
    monkeypatch.setattr(mod, "validate_supplemental", lambda **kwargs: metrics_mock)

    run_name = "run_supp_manifest"
    run_dir = tmp_path / "data" / "processed" / "modeling_autoresearch" / run_name

    test_args = [
        "run_active_scenic_autoresearch.py",
        "--run-name",
        run_name,
        "--dry-run",
        "--expanded-benchmark-csv",
        str(exp_csv),
        "--control-benchmark-csv",
        str(ctrl_csv),
        "--control-dataset",
        str(ctrl_npz),
        "--route-qa-json",
        str(route_json),
        "--supplemental-annotations",
        str(supp_csv),
        "--supplemental-annotations-sha256",
        supp_sha,
        "--supplemental-benchmark-sha256",
        bench_sha,
    ]
    monkeypatch.setattr(sys, "argv", test_args)

    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code == 0

    manifest_path = run_dir / "run_manifest.json"
    assert manifest_path.is_file()
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest_data["supplemental_annotations_path"] == str(supp_csv)
    assert manifest_data["supplemental_annotations_sha256"] == supp_sha
    assert manifest_data["supplemental_benchmark_sha256"] == bench_sha
    assert manifest_data["supplemental_metrics"] == metrics_mock
    assert manifest_data["config"]["supplemental_annotations"] == str(supp_csv)
    assert manifest_data["config"]["supplemental_annotations_sha256"] == supp_sha
    assert manifest_data["config"]["supplemental_benchmark_sha256"] == bench_sha
    assert manifest_data["config"]["supplemental_metrics"] == metrics_mock


def test_supplemental_stale_resume_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    root = tmp_path / "data" / "processed" / "active_learning"
    _handoff(root / "run_01")
    monkeypatch.chdir(tmp_path)

    reg_dir = tmp_path / "data" / "processed" / "regression"
    reg_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = reg_dir / "base.pt"
    ckpt_file.write_bytes(b"baseline")
    reg_file = reg_dir / "model_registry.json"
    reg_file.write_text(
        json.dumps({"active": {"checkpoint": str(ckpt_file)}}), encoding="utf-8"
    )

    exp_csv = tmp_path / "exp.csv"
    exp_csv.write_text(
        "split,image_path,scenic_human_mean\nval,1.jpg,5.0\n" * 5, encoding="utf-8"
    )
    ctrl_csv = tmp_path / "ctrl.csv"
    ctrl_csv.write_text("split,image_path\n", encoding="utf-8")
    ctrl_npz = tmp_path / "ctrl.npz"
    ctrl_npz.write_bytes(b"data")
    route_json = tmp_path / "route.json"
    route_json.write_text("{}", encoding="utf-8")
    supp_csv = tmp_path / "supp.csv"
    supp_csv.write_text("supp_data", encoding="utf-8")

    supp_sha = compute_sha256(supp_csv)
    bench_sha = compute_sha256(exp_csv)

    metrics_mock = {
        "row_count": 20,
        "val_count": 5,
        "test_count": 15,
        "skipped_count": 0,
    }
    monkeypatch.setattr(mod, "validate_supplemental", lambda **kwargs: metrics_mock)

    run_name = "run_supp_resume"

    test_args = [
        "run_active_scenic_autoresearch.py",
        "--run-name",
        run_name,
        "--dry-run",
        "--expanded-benchmark-csv",
        str(exp_csv),
        "--control-benchmark-csv",
        str(ctrl_csv),
        "--control-dataset",
        str(ctrl_npz),
        "--route-qa-json",
        str(route_json),
        "--supplemental-annotations",
        str(supp_csv),
        "--supplemental-annotations-sha256",
        supp_sha,
        "--supplemental-benchmark-sha256",
        bench_sha,
    ]
    monkeypatch.setattr(sys, "argv", test_args)

    # Initial dry run creates valid manifest
    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code == 0

    # Resume with changed supplemental_annotations_sha256 -> ValueError
    resume_args = [
        "run_active_scenic_autoresearch.py",
        "--run-name",
        run_name,
        "--dry-run",
        "--resume",
        "--expanded-benchmark-csv",
        str(exp_csv),
        "--control-benchmark-csv",
        str(ctrl_csv),
        "--control-dataset",
        str(ctrl_npz),
        "--route-qa-json",
        str(route_json),
        "--supplemental-annotations",
        str(supp_csv),
        "--supplemental-annotations-sha256",
        "changed_hash",
        "--supplemental-benchmark-sha256",
        bench_sha,
    ]
    monkeypatch.setattr(sys, "argv", resume_args)
    with pytest.raises(ValueError, match="Run manifest validation failed on resume"):
        mod.main()

    # Status mode with changed supplemental_annotations_sha256 -> ValueError
    status_args = [a for a in resume_args if a != "--resume"] + ["--status"]
    monkeypatch.setattr(sys, "argv", status_args)
    with pytest.raises(ValueError, match="Run manifest validation failed on resume"):
        mod.main()


def test_supplemental_success_metrics_emitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    root = tmp_path / "data" / "processed" / "active_learning"
    _handoff(root / "run_01")
    monkeypatch.chdir(tmp_path)

    reg_dir = tmp_path / "data" / "processed" / "regression"
    reg_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = reg_dir / "base.pt"
    ckpt_file.write_bytes(b"baseline")
    reg_file = reg_dir / "model_registry.json"
    reg_file.write_text(
        json.dumps({"active": {"checkpoint": str(ckpt_file)}}), encoding="utf-8"
    )

    exp_csv = tmp_path / "exp.csv"
    exp_csv.write_text(
        "split,image_path,scenic_human_mean\nval,1.jpg,5.0\n" * 5, encoding="utf-8"
    )
    ctrl_csv = tmp_path / "ctrl.csv"
    ctrl_csv.write_text("split,image_path\n", encoding="utf-8")
    ctrl_npz = tmp_path / "ctrl.npz"
    ctrl_npz.write_bytes(b"data")
    route_json = tmp_path / "route.json"
    route_json.write_text("{}", encoding="utf-8")
    supp_csv = tmp_path / "supp.csv"
    supp_csv.write_text("supp_data", encoding="utf-8")

    supp_sha = compute_sha256(supp_csv)
    bench_sha = compute_sha256(exp_csv)

    metrics_mock = {
        "supplemental_rows": 15,
        "supplemental_val_count": 4,
        "supplemental_test_count": 11,
        "supplemental_skipped_count": 0,
    }
    monkeypatch.setattr(mod, "validate_supplemental", lambda **kwargs: metrics_mock)

    run_name = "run_supp_metrics"

    test_args = [
        "run_active_scenic_autoresearch.py",
        "--run-name",
        run_name,
        "--dry-run",
        "--expanded-benchmark-csv",
        str(exp_csv),
        "--control-benchmark-csv",
        str(ctrl_csv),
        "--control-dataset",
        str(ctrl_npz),
        "--route-qa-json",
        str(route_json),
        "--supplemental-annotations",
        str(supp_csv),
        "--supplemental-annotations-sha256",
        supp_sha,
        "--supplemental-benchmark-sha256",
        bench_sha,
    ]
    monkeypatch.setattr(sys, "argv", test_args)

    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code == 0

    out = capsys.readouterr().out
    assert "METRIC supplemental_rows=15" in out
    assert "METRIC supplemental_val_count=4" in out
    assert "METRIC supplemental_test_count=11" in out
    assert "METRIC supplemental_skipped_count=0" in out


def test_select_validation_finalist_lowest_mse_with_ladder_tie_break() -> None:
    ladder_ids = [
        "exp_01_baseline_control",
        "exp_02_region_balanced",
        "exp_03_robust_huber_loss",
    ]
    records = [
        {
            "exp_id": "exp_03_robust_huber_loss",
            "status": "validated",
            "validation_metrics": {"mse": 0.3},
        },
        {
            "exp_id": "exp_01_baseline_control",
            "status": "validated",
            "validation_metrics": {"mse": 0.5},
        },
        {
            "exp_id": "exp_02_region_balanced",
            "status": "validated",
            "validation_metrics": {"mse": 0.4},
        },
    ]
    best = select_validation_finalist(records, ladder_ids)
    assert best is not None
    assert best["exp_id"] == "exp_03_robust_huber_loss"

    # Deterministic ladder-order tie-break on equal MSE
    tie_records = [
        {
            "exp_id": "exp_02_region_balanced",
            "status": "validated",
            "validation_metrics": {"mse": 0.4},
        },
        {
            "exp_id": "exp_01_baseline_control",
            "status": "validated",
            "validation_metrics": {"mse": 0.4},
        },
        {
            "exp_id": "exp_03_robust_huber_loss",
            "status": "validated",
            "validation_metrics": {"mse": 0.5},
        },
    ]
    best_tie = select_validation_finalist(tie_records, ladder_ids)
    assert best_tie is not None
    assert best_tie["exp_id"] == "exp_01_baseline_control"

    # Any nonterminal candidate blocks selection entirely
    paused_records = tie_records + [
        {"exp_id": "exp_03_robust_huber_loss", "status": "paused"}
    ]
    assert select_validation_finalist(paused_records, ladder_ids) is None
    stopped_records = tie_records + [
        {"exp_id": "exp_03_robust_huber_loss", "status": "stopped"}
    ]
    assert select_validation_finalist(stopped_records, ladder_ids) is None

    # Missing candidate blocks selection
    two_ladder = ladder_ids[:2]
    two_records = [
        {
            "exp_id": "exp_02_region_balanced",
            "status": "validated",
            "validation_metrics": {"mse": 0.4},
        },
        {
            "exp_id": "exp_01_baseline_control",
            "status": "validated",
            "validation_metrics": {"mse": 0.4},
        },
    ]
    assert select_validation_finalist(two_records, ladder_ids) is None

    # Newest record wins for an exp_id (completed full-eval supersedes validated)
    supersede = [
        {
            "exp_id": "exp_01_baseline_control",
            "status": "validated",
            "validation_metrics": {"mse": 0.9},
        },
        {
            "exp_id": "exp_01_baseline_control",
            "status": "completed",
            "validation_metrics": {"mse": 0.1},
            "eval_decision_path": "x",
            "all_gates_pass": True,
        },
        {
            "exp_id": "exp_02_region_balanced",
            "status": "validated",
            "validation_metrics": {"mse": 0.2},
        },
    ]
    best_sup = select_validation_finalist(supersede, two_ladder)
    assert best_sup is not None
    assert best_sup["exp_id"] == "exp_01_baseline_control"


def test_fresh_run_validates_all_candidates_and_full_evaluates_winner_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)
    env = _build_run_env(tmp_path)
    run_name = "run_full_flow"
    monkeypatch.setattr(mod, "prepare_active_dataset", _mock_prepare)

    train_calls: dict[str, Any] = {}
    monkeypatch.setattr(mod, "train_active_model", _make_train_mock(train_calls))

    mse_by_exp = {
        "exp_01_baseline_control": 0.40,
        "exp_02_region_balanced": 0.30,
        "exp_03_robust_huber_loss": 0.20,
        "exp_04_fine_learning_rate": 0.35,
        "exp_05_extended_epochs": 0.25,
    }
    monkeypatch.setattr(
        mod, "evaluate_candidate_validation", _make_validation_mock(mse_by_exp)
    )
    stage_two_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        mod, "evaluate_stage_two", _make_stage_two_mock(stage_two_calls)
    )

    monkeypatch.setattr(sys, "argv", _run_args(env, run_name, max_experiments=5))
    mod.main()

    run_dir = tmp_path / "data" / "processed" / "modeling_autoresearch" / run_name
    exp_records = [
        json.loads(line)
        for line in (run_dir / "experiments.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(exp_records) == 6
    validated = [r for r in exp_records if r["status"] == "validated"]
    assert len(validated) == 5
    for r in validated:
        assert r["candidate_checkpoint_sha256"]
        assert isinstance(r["validation_metrics"]["mse"], float)
        assert r["validation_decision_path"]
        assert Path(r["validation_decision_path"]).is_file()
        assert r["input_digest"]
        assert "validated_at" in r
        assert "eval_decision_path" not in r

    # Exactly one full stage-two evaluation, for the lowest-validation-MSE winner.
    assert len(stage_two_calls) == 1
    assert (
        Path(stage_two_calls[0]["candidate_checkpoint"]).parent.name
        == "exp_03_robust_huber_loss"
    )
    completed = [r for r in exp_records if r["status"] == "completed"]
    assert len(completed) == 1
    assert completed[0]["exp_id"] == "exp_03_robust_huber_loss"
    assert completed[0]["eval_decision_path"]
    assert completed[0]["metrics"]
    assert completed[0]["all_gates_pass"] is True
    assert completed[0]["validation_decision_path"]

    summary = json.loads((run_dir / "final_summary.json").read_text(encoding="utf-8"))
    assert summary["run_state"] == "completed"
    assert summary["selected_finalist"]["exp_id"] == "exp_03_robust_huber_loss"
    assert summary["selected_finalist"]["validation_mse"] == 0.20
    assert summary["selected_finalist"]["full_evaluation"]["all_gates_pass"] is True
    assert summary["retained_exp_id"] == "exp_03_robust_huber_loss"
    assert summary["all_gates_pass"] is True
    assert summary["pending_final_evaluation"] is False


def test_selection_based_only_on_validation_mse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)
    env = _build_run_env(tmp_path)
    run_name = "run_val_selection"
    monkeypatch.setattr(mod, "prepare_active_dataset", _mock_prepare)

    train_calls: dict[str, Any] = {}
    monkeypatch.setattr(mod, "train_active_model", _make_train_mock(train_calls))

    # exp_01 wins validation (lowest MSE); exp_02 is worse on validation.
    mse_by_exp = {
        "exp_01_baseline_control": 0.10,
        "exp_02_region_balanced": 0.60,
    }
    monkeypatch.setattr(
        mod, "evaluate_candidate_validation", _make_validation_mock(mse_by_exp)
    )
    # The winner's full evaluation FAILS all compound gates. Selection is purely
    # validation-based, so gates never re-rank: only the val-winner is tested.
    stage_two_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        mod,
        "evaluate_stage_two",
        _make_stage_two_mock(stage_two_calls, all_gates_pass=False),
    )

    monkeypatch.setattr(sys, "argv", _run_args(env, run_name, max_experiments=2))
    mod.main()

    run_dir = tmp_path / "data" / "processed" / "modeling_autoresearch" / run_name
    assert len(stage_two_calls) == 1
    assert (
        Path(stage_two_calls[0]["candidate_checkpoint"]).parent.name
        == "exp_01_baseline_control"
    )
    summary = json.loads((run_dir / "final_summary.json").read_text(encoding="utf-8"))
    assert summary["selected_finalist"]["exp_id"] == "exp_01_baseline_control"
    assert summary["selected_finalist"]["validation_mse"] == 0.10
    assert summary["all_gates_pass"] is False
    assert summary["retained_exp_id"] is None
    assert summary["promoted"] is False
    assert summary["total_experiments"] == 2
    assert summary["rejection_reason"] == "selected_finalist_failed_compound_gates"
    decision = json.loads(
        (run_dir / "promotion_decision.json").read_text(encoding="utf-8")
    )
    assert decision["rejection_reason"] == "selected_finalist_failed_compound_gates"


def test_no_full_evaluation_while_any_candidate_paused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)
    env = _build_run_env(tmp_path)
    run_name = "run_paused_candidate"
    monkeypatch.setattr(mod, "prepare_active_dataset", _mock_prepare)

    train_calls: dict[str, Any] = {}

    def mock_train(*, dataset_path, split_csv, output_dir, config, resume):
        exp_dir = Path(output_dir)
        exp_name = exp_dir.name
        train_calls[exp_name] = True
        if exp_name == "exp_01_baseline_control":
            (exp_dir / "training_summary.json").write_text(
                json.dumps({"state": "paused"}), encoding="utf-8"
            )
            (exp_dir / "resume.pt").write_bytes(b"resume_state")
            return {"state": "paused"}
        ckpt = exp_dir / "candidate.pt"
        ckpt.write_bytes(b"candidate_data")
        (exp_dir / "training_summary.json").write_text(
            json.dumps({"state": "completed"}), encoding="utf-8"
        )
        return {"state": "completed", "candidate_checkpoint": str(ckpt)}

    monkeypatch.setattr(mod, "train_active_model", mock_train)

    validation_calls: list[str] = []
    base_validation = _make_validation_mock({})

    def tracking_validation(**kwargs: Any) -> dict[str, Any]:
        validation_calls.append(str(kwargs["candidate_checkpoint"]))
        return base_validation(**kwargs)

    monkeypatch.setattr(mod, "evaluate_candidate_validation", tracking_validation)
    stage_two_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        mod, "evaluate_stage_two", _make_stage_two_mock(stage_two_calls)
    )

    monkeypatch.setattr(sys, "argv", _run_args(env, run_name, max_experiments=2))
    mod.main()

    # The paused candidate blocks selection: zero full evaluations.
    assert len(stage_two_calls) == 0
    assert len(validation_calls) == 1

    run_dir = tmp_path / "data" / "processed" / "modeling_autoresearch" / run_name
    exp_records = [
        json.loads(line)
        for line in (run_dir / "experiments.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    by_id = {r["exp_id"]: r for r in exp_records}
    assert by_id["exp_01_baseline_control"]["status"] == "paused"
    assert by_id["exp_02_region_balanced"]["status"] == "validated"

    summary = json.loads((run_dir / "final_summary.json").read_text(encoding="utf-8"))
    assert summary["run_state"] == "paused"
    assert summary["selected_finalist"] is None
    assert summary["all_gates_pass"] is False
    assert summary["retained_exp_id"] is None


def test_legacy_full_eval_without_validation_quarantines_run_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)
    env = _build_run_env(tmp_path)
    run_name = "run_legacy_resume"
    monkeypatch.setattr(mod, "prepare_active_dataset", _mock_prepare)

    train_calls: dict[str, Any] = {}
    monkeypatch.setattr(mod, "train_active_model", _make_train_mock(train_calls))
    validation_calls: list[str] = []
    base_validation = _make_validation_mock(
        {
            "exp_01_baseline_control": 0.2,
            "exp_02_region_balanced": 0.4,
        }
    )

    def tracking_validation(**kwargs: Any) -> dict[str, Any]:
        validation_calls.append(str(kwargs["candidate_checkpoint"]))
        return base_validation(**kwargs)

    monkeypatch.setattr(mod, "evaluate_candidate_validation", tracking_validation)
    stage_two_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        mod, "evaluate_stage_two", _make_stage_two_mock(stage_two_calls)
    )

    run_args = _run_args(env, run_name, max_experiments=2)
    monkeypatch.setattr(sys, "argv", run_args)
    mod.main()

    run_dir = tmp_path / "data" / "processed" / "modeling_autoresearch" / run_name
    lines = [
        json.loads(line)
        for line in (run_dir / "experiments.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    validated_by_id = {r["exp_id"]: r for r in lines if r["status"] == "validated"}
    assert len(validation_calls) == 2
    assert len(stage_two_calls) == 1

    # Simulate the historical exposure artifact: completed records with full
    # stage-two evaluation (eval_decision_path) but no validation evidence
    # (old-style full-eval-only records that touched the held-out test set
    # before finalist selection). Both eval decision files exist on disk.
    for exp_id in ["exp_01_baseline_control", "exp_02_region_balanced"]:
        eval_path = run_dir / exp_id / "eval_decision.json"
        if not eval_path.exists():
            eval_path.write_text(
                json.dumps(
                    {
                        "all_gates_pass": True,
                        "candidate": {
                            "checkpoint": str(run_dir / exp_id / "candidate.pt"),
                            "sha256": compute_sha256(run_dir / exp_id / "candidate.pt"),
                        },
                        "baseline": {"sha256": "base_sha"},
                    }
                ),
                encoding="utf-8",
            )
    legacy_records = []
    for exp_id in ["exp_01_baseline_control", "exp_02_region_balanced"]:
        old = validated_by_id[exp_id]
        legacy_records.append(
            {
                "exp_id": exp_id,
                "hypothesis": old.get("hypothesis"),
                "status": "completed",
                "candidate_checkpoint": old["candidate_checkpoint"],
                "eval_decision_path": str(run_dir / exp_id / "eval_decision.json"),
                "all_gates_pass": True,
                "metrics": {"mae": 0.1, "rmse": 0.2, "pearson_corr": 0.9},
                "input_digest": old["input_digest"],
            }
        )
    (run_dir / "experiments.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in legacy_records), encoding="utf-8"
    )

    # Legacy records lacking validation evidence never pass the validator and
    # are detected as held-out test exposure.
    for rec in legacy_records:
        assert validate_experiment_record(rec) is False
    exposed = detect_heldout_test_exposure(legacy_records)
    assert len(exposed) == 2
    assert [r["exp_id"] for r in exposed] == [
        "exp_01_baseline_control",
        "exp_02_region_balanced",
    ]

    # Resume a quarantined run: nothing retrains, nothing re-validates,
    # nothing re-runs a full evaluation, and nothing is promoted.
    validation_calls.clear()
    stage_two_calls.clear()
    monkeypatch.setattr(sys, "argv", run_args + ["--resume"])
    mod.main()

    assert len(train_calls) == 2  # run-1 training only; no retraining on resume
    assert len(validation_calls) == 0  # no revalidation on quarantined resume
    assert len(stage_two_calls) == 0  # no full evaluation on quarantined resume

    # Historical exposure records are preserved, not deleted.
    final_lines = [
        json.loads(line)
        for line in (run_dir / "experiments.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(final_lines) == len(legacy_records)
    assert detect_heldout_test_exposure(final_lines) == exposed

    summary = json.loads((run_dir / "final_summary.json").read_text(encoding="utf-8"))
    assert summary["run_state"] == "rejected"
    assert summary["rejection_reason"] == EXPOSURE_REJECTION_REASON
    assert summary["rejection_reason"] == (
        "heldout_test_exposure_before_finalist_selection"
    )
    assert summary["all_gates_pass"] is False
    assert summary["promotion_evidence_valid"] is False
    assert summary["selected_finalist"] is None
    assert summary["retained_exp_id"] is None
    assert summary["retained_candidate"] is None
    assert summary["promoted"] is False
    assert summary["pending_final_evaluation"] is False
    assert summary["registry_status"] == "unchanged"
    exposure = summary["heldout_test_exposure"]
    assert exposure["detected"] is True
    assert exposure["count"] == 2
    assert exposure["exp_ids"] == [
        "exp_01_baseline_control",
        "exp_02_region_balanced",
    ]
    req_batch = summary["requested_annotation_batch"]
    assert req_batch["min_fresh_test_human_rows"] >= EXPOSURE_MIN_FRESH_TEST_ROWS
    assert req_batch["target_test_human_rows"] >= EXPOSURE_MIN_FRESH_TEST_ROWS
    assert req_batch["retained_validation_rows"] == FIXED_VALIDATION_SELECTION_ROWS
    assert req_batch["validation_selection_unchanged"] is True
    assert req_batch["overlap_constraints"] == {
        "current_run_test_rows": 0,
        "control_rows": 0,
    }
    assert "geographically" in req_batch["sampling_strategy"]
    assert "fresh" in req_batch["sampling_strategy"]

    decision = json.loads(
        (run_dir / "promotion_decision.json").read_text(encoding="utf-8")
    )
    assert decision["all_gates_pass"] is False
    assert decision["promotion_evidence_valid"] is False
    assert decision["rejection_reason"] == EXPOSURE_REJECTION_REASON
    assert decision["selected_finalist_exp_id"] is None
    assert decision["validation_mse"] is None
    assert decision["retained_candidate"] is None
    assert decision["registry_status"] == "unchanged"
    assert decision["heldout_test_exposure"]["detected"] is True
    assert decision["heldout_test_exposure"]["count"] == 2
    assert decision["heldout_test_exposure"]["exp_ids"] == [
        "exp_01_baseline_control",
        "exp_02_region_balanced",
    ]
    assert (
        decision["requested_annotation_batch"]["min_fresh_test_human_rows"]
        >= EXPOSURE_MIN_FRESH_TEST_ROWS
    )
    assert (
        decision["requested_annotation_batch"]["retained_validation_rows"]
        == FIXED_VALIDATION_SELECTION_ROWS
    )


def test_resume_reuses_full_evidence_without_rerunning_validation_or_full_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)
    env = _build_run_env(tmp_path)
    run_name = "run_resume_reuse"
    monkeypatch.setattr(mod, "prepare_active_dataset", _mock_prepare)

    train_calls: dict[str, Any] = {}
    monkeypatch.setattr(mod, "train_active_model", _make_train_mock(train_calls))
    validation_calls: list[str] = []
    base_validation = _make_validation_mock(
        {
            "exp_01_baseline_control": 0.2,
            "exp_02_region_balanced": 0.4,
        }
    )

    def tracking_validation(**kwargs: Any) -> dict[str, Any]:
        validation_calls.append(str(kwargs["candidate_checkpoint"]))
        return base_validation(**kwargs)

    monkeypatch.setattr(mod, "evaluate_candidate_validation", tracking_validation)
    stage_two_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        mod, "evaluate_stage_two", _make_stage_two_mock(stage_two_calls)
    )

    run_args = _run_args(env, run_name, max_experiments=2)
    monkeypatch.setattr(sys, "argv", run_args)
    mod.main()

    run_dir = tmp_path / "data" / "processed" / "modeling_autoresearch" / run_name
    jsonl_path = run_dir / "experiments.jsonl"
    first_run_lines = [
        line
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(first_run_lines) == 3  # 2 validated + 1 completed finalist
    assert len(train_calls) == 2
    assert len(validation_calls) == 2
    assert len(stage_two_calls) == 1

    # Resume a fully-completed run: nothing retrains, nothing re-validates,
    # nothing re-runs the full evaluation.
    monkeypatch.setattr(sys, "argv", run_args + ["--resume"])
    mod.main()

    assert len(train_calls) == 2
    assert len(validation_calls) == 2
    assert len(stage_two_calls) == 1
    assert jsonl_path.read_text(encoding="utf-8").splitlines() == first_run_lines

    summary = json.loads((run_dir / "final_summary.json").read_text(encoding="utf-8"))
    assert summary["run_state"] == "completed"
    assert summary["selected_finalist"]["exp_id"] == "exp_01_baseline_control"
    assert summary["selected_finalist"]["full_evaluation"]["all_gates_pass"] is True
    assert summary["all_gates_pass"] is True
    assert summary["retained_exp_id"] == "exp_01_baseline_control"
    assert summary["pending_final_evaluation"] is False


def test_exposure_annotation_request_contract() -> None:
    req = build_exposure_annotation_request(
        observed_test_samples=68, observed_val_samples=64
    )
    # At least 20 fresh, untouched test rows are requested.
    assert req["min_fresh_test_human_rows"] >= 20
    assert req["target_test_human_rows"] >= 20
    assert req["needed_fresh_test_human_rows"] >= 20
    # Exposed rows are never counted as satisfying the request.
    assert req["observed_expanded_test_samples"] == 68
    # Zero overlap against current-run test rows and control rows.
    assert req["overlap_constraints"] == {
        "current_run_test_rows": 0,
        "control_rows": 0,
    }
    assert "geographically" in req["sampling_strategy"]
    assert "fresh" in req["sampling_strategy"]
    assert "no_current_or_control_overlap" in req["sampling_strategy"]
    # The fixed 64-row validation selection is retained unchanged.
    assert req["retained_validation_rows"] == 64
    assert req["validation_selection_unchanged"] is True


def test_clean_run_resume_remains_promotion_eligible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)
    env = _build_run_env(tmp_path)
    run_name = "run_clean_promo"
    monkeypatch.setattr(mod, "prepare_active_dataset", _mock_prepare)

    train_calls: dict[str, Any] = {}
    monkeypatch.setattr(mod, "train_active_model", _make_train_mock(train_calls))
    validation_calls: list[str] = []
    base_validation = _make_validation_mock(
        {
            "exp_01_baseline_control": 0.2,
            "exp_02_region_balanced": 0.4,
        }
    )

    def tracking_validation(**kwargs: Any) -> dict[str, Any]:
        validation_calls.append(str(kwargs["candidate_checkpoint"]))
        return base_validation(**kwargs)

    monkeypatch.setattr(mod, "evaluate_candidate_validation", tracking_validation)
    stage_two_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        mod, "evaluate_stage_two", _make_stage_two_mock(stage_two_calls)
    )

    run_args = _run_args(env, run_name, max_experiments=2)
    monkeypatch.setattr(sys, "argv", run_args)
    mod.main()

    run_dir = tmp_path / "data" / "processed" / "modeling_autoresearch" / run_name
    jsonl_path = run_dir / "experiments.jsonl"
    first_run_lines = [
        line
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Clean run: every candidate has validation evidence and exactly one
    # validation-selected full record (the finalist) exists.
    assert len(first_run_lines) == 3
    assert len(validation_calls) == 2
    assert len(stage_two_calls) == 1
    all_records = [json.loads(line) for line in first_run_lines]
    assert detect_heldout_test_exposure(all_records) == []
    assert all(has_validation_evidence(r) for r in all_records)

    # Resume of the clean run stays promotion-eligible: evidence valid, no
    # exposure, retained candidate present, nothing retrains or re-evaluates.
    monkeypatch.setattr(sys, "argv", run_args + ["--resume"])
    mod.main()

    assert len(train_calls) == 2
    assert len(validation_calls) == 2
    assert len(stage_two_calls) == 1
    assert jsonl_path.read_text(encoding="utf-8").splitlines() == first_run_lines

    summary = json.loads((run_dir / "final_summary.json").read_text(encoding="utf-8"))
    assert summary["run_state"] == "completed"
    assert summary["promotion_evidence_valid"] is True
    assert summary["heldout_test_exposure"] == {
        "detected": False,
        "count": 0,
        "exp_ids": [],
    }
    assert summary["all_gates_pass"] is True
    assert summary["retained_exp_id"] == "exp_01_baseline_control"
    assert summary["retained_candidate"] is not None
    assert summary["retained_candidate"]["exp_id"] == "exp_01_baseline_control"
    assert summary["rejection_reason"] is None
    assert summary["requested_annotation_batch"] is None

    decision = json.loads(
        (run_dir / "promotion_decision.json").read_text(encoding="utf-8")
    )
    assert decision["promotion_evidence_valid"] is True
    assert decision["heldout_test_exposure"]["detected"] is False
    assert decision["all_gates_pass"] is True
    assert decision["retained_candidate"] is not None
    assert decision["registry_status"] == "unchanged"  # --promote not requested


def test_resume_rejects_reused_candidate_whose_training_provenance_drifted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)
    env = _build_run_env(tmp_path)
    run_name = "run_provenance_drift"
    monkeypatch.setattr(mod, "prepare_active_dataset", _mock_prepare)
    train_calls: dict[str, Any] = {}
    trusted_train = _make_train_mock(train_calls)
    monkeypatch.setattr(mod, "train_active_model", trusted_train)
    validation_calls: list[str] = []
    base_validation = _make_validation_mock(
        {"exp_01_baseline_control": 0.2, "exp_02_region_balanced": 0.4}
    )

    def tracking_validation(**kwargs: Any) -> dict[str, Any]:
        validation_calls.append(Path(kwargs["candidate_checkpoint"]).parent.name)
        return base_validation(**kwargs)

    monkeypatch.setattr(mod, "evaluate_candidate_validation", tracking_validation)
    monkeypatch.setattr(mod, "evaluate_stage_two", _make_stage_two_mock([]))
    run_args = _run_args(env, run_name, max_experiments=2)
    monkeypatch.setattr(sys, "argv", run_args)
    mod.main()
    assert validation_calls == ["exp_01_baseline_control", "exp_02_region_balanced"]

    # exp_01's completed candidate no longer matches the current training
    # sources: train_active_model's resume admission rejects it.
    def drifted_train(*, dataset_path, split_csv, output_dir, config, resume):
        if Path(output_dir).name == "exp_01_baseline_control" and resume:
            raise RuntimeError("completed summary hashes do not match requested inputs")
        return trusted_train(
            dataset_path=dataset_path,
            split_csv=split_csv,
            output_dir=output_dir,
            config=config,
            resume=resume,
        )

    monkeypatch.setattr(mod, "train_active_model", drifted_train)
    monkeypatch.setattr(sys, "argv", run_args + ["--resume"])
    mod.main()

    run_dir = tmp_path / "data" / "processed" / "modeling_autoresearch" / run_name
    records = [
        json.loads(line)
        for line in (run_dir / "experiments.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    newest = {rec["exp_id"]: rec for rec in records}
    # The drifted candidate is never reused as validated/completed evidence.
    assert newest["exp_01_baseline_control"]["status"] == "failed"
    assert "do not match" in newest["exp_01_baseline_control"]["error"]
    # The intact candidate is reused without re-validation.
    assert newest["exp_02_region_balanced"]["status"] == "validated"
    assert validation_calls == ["exp_01_baseline_control", "exp_02_region_balanced"]
    summary = json.loads((run_dir / "final_summary.json").read_text(encoding="utf-8"))
    assert summary["selected_finalist"] is None


def test_standard_resume_rejects_tampered_prepared_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)
    env = _build_run_env(tmp_path)
    run_name = "run_standard_prepared_binding"
    monkeypatch.setattr(mod, "prepare_active_dataset", _mock_prepare)
    train_calls: dict[str, Any] = {}
    monkeypatch.setattr(mod, "train_active_model", _make_train_mock(train_calls))
    monkeypatch.setattr(mod, "evaluate_candidate_validation", _make_validation_mock({}))
    monkeypatch.setattr(mod, "evaluate_stage_two", _make_stage_two_mock([]))
    run_args = _run_args(env, run_name, max_experiments=1)
    monkeypatch.setattr(sys, "argv", run_args)
    mod.main()

    run_dir = tmp_path / "data" / "processed" / "modeling_autoresearch" / run_name
    prep_manifest = json.loads(
        (run_dir / "prepared_dataset_manifest.json").read_text(encoding="utf-8")
    )
    assert prep_manifest["mode"] == "standard"
    assert prep_manifest["stage1_handoff_sha256"] == compute_sha256(env["handoff"])

    (run_dir / "prepared_dataset.npz").write_bytes(b"swapped_dataset")
    monkeypatch.setattr(sys, "argv", run_args + ["--resume"])
    with pytest.raises(ValueError, match="Prepared dataset SHA-256 mismatch"):
        mod.main()
    assert len(train_calls) == 1


def test_dry_run_publishes_runnable_execution_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    import shlex

    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)
    env = _build_run_env(tmp_path)
    run_name = "run_plan_then_execute"
    monkeypatch.setattr(mod, "prepare_active_dataset", _mock_prepare)
    train_calls: dict[str, Any] = {}
    monkeypatch.setattr(mod, "train_active_model", _make_train_mock(train_calls))
    monkeypatch.setattr(mod, "evaluate_candidate_validation", _make_validation_mock({}))
    monkeypatch.setattr(mod, "evaluate_stage_two", _make_stage_two_mock([]))

    plan_args = _run_args(env, run_name, max_experiments=2) + ["--dry-run"]
    monkeypatch.setattr(sys, "argv", plan_args)
    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code == 0

    run_dir = tmp_path / "data" / "processed" / "modeling_autoresearch" / run_name
    planned = [
        json.loads(line)
        for line in (run_dir / "experiments.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    commands = {rec["command"] for rec in planned}
    assert len(commands) == 1
    argv = shlex.split(commands.pop())
    assert argv[:4] == ["uv", "run", "python", mod.ORCHESTRATOR_SCRIPT]
    assert (mod.PROJECT_ROOT / mod.ORCHESTRATOR_SCRIPT).is_file()
    assert "--dry-run" not in argv and "--resume" not in argv

    # Running the published command executes the plan through this workflow.
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", [mod.ORCHESTRATOR_SCRIPT, *argv[4:]])
    mod.main()
    assert "METRIC dry_run_plan_superseded=1" in capsys.readouterr().out
    assert set(train_calls) == {"exp_01_baseline_control", "exp_02_region_balanced"}
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["dry_run"] is False
    assert (run_dir / "final_summary.json").is_file()

    # Executed evidence is never superseded by re-running the command.
    with pytest.raises(FileExistsError):
        mod.main()


def test_dry_run_without_thresholds_publishes_no_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)
    env = _build_run_env(tmp_path)
    run_name = "run_plan_without_thresholds"
    plan_args = [
        arg
        for arg in _run_args(env, run_name, max_experiments=1)
        if arg not in ("--thresholds-json", str(env["thresh_json"]))
    ] + ["--dry-run"]
    monkeypatch.setattr(sys, "argv", plan_args)
    with pytest.raises(SystemExit):
        mod.main()
    run_dir = tmp_path / "data" / "processed" / "modeling_autoresearch" / run_name
    (planned,) = [
        json.loads(line)
        for line in (run_dir / "experiments.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert planned["command"] is None


def test_admitted_checkpoint_hidden_dim_reads_capacity_and_fails_closed(
    tmp_path: Path,
) -> None:
    undeclared = _write_regression_checkpoint(tmp_path / "undeclared.pt", hidden_dim=16)
    assert admitted_checkpoint_hidden_dim(undeclared, compute_sha256(undeclared)) == 16

    declared = _write_regression_checkpoint(
        tmp_path / "declared.pt", hidden_dim=12, declared_hidden_dim=12
    )
    assert admitted_checkpoint_hidden_dim(declared, compute_sha256(declared)) == 12

    conflicting = _write_regression_checkpoint(
        tmp_path / "conflicting.pt", hidden_dim=12, declared_hidden_dim=256
    )
    with pytest.raises(ValueError, match="disagrees with its model state"):
        admitted_checkpoint_hidden_dim(conflicting, compute_sha256(conflicting))

    # Bytes that no longer match the admitted identity are never trusted.
    with pytest.raises(ValueError, match="SHA-256 changed"):
        admitted_checkpoint_hidden_dim(undeclared, compute_sha256(declared))


def test_human_finetune_candidate_ladder_four_configs(tmp_path: Path) -> None:
    baseline = _write_regression_checkpoint(tmp_path / "baseline.pt", hidden_dim=16)
    baseline_sha = compute_sha256(baseline)
    ladder = build_human_finetune_candidate_ladder(
        baseline_checkpoint_path=baseline,
        baseline_checkpoint_sha256=baseline_sha,
        hidden_dim=admitted_checkpoint_hidden_dim(baseline, baseline_sha),
        max_experiments=4,
        seed=42,
        device="cpu",
    )
    # Every candidate fine-tunes the admitted checkpoint's exact capacity,
    # not the ActiveTrainingConfig default.
    assert {cand["config"].hidden_dim for cand in ladder} == {16}
    assert {cand["config"].initial_checkpoint_sha256 for cand in ladder} == {
        baseline_sha
    }
    assert len(ladder) == 4
    exp_ids = [cand["exp_id"] for cand in ladder]
    assert exp_ids == [
        "exp_01_human_only_mse_lr1e5",
        "exp_02_human_only_mse_lr5e5",
        "exp_03_human_only_mse_lr1e4",
        "exp_04_human_only_huber_lr5e5",
    ]

    # Verify configs
    c1 = ladder[0]["config"]
    assert getattr(c1, "human_only_training", False) is True
    assert getattr(c1, "batch_size", 256) == 32
    assert getattr(c1, "epochs", 5) == 20
    assert getattr(c1, "learning_rate", 5e-5) == 1e-5
    assert getattr(c1, "seed", 42) == 42
    assert getattr(c1, "loss_function", "mse") == "mse"

    c2 = ladder[1]["config"]
    assert getattr(c2, "learning_rate", 5e-5) == 5e-5

    c3 = ladder[2]["config"]
    assert getattr(c3, "learning_rate", 5e-5) == 1e-4

    c4 = ladder[3]["config"]
    assert getattr(c4, "learning_rate", 5e-5) == 5e-5
    assert getattr(c4, "loss_function", "huber") == "huber"


def test_human_finetune_mode_cli_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Test --mode human_finetune with --promote is rejected
    test_args = [
        "run_active_scenic_autoresearch.py",
        "--mode",
        "human_finetune",
        "--promote",
        "--expanded-benchmark-csv",
        "exp.csv",
        "--control-benchmark-csv",
        "ctrl.csv",
        "--control-dataset",
        "ctrl.csv",
        "--route-qa-json",
        "route.json",
        "--supplemental-annotations",
        "supp.csv",
        "--supplemental-annotations-sha256",
        "a" * 64,
        "--supplemental-benchmark-sha256",
        "b" * 64,
    ]
    monkeypatch.setattr(sys, "argv", test_args)
    with pytest.raises(ValueError, match="strictly forbidden in human_finetune mode"):
        parse_args()

    # Test --mode human_finetune without supplemental flags is rejected
    missing_supp_args = [
        "run_active_scenic_autoresearch.py",
        "--mode",
        "human_finetune",
        "--expanded-benchmark-csv",
        "exp.csv",
        "--control-benchmark-csv",
        "ctrl.csv",
        "--control-dataset",
        "ctrl.csv",
        "--route-qa-json",
        "route.json",
    ]
    monkeypatch.setattr(sys, "argv", missing_supp_args)
    with pytest.raises(ValueError, match="requires --supplemental-annotations"):
        parse_args()


def test_human_finetune_orchestrator_execution_and_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)

    env = _build_run_env(tmp_path)
    run_name = "test_human_finetune_run"

    # Mocks
    train_calls = []
    validation_calls = []
    stage_two_calls = []
    promo_calls = []

    def _mock_train(dataset_path, split_csv, output_dir, config, resume):
        reused = _reused_completed_candidate(output_dir, resume)
        if reused is not None:
            return reused
        train_calls.append((output_dir.name, config))
        ckpt = _write_completed_candidate(output_dir)
        return {
            "state": "completed",
            "candidate_checkpoint": str(ckpt),
            "candidate_checkpoint_sha256": compute_sha256(ckpt),
            "metrics": {"train_loss": 0.01},
        }

    def _mock_val_eval(
        dataset_path,
        candidate_checkpoint,
        baseline_checkpoint,
        expanded_benchmark_csv,
        output_path,
        min_supported_slice_samples=5,
        device=None,
    ):
        exp_id = Path(candidate_checkpoint).parent.name
        validation_calls.append(exp_id)

        # MSE values for deterministic selection: exp_03 has lowest MSE (0.02)
        mse_map = {
            "exp_01_human_only_mse_lr1e5": 0.08,
            "exp_02_human_only_mse_lr5e5": 0.05,
            "exp_03_human_only_mse_lr1e4": 0.02,
            "exp_04_human_only_huber_lr5e5": 0.03,
        }
        mse_val = mse_map.get(exp_id, 0.10)
        res = {
            "candidate": {
                "checkpoint": str(candidate_checkpoint),
                "sha256": compute_sha256(candidate_checkpoint),
            },
            "baseline": {
                "checkpoint": str(baseline_checkpoint),
                "sha256": compute_sha256(baseline_checkpoint),
            },
            "candidate_metrics": {"mse": mse_val, "samples": 64},
            **_bound_improvement(mse_val, 0.01),
        }
        Path(output_path).write_text(json.dumps(res), encoding="utf-8")
        return res

    def _mock_stage_two(*args, **kwargs):
        stage_two_calls.append(args)
        raise AssertionError(
            "evaluate_stage_two must NEVER be called in human_finetune mode"
        )

    def _mock_promote(*args, **kwargs):
        promo_calls.append(args)
        raise AssertionError(
            "promote_from_decision must NEVER be called in human_finetune mode"
        )

    monkeypatch.setattr(mod, "train_active_model", _mock_train)
    monkeypatch.setattr(mod, "evaluate_candidate_validation", _mock_val_eval)
    monkeypatch.setattr(mod, "evaluate_stage_two", _mock_stage_two)
    monkeypatch.setattr(mod, "promote_from_decision", _mock_promote)
    monkeypatch.setattr(mod, "count_expanded_val_samples", lambda p: 64)
    monkeypatch.setattr(
        mod,
        "validate_supplemental",
        lambda **kwargs: {
            "supplemental_benchmark_valid": 1,
            "supplemental_rows": 5,
            "supplemental_val_rows": 5,
            "supplemental_test_rows": 0,
            "supplemental_skipped_rows": 0,
        },
    )
    monkeypatch.setattr(
        mod,
        "prepare_active_dataset",
        lambda handoff, output, **kwargs: _mock_prepare(
            handoff,
            output,
            supplemental_benchmark_sha256=kwargs.get("supplemental_benchmark_sha256"),
        ),
    )

    run_args = [
        "run_active_scenic_autoresearch.py",
        "--mode",
        "human_finetune",
        "--handoff",
        str(env["handoff"]),
        "--run-name",
        run_name,
        "--max-experiments",
        "4",
        "--expanded-benchmark-csv",
        str(env["expanded_benchmark"]),
        "--control-benchmark-csv",
        str(env["control_benchmark"]),
        "--control-dataset",
        str(env["control_dataset"]),
        "--route-qa-json",
        str(env["route_qa"]),
        "--thresholds-json",
        str(env["thresholds"]),
        "--supplemental-annotations",
        str(env["supplemental_annotations"]),
        "--supplemental-annotations-sha256",
        env["supplemental_annotations_sha256"],
        "--supplemental-benchmark-sha256",
        env["supplemental_benchmark_sha256"],
    ]

    monkeypatch.setattr(sys, "argv", run_args)
    mod.main()

    # Proof: No full evaluation or promotion calls were made
    assert len(stage_two_calls) == 0
    assert len(promo_calls) == 0
    # 4 ladder candidates + 1 canonical seed+1 confirmation run
    assert len(train_calls) == 5
    assert len(validation_calls) == 5
    assert "exp_05_confirmation_seed43" in [c[0] for c in train_calls]
    # Every candidate (and the confirmation) fine-tunes at the admitted active
    # checkpoint's capacity (hidden_dim=8), not the 256 config default.
    assert {c[1].hidden_dim for c in train_calls} == {8}

    run_dir = tmp_path / "data" / "processed" / "modeling_autoresearch" / run_name

    # Check final summary artifact
    summary = json.loads((run_dir / "final_summary.json").read_text(encoding="utf-8"))
    assert summary["mode"] == "human_finetune"
    assert summary["strategy"] == "human_finetune_validation_only"
    assert summary["run_state"] == "validation_only_complete"
    assert summary["promoted"] is False
    assert summary["registry_status"] == "unchanged"
    assert summary["rejection_reason"] == "fresh_heldout_test_required"
    assert summary["selected_finalist"] is not None
    assert summary["selected_finalist"]["exp_id"] == "exp_03_human_only_mse_lr1e4"
    assert (
        summary["best_validation_candidate"]["exp_id"] == "exp_03_human_only_mse_lr1e4"
    )
    assert summary["pending_final_evaluation"] is True
    assert summary["selected_finalist"]["validation_mse"] == 0.02
    assert summary["requested_annotation_batch"]["target_test_human_rows"] == 20
    assert (
        summary["requested_annotation_batch"]["sampling_strategy"]
        == "fresh_geographically_isolated_test_labels"
    )

    # Check promotion decision artifact
    decision = json.loads(
        (run_dir / "promotion_decision.json").read_text(encoding="utf-8")
    )
    assert decision["mode"] == "human_finetune"
    assert decision["state"] == "validation_only_complete"
    assert decision["promoted"] is False
    assert decision["registry_status"] == "unchanged"
    assert decision["selected_finalist_exp_id"] == "exp_03_human_only_mse_lr1e4"
    assert decision["best_validation_candidate_exp_id"] == "exp_03_human_only_mse_lr1e4"
    assert decision["validation_mse"] == 0.02
    assert decision["rejection_reason"] == "fresh_heldout_test_required"

    # Canonical seed+1 confirmation evidence is generated, bound, and gating.
    conf_summary = json.loads(
        (run_dir / "confirmation_summary.json").read_text(encoding="utf-8")
    )
    assert conf_summary["state"] == "passed"
    assert conf_summary["confirmation_seed"] == 43
    assert conf_summary["source_exp_id"] == "exp_03_human_only_mse_lr1e4"
    assert conf_summary["source_config"]["seed"] == 42
    assert conf_summary["heldout_test_evaluated"] is False
    assert conf_summary["mse_improvement"] == pytest.approx(0.01)
    assert conf_summary["baseline_checkpoint_sha256"] == compute_sha256(
        env["baseline_ckpt"]
    )
    assert conf_summary["expanded_benchmark_sha256"] == compute_sha256(
        env["expanded_benchmark"]
    )
    assert (
        conf_summary["supplemental_benchmark_sha256"]
        == env["supplemental_benchmark_sha256"]
    )
    assert summary["confirmation_seed"] == 43
    assert summary["confirmation_passed"] is True
    assert summary["confirmation_seed_failed"] is False
    assert decision["confirmation_seed"] == 43
    assert decision["confirmation_passed"] is True
    assert decision["confirmation_seed_failed"] is False

    # Prepared-dataset provenance manifest exists for verified resume reuse.
    prep_manifest = json.loads(
        (run_dir / "prepared_dataset_manifest.json").read_text(encoding="utf-8")
    )
    assert prep_manifest["mode"] == "human_finetune"
    assert prep_manifest["dataset_sha256"] == compute_sha256(
        run_dir / "prepared_dataset.npz"
    )
    assert (
        prep_manifest["preparation_evidence"]["supplemental_benchmark"]["sha256"]
        == env["supplemental_benchmark_sha256"]
    )


def test_human_finetune_orchestrator_no_validation_improvement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)

    env = _build_run_env(tmp_path)
    run_name = "test_human_finetune_no_improve_run"

    train_calls = []
    validation_calls = []

    def _mock_train(dataset_path, split_csv, output_dir, config, resume):
        train_calls.append(output_dir.name)
        ckpt = output_dir / "candidate_model.pt"
        ckpt.write_bytes(f"ckpt_{output_dir.name}".encode())
        return {
            "state": "completed",
            "candidate_checkpoint": str(ckpt),
            "candidate_checkpoint_sha256": compute_sha256(ckpt),
            "metrics": {"train_loss": 0.05},
        }

    def _mock_val_eval(
        dataset_path,
        candidate_checkpoint,
        baseline_checkpoint,
        expanded_benchmark_csv,
        output_path,
        min_supported_slice_samples=5,
        device=None,
    ):
        exp_id = Path(candidate_checkpoint).parent.name
        validation_calls.append(exp_id)
        res = {
            "candidate": {
                "checkpoint": str(candidate_checkpoint),
                "sha256": compute_sha256(candidate_checkpoint),
            },
            "baseline": {
                "checkpoint": str(baseline_checkpoint),
                "sha256": compute_sha256(baseline_checkpoint),
            },
            "candidate_metrics": {"mse": 2.92},
            "mse_improvement": -0.48,
        }
        Path(output_path).write_text(json.dumps(res), encoding="utf-8")
        return res

    monkeypatch.setattr(mod, "train_active_model", _mock_train)
    monkeypatch.setattr(mod, "evaluate_candidate_validation", _mock_val_eval)
    monkeypatch.setattr(
        mod,
        "evaluate_stage_two",
        lambda *a, **k: pytest.fail("Should not call evaluate_stage_two"),
    )
    monkeypatch.setattr(
        mod,
        "promote_from_decision",
        lambda *a, **k: pytest.fail("Should not call promote"),
    )
    monkeypatch.setattr(mod, "count_expanded_val_samples", lambda p: 64)
    monkeypatch.setattr(
        mod,
        "validate_supplemental",
        lambda **kwargs: {
            "supplemental_benchmark_valid": 1,
            "supplemental_rows": 5,
            "supplemental_val_rows": 5,
            "supplemental_test_rows": 0,
            "supplemental_skipped_rows": 0,
        },
    )
    monkeypatch.setattr(
        mod,
        "prepare_active_dataset",
        lambda handoff, output, **kwargs: _mock_prepare(
            handoff,
            output,
            supplemental_benchmark_sha256=kwargs.get("supplemental_benchmark_sha256"),
        ),
    )

    run_args = [
        "run_active_scenic_autoresearch.py",
        "--mode",
        "human_finetune",
        "--handoff",
        str(env["handoff"]),
        "--run-name",
        run_name,
        "--max-experiments",
        "4",
        "--expanded-benchmark-csv",
        str(env["expanded_benchmark"]),
        "--control-benchmark-csv",
        str(env["control_benchmark"]),
        "--control-dataset",
        str(env["control_dataset"]),
        "--route-qa-json",
        str(env["route_qa"]),
        "--thresholds-json",
        str(env["thresholds"]),
        "--supplemental-annotations",
        str(env["supplemental_annotations"]),
        "--supplemental-annotations-sha256",
        env["supplemental_annotations_sha256"],
        "--supplemental-benchmark-sha256",
        env["supplemental_benchmark_sha256"],
    ]

    monkeypatch.setattr(sys, "argv", run_args)
    mod.main()

    run_dir = tmp_path / "data" / "processed" / "modeling_autoresearch" / run_name
    summary = json.loads((run_dir / "final_summary.json").read_text(encoding="utf-8"))
    assert summary["run_state"] == "validation_only_complete"
    assert summary["promoted"] is False
    assert summary["pending_final_evaluation"] is False
    assert summary["rejection_reason"] == "no_validation_improvement"
    assert summary["selected_finalist"] is None
    assert summary["best_validation_candidate"] is not None
    assert summary["requested_annotation_batch"] is None

    decision = json.loads(
        (run_dir / "promotion_decision.json").read_text(encoding="utf-8")
    )
    assert decision["rejection_reason"] == "no_validation_improvement"
    assert decision["selected_finalist_exp_id"] is None
    assert decision["best_validation_candidate_exp_id"] is not None
    assert decision["requested_annotation_batch"] is None

    # Without a positive best-candidate improvement no confirmation is attempted
    # and the terminal artifacts still carry the confirmation fields.
    assert not (run_dir / "confirmation_summary.json").exists()
    assert summary["confirmation_seed"] is None
    assert summary["confirmation_passed"] is None
    assert summary["confirmation_seed_failed"] is False
    assert decision["confirmation_seed"] is None
    assert decision["confirmation_passed"] is None


def test_human_finetune_resume_behavior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)

    env = _build_run_env(tmp_path)
    run_name = "test_human_finetune_resume_run"

    train_calls = []
    val_calls = []

    def _mock_train(dataset_path, split_csv, output_dir, config, resume):
        reused = _reused_completed_candidate(output_dir, resume)
        if reused is not None:
            return reused
        train_calls.append(output_dir.name)
        ckpt = _write_completed_candidate(output_dir)
        return {
            "state": "completed",
            "candidate_checkpoint": str(ckpt),
            "candidate_checkpoint_sha256": compute_sha256(ckpt),
        }

    def _mock_val_eval(
        dataset_path,
        candidate_checkpoint,
        baseline_checkpoint,
        expanded_benchmark_csv,
        output_path,
        **kwargs,
    ):
        exp_id = Path(candidate_checkpoint).parent.name
        val_calls.append(exp_id)
        res = {
            "candidate": {
                "checkpoint": str(candidate_checkpoint),
                "sha256": compute_sha256(candidate_checkpoint),
            },
            "baseline": {
                "checkpoint": str(baseline_checkpoint),
                "sha256": compute_sha256(baseline_checkpoint),
            },
            "candidate_metrics": {"mse": 0.04},
            **_bound_improvement(0.04, 0.01),
        }
        Path(output_path).write_text(json.dumps(res), encoding="utf-8")
        return res

    monkeypatch.setattr(mod, "train_active_model", _mock_train)
    monkeypatch.setattr(mod, "evaluate_candidate_validation", _mock_val_eval)
    monkeypatch.setattr(
        mod,
        "evaluate_stage_two",
        lambda *a, **k: pytest.fail("Should not call evaluate_stage_two"),
    )
    monkeypatch.setattr(
        mod,
        "promote_from_decision",
        lambda *a, **k: pytest.fail("Should not call promote"),
    )
    monkeypatch.setattr(mod, "count_expanded_val_samples", lambda p: 64)
    monkeypatch.setattr(
        mod,
        "validate_supplemental",
        lambda **kwargs: {
            "supplemental_benchmark_valid": 1,
            "supplemental_rows": 5,
            "supplemental_val_rows": 5,
            "supplemental_test_rows": 0,
            "supplemental_skipped_rows": 0,
        },
    )
    monkeypatch.setattr(
        mod,
        "prepare_active_dataset",
        lambda handoff, output, **kwargs: _mock_prepare(
            handoff,
            output,
            supplemental_benchmark_sha256=kwargs.get("supplemental_benchmark_sha256"),
        ),
    )

    run_args = [
        "run_active_scenic_autoresearch.py",
        "--mode",
        "human_finetune",
        "--handoff",
        str(env["handoff"]),
        "--run-name",
        run_name,
        "--max-experiments",
        "4",
        "--expanded-benchmark-csv",
        str(env["expanded_benchmark"]),
        "--control-benchmark-csv",
        str(env["control_benchmark"]),
        "--control-dataset",
        str(env["control_dataset"]),
        "--route-qa-json",
        str(env["route_qa"]),
        "--thresholds-json",
        str(env["thresholds"]),
        "--supplemental-annotations",
        str(env["supplemental_annotations"]),
        "--supplemental-annotations-sha256",
        env["supplemental_annotations_sha256"],
        "--supplemental-benchmark-sha256",
        env["supplemental_benchmark_sha256"],
    ]

    # Initial run
    monkeypatch.setattr(sys, "argv", run_args)
    mod.main()

    assert len(train_calls) == 5
    assert len(val_calls) == 5
    assert "exp_05_confirmation_seed43" in val_calls

    run_dir = tmp_path / "data" / "processed" / "modeling_autoresearch" / run_name
    conf_path = run_dir / "confirmation_summary.json"
    assert conf_path.is_file()
    conf_before = conf_path.read_text(encoding="utf-8")
    summary_before = json.loads(
        (run_dir / "final_summary.json").read_text(encoding="utf-8")
    )

    # Resume run: nothing retrained or re-evaluated
    monkeypatch.setattr(sys, "argv", run_args + ["--resume"])
    mod.main()

    assert len(train_calls) == 5
    assert len(val_calls) == 5

    summary = json.loads((run_dir / "final_summary.json").read_text(encoding="utf-8"))
    assert summary["run_state"] == "validation_only_complete"
    assert summary["mode"] == "human_finetune"
    # Confirmation evidence is preserved byte-for-byte on an unchanged resume.
    assert conf_path.read_text(encoding="utf-8") == conf_before
    assert summary["confirmation_seed"] == 43
    assert summary["confirmation_passed"] is True
    assert summary["confirmation_seed_failed"] is False
    assert summary["confirmation_seed"] == summary_before["confirmation_seed"]
    assert summary["confirmation_passed"] == summary_before["confirmation_passed"]

    # Test manifest mode mismatch on resume (attempting standard mode on human_finetune run)
    mismatch_args = [a for a in run_args if a not in ("--mode", "human_finetune")] + [
        "--resume"
    ]
    monkeypatch.setattr(sys, "argv", mismatch_args)
    with pytest.raises(ValueError, match="mode mismatch"):
        mod.main()


def _install_human_mocks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    train_calls: list[str],
    val_calls: list[str],
    mse_by_exp: dict[str, float],
    improvement_by_exp: dict[str, float],
) -> dict[str, Any]:
    """Install the standard human_finetune mocks; returns the run env."""
    from scripts.modeling import run_active_scenic_autoresearch as mod

    env = _build_run_env(tmp_path)

    def _mock_train(dataset_path, split_csv, output_dir, config, resume):
        reused = _reused_completed_candidate(output_dir, resume)
        if reused is not None:
            return reused
        train_calls.append(output_dir.name)
        ckpt = _write_completed_candidate(output_dir)
        return {
            "state": "completed",
            "candidate_checkpoint": str(ckpt),
            "candidate_checkpoint_sha256": compute_sha256(ckpt),
            "metrics": {"train_loss": 0.01},
        }

    def _mock_val_eval(
        dataset_path,
        candidate_checkpoint,
        baseline_checkpoint,
        expanded_benchmark_csv,
        output_path,
        min_supported_slice_samples=5,
        device=None,
    ):
        exp_id = Path(candidate_checkpoint).parent.name
        val_calls.append(exp_id)
        mse = float(mse_by_exp.get(exp_id, 0.5))
        improvement = float(improvement_by_exp.get(exp_id, 0.0))
        res = {
            "candidate": {
                "checkpoint": str(candidate_checkpoint),
                "sha256": compute_sha256(candidate_checkpoint),
            },
            "baseline": {
                "checkpoint": str(baseline_checkpoint),
                "sha256": compute_sha256(baseline_checkpoint),
            },
            "candidate_metrics": {"mse": mse, "samples": 64},
            **_bound_improvement(mse, improvement),
        }
        Path(output_path).write_text(json.dumps(res), encoding="utf-8")
        return res

    monkeypatch.setattr(mod, "train_active_model", _mock_train)
    monkeypatch.setattr(mod, "evaluate_candidate_validation", _mock_val_eval)
    monkeypatch.setattr(
        mod,
        "evaluate_stage_two",
        lambda *a, **k: pytest.fail(
            "evaluate_stage_two must never run in human_finetune mode"
        ),
    )
    monkeypatch.setattr(
        mod,
        "promote_from_decision",
        lambda *a, **k: pytest.fail(
            "promote_from_decision must never run in human_finetune mode"
        ),
    )
    monkeypatch.setattr(mod, "count_expanded_val_samples", lambda p: 64)
    monkeypatch.setattr(
        mod,
        "validate_supplemental",
        lambda **kwargs: {
            "supplemental_benchmark_valid": 1,
            "supplemental_rows": 5,
            "supplemental_val_rows": 5,
            "supplemental_test_rows": 0,
            "supplemental_skipped_rows": 0,
        },
    )
    monkeypatch.setattr(
        mod,
        "prepare_active_dataset",
        lambda handoff, output, **kwargs: _mock_prepare(
            handoff,
            output,
            supplemental_benchmark_sha256=kwargs.get("supplemental_benchmark_sha256"),
        ),
    )
    return env


def _human_run_args(env: dict[str, Any], run_name: str) -> list[str]:
    return [
        "run_active_scenic_autoresearch.py",
        "--mode",
        "human_finetune",
        "--handoff",
        str(env["handoff"]),
        "--run-name",
        run_name,
        "--max-experiments",
        "4",
        "--expanded-benchmark-csv",
        str(env["expanded_benchmark"]),
        "--control-benchmark-csv",
        str(env["control_benchmark"]),
        "--control-dataset",
        str(env["control_dataset"]),
        "--route-qa-json",
        str(env["route_qa"]),
        "--thresholds-json",
        str(env["thresholds"]),
        "--supplemental-annotations",
        str(env["supplemental_annotations"]),
        "--supplemental-annotations-sha256",
        env["supplemental_annotations_sha256"],
        "--supplemental-benchmark-sha256",
        env["supplemental_benchmark_sha256"],
    ]


def _write_valid_prepared_manifest(root: Path) -> tuple[Path, dict[str, Any]]:
    """Create a valid prepared dataset manifest fixture under root."""
    run_dir = root / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    dataset = run_dir / "prepared_dataset.npz"
    dataset.write_bytes(b"dataset_npz_data")
    split = run_dir / "prepared_split.csv"
    split.write_text("split,image_path\n", encoding="utf-8")
    handoff = root / "stage1_handoff.json"
    handoff.write_text("{}", encoding="utf-8")
    handoff_sha = compute_sha256(handoff)
    supp_sha = "b" * 64
    info = {
        "dataset_path": str(dataset),
        "dataset_sha256": compute_sha256(dataset),
        "split_path": str(split),
        "split_sha256": compute_sha256(split),
        "handoff_sha256": handoff_sha,
        "changed_rows": 1,
        "counts": {
            "rows": 6,
            "train": 1,
            "val": 5,
            "test": 0,
            "human": 1,
            "weak": 5,
        },
        "supplemental_benchmark": {
            "path": "supp.csv",
            "sha256": supp_sha,
            "expected_sha256": supp_sha,
            "rows": 6,
            "train": 1,
            "val": 5,
            "test": 0,
        },
    }
    manifest_path = run_dir / "prepared_dataset_manifest.json"
    write_prepared_dataset_manifest(
        manifest_path,
        mode="human_finetune",
        run_name="run_x",
        handoff_sha256=handoff_sha,
        supplemental_benchmark_sha256=supp_sha,
        dataset_info=info,
    )
    return manifest_path, {
        "mode": "human_finetune",
        "run_name": "run_x",
        "handoff_sha256": handoff_sha,
        "supplemental_benchmark_sha256": supp_sha,
    }


def test_human_finetune_prepared_manifest_valid_reuse(tmp_path: Path) -> None:
    manifest_path, env_vals = _write_valid_prepared_manifest(tmp_path / "valid")
    run_dir = manifest_path.parent
    result = validate_prepared_dataset_manifest(
        manifest_path,
        mode=env_vals["mode"],
        run_name=env_vals["run_name"],
        handoff_sha256=env_vals["handoff_sha256"],
        supplemental_benchmark_sha256=env_vals["supplemental_benchmark_sha256"],
        expected_dataset_path=run_dir / "prepared_dataset.npz",
        run_dir=run_dir,
    )
    assert result["dataset_sha256"] == compute_sha256(run_dir / "prepared_dataset.npz")
    assert result["split_sha256"] == compute_sha256(run_dir / "prepared_split.csv")
    assert result["split_path"] == str(run_dir / "prepared_split.csv")


def test_human_finetune_prepared_manifest_missing_fails_closed(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    missing = run_dir / "prepared_dataset_manifest.json"
    with pytest.raises(FileNotFoundError, match="prepared dataset manifest missing"):
        validate_prepared_dataset_manifest(
            missing,
            mode="human_finetune",
            run_name="run_x",
            handoff_sha256="a" * 64,
            supplemental_benchmark_sha256="b" * 64,
            expected_dataset_path=run_dir / "prepared_dataset.npz",
            run_dir=run_dir,
        )


def test_human_finetune_prepared_manifest_tampering_fails_closed(
    tmp_path: Path,
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    def _validate(root: Path, **overrides) -> tuple[Path, dict[str, Any]]:
        manifest_path, env_vals = _write_valid_prepared_manifest(root)
        run_dir = manifest_path.parent
        kwargs = dict(
            mode=env_vals["mode"],
            run_name=env_vals["run_name"],
            handoff_sha256=env_vals["handoff_sha256"],
            supplemental_benchmark_sha256=env_vals["supplemental_benchmark_sha256"],
            expected_dataset_path=run_dir / "prepared_dataset.npz",
            run_dir=run_dir,
        )
        kwargs.update(overrides)
        return manifest_path, kwargs

    # dataset file content tampered -> real file hash mismatch
    manifest_path, kwargs = _validate(tmp_path / "s1")
    (manifest_path.parent / "prepared_dataset.npz").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Prepared dataset SHA-256 mismatch"):
        validate_prepared_dataset_manifest(manifest_path, **kwargs)

    # recorded dataset_sha256 tampered -> mismatch against real file
    manifest_path, kwargs = _validate(tmp_path / "s2")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["dataset_sha256"] = "f" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_prepared_dataset_manifest(manifest_path, **kwargs)

    # mode tampered
    manifest_path, kwargs = _validate(tmp_path / "s3")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["mode"] = "standard"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="mode mismatch"):
        validate_prepared_dataset_manifest(manifest_path, **kwargs)

    # input binding mismatch: Stage-One handoff SHA
    manifest_path, kwargs = _validate(tmp_path / "s4")
    kwargs["handoff_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="stage1_handoff_sha256 mismatch"):
        validate_prepared_dataset_manifest(manifest_path, **kwargs)

    # input binding mismatch: supplemental benchmark SHA
    manifest_path, kwargs = _validate(tmp_path / "s5")
    kwargs["supplemental_benchmark_sha256"] = "c" * 64
    with pytest.raises(ValueError, match="supplemental_benchmark_sha256 mismatch"):
        validate_prepared_dataset_manifest(manifest_path, **kwargs)

    # a dataset prepared with an admitted supplemental benchmark is never
    # reused by an invocation that admits none (standard mode)
    manifest_path, kwargs = _validate(tmp_path / "s5b")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["mode"] = "standard"
    manifest["supplemental_benchmark_sha256"] = None
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    kwargs.update(mode="standard", supplemental_benchmark_sha256=None)
    with pytest.raises(
        ValueError, match="current invocation admits no supplemental benchmark"
    ):
        validate_prepared_dataset_manifest(manifest_path, **kwargs)

    # split sidecar deleted -> missing file fails closed
    manifest_path, kwargs = _validate(tmp_path / "s6")
    (manifest_path.parent / "prepared_split.csv").unlink()
    with pytest.raises(ValueError, match="prepared split file missing"):
        validate_prepared_dataset_manifest(manifest_path, **kwargs)

    # preparation evidence (merged train identity) stripped
    manifest_path, kwargs = _validate(tmp_path / "s7")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["preparation_evidence"] = {}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="preparation_evidence"):
        validate_prepared_dataset_manifest(manifest_path, **kwargs)

    # malformed JSON fails closed
    manifest_path, kwargs = _validate(tmp_path / "s8")
    manifest_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        validate_prepared_dataset_manifest(manifest_path, **kwargs)

    # prepared dataset file itself missing
    manifest_path, kwargs = _validate(tmp_path / "s9")
    (manifest_path.parent / "prepared_dataset.npz").unlink()
    with pytest.raises(ValueError, match="prepared dataset file missing"):
        validate_prepared_dataset_manifest(manifest_path, **kwargs)

    assert confirmation_exp_id(42) == "exp_05_confirmation_seed42"
    assert mod.PREPARED_DATASET_MANIFEST_SCHEMA_VERSION == 1


def _valid_confirmation_fixture(root: Path) -> tuple[Path, dict[str, Any]]:
    """Create a valid passed confirmation summary fixture under root."""
    run_dir = root / "run"
    conf_dir = run_dir / "exp_05_confirmation_seed43"
    conf_dir.mkdir(parents=True, exist_ok=True)
    ckpt = conf_dir / "candidate.pt"
    ckpt.write_bytes(b"confirmation_candidate")
    ckpt_sha = compute_sha256(ckpt)
    base_sha = "base" * 16
    val_path = conf_dir / "validation_decision.json"
    val_data = {
        "candidate": {"checkpoint": str(ckpt), "sha256": ckpt_sha},
        "baseline": {"checkpoint": "base.pt", "sha256": base_sha},
        "candidate_metrics": {"mse": 1.1, "samples": 64},
        **_bound_improvement(1.1, 0.4),
    }
    val_path.write_text(json.dumps(val_data), encoding="utf-8")
    summary = {
        "schema_version": 1,
        "state": "passed",
        "confirmation_seed": 43,
        "source_exp_id": "exp_03_human_only_mse_lr1e4",
        "source_config": {"seed": 42, "learning_rate": 1e-4},
        "candidate_checkpoint": str(ckpt),
        "candidate_checkpoint_sha256": ckpt_sha,
        "validation_decision_path": str(val_path),
        "validation_metrics": {"mse": 1.1, "samples": 64},
        "mse_improvement": val_data["mse_improvement"],
        "baseline_checkpoint_sha256": base_sha,
        "dataset_sha256": "d" * 64,
        "expanded_benchmark_sha256": "e" * 64,
        "supplemental_benchmark_sha256": "s" * 64,
        "handoff_sha256": "h" * 64,
        "heldout_test_evaluated": False,
    }
    summary_path = run_dir / "confirmation_summary.json"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    expected = {
        "expected_seed": 43,
        "source_exp_id": "exp_03_human_only_mse_lr1e4",
        "baseline_checkpoint_sha256": base_sha,
        "dataset_sha256": "d" * 64,
        "expanded_benchmark_sha256": "e" * 64,
        "supplemental_benchmark_sha256": "s" * 64,
        "handoff_sha256": "h" * 64,
    }
    return summary_path, expected


def test_human_finetune_confirmation_summary_valid_reuse(tmp_path: Path) -> None:
    summary_path, expected = _valid_confirmation_fixture(tmp_path / "valid")
    result = validate_confirmation_summary(summary_path, **expected)
    assert result["state"] == "passed"
    assert result["confirmation_seed"] == 43
    assert result["heldout_test_evaluated"] is False


def test_human_finetune_confirmation_summary_tampering_fails_closed(
    tmp_path: Path,
) -> None:
    # candidate checkpoint content tampered -> real hash mismatch
    summary_path, expected = _valid_confirmation_fixture(tmp_path / "s1")
    ckpt = Path(json.loads(summary_path.read_text())["candidate_checkpoint"])
    ckpt.write_bytes(b"tampered_candidate")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_confirmation_summary(summary_path, **expected)

    # recorded candidate hash tampered
    summary_path, expected = _valid_confirmation_fixture(tmp_path / "s2")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["candidate_checkpoint_sha256"] = "f" * 64
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_confirmation_summary(summary_path, **expected)

    # seed binding mismatch
    summary_path, expected = _valid_confirmation_fixture(tmp_path / "s3")
    expected["expected_seed"] = 44
    with pytest.raises(ValueError, match="confirmation_seed mismatch"):
        validate_confirmation_summary(summary_path, **expected)

    # state flipped passed -> failed while improvement is positive
    summary_path, expected = _valid_confirmation_fixture(tmp_path / "s4")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["state"] = "failed"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(
        ValueError, match="state=failed but mse_improvement is positive"
    ):
        validate_confirmation_summary(summary_path, **expected)

    # non-finite validation metrics
    summary_path, expected = _valid_confirmation_fixture(tmp_path / "s5")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["validation_metrics"]["mse"] = float("nan")
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="not finite"):
        validate_confirmation_summary(summary_path, **expected)

    # validation decision artifact tampered (candidate hash)
    summary_path, expected = _valid_confirmation_fixture(tmp_path / "s6")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    val_path = Path(summary["validation_decision_path"])
    val_data = json.loads(val_path.read_text(encoding="utf-8"))
    val_data["candidate"]["sha256"] = "e" * 64
    val_path.write_text(json.dumps(val_data), encoding="utf-8")
    with pytest.raises(
        ValueError, match="validation decision candidate hash does not match"
    ):
        validate_confirmation_summary(summary_path, **expected)

    # candidate checkpoint deleted
    summary_path, expected = _valid_confirmation_fixture(tmp_path / "s7")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    Path(summary["candidate_checkpoint"]).unlink()
    with pytest.raises(ValueError, match="candidate checkpoint missing"):
        validate_confirmation_summary(summary_path, **expected)

    # resumed improvement claim inflated beyond the validation artifact
    summary_path, expected = _valid_confirmation_fixture(tmp_path / "s8")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["mse_improvement"] = 0.9
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="mse_improvement does not match"):
        validate_confirmation_summary(summary_path, **expected)

    # artifact improvement not derived from its own baseline/candidate MSE
    summary_path, expected = _valid_confirmation_fixture(tmp_path / "s9")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    val_path = Path(summary["validation_decision_path"])
    val_data = json.loads(val_path.read_text(encoding="utf-8"))
    val_data["baseline_metrics"]["mse"] = 1.2
    val_path.write_text(json.dumps(val_data), encoding="utf-8")
    with pytest.raises(ValueError, match="mse_improvement does not match"):
        validate_confirmation_summary(summary_path, **expected)


def test_human_finetune_confirmation_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)
    train_calls: list[str] = []
    val_calls: list[str] = []
    mse_by_exp = {
        "exp_01_human_only_mse_lr1e5": 0.08,
        "exp_02_human_only_mse_lr5e5": 0.05,
        "exp_03_human_only_mse_lr1e4": 0.02,
        "exp_04_human_only_huber_lr5e5": 0.03,
        "exp_05_confirmation_seed43": 0.015,
    }
    improvement_by_exp = {
        "exp_01_human_only_mse_lr1e5": 0.01,
        "exp_02_human_only_mse_lr5e5": 0.01,
        "exp_03_human_only_mse_lr1e4": 0.01,
        "exp_04_human_only_huber_lr5e5": 0.01,
        "exp_05_confirmation_seed43": 0.02,
    }
    env = _install_human_mocks(
        monkeypatch,
        tmp_path,
        train_calls=train_calls,
        val_calls=val_calls,
        mse_by_exp=mse_by_exp,
        improvement_by_exp=improvement_by_exp,
    )
    run_name = "confirmation_generation"
    monkeypatch.setattr(sys, "argv", _human_run_args(env, run_name))
    mod.main()

    # Fresh canonical run: 4 ladder candidates + 1 confirmation, each validated.
    assert len(train_calls) == 5
    assert len(val_calls) == 5
    assert "exp_05_confirmation_seed43" in train_calls
    assert "exp_05_confirmation_seed43" in val_calls

    run_dir = tmp_path / "data" / "processed" / "modeling_autoresearch" / run_name
    conf_summary = json.loads(
        (run_dir / "confirmation_summary.json").read_text(encoding="utf-8")
    )
    assert conf_summary["state"] == "passed"
    assert conf_summary["confirmation_seed"] == 43
    assert conf_summary["source_exp_id"] == "exp_03_human_only_mse_lr1e4"
    assert conf_summary["source_config"]["seed"] == 42
    assert conf_summary["heldout_test_evaluated"] is False
    assert conf_summary["mse_improvement"] == pytest.approx(0.02)
    assert conf_summary["baseline_checkpoint_sha256"] == compute_sha256(
        env["baseline_ckpt"]
    )
    assert conf_summary["expanded_benchmark_sha256"] == compute_sha256(
        env["expanded_benchmark"]
    )
    assert (
        conf_summary["supplemental_benchmark_sha256"]
        == env["supplemental_benchmark_sha256"]
    )
    assert Path(conf_summary["candidate_checkpoint"]).is_file()
    assert Path(conf_summary["validation_decision_path"]).is_file()

    summary = json.loads((run_dir / "final_summary.json").read_text(encoding="utf-8"))
    assert summary["confirmation_seed"] == 43
    assert summary["confirmation_passed"] is True
    assert summary["confirmation_seed_failed"] is False
    assert summary["selected_finalist"]["exp_id"] == "exp_03_human_only_mse_lr1e4"
    assert summary["rejection_reason"] == "fresh_heldout_test_required"
    assert summary["pending_final_evaluation"] is True

    decision = json.loads(
        (run_dir / "promotion_decision.json").read_text(encoding="utf-8")
    )
    assert decision["confirmation_seed"] == 43
    assert decision["confirmation_passed"] is True
    assert decision["confirmation_seed_failed"] is False
    assert decision["selected_finalist_exp_id"] == "exp_03_human_only_mse_lr1e4"


def test_human_finetune_confirmation_validation_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)
    train_calls: list[str] = []
    val_calls: list[str] = []
    mse_by_exp = {
        "exp_01_human_only_mse_lr1e5": 0.08,
        "exp_02_human_only_mse_lr5e5": 0.05,
        "exp_03_human_only_mse_lr1e4": 0.02,
        "exp_04_human_only_huber_lr5e5": 0.03,
        "exp_05_confirmation_seed43": 2.9,
    }
    improvement_by_exp = {
        "exp_01_human_only_mse_lr1e5": 0.01,
        "exp_02_human_only_mse_lr5e5": 0.01,
        "exp_03_human_only_mse_lr1e4": 0.01,
        "exp_04_human_only_huber_lr5e5": 0.01,
        "exp_05_confirmation_seed43": -0.45,
    }
    env = _install_human_mocks(
        monkeypatch,
        tmp_path,
        train_calls=train_calls,
        val_calls=val_calls,
        mse_by_exp=mse_by_exp,
        improvement_by_exp=improvement_by_exp,
    )
    run_name = "confirmation_validation_failure"
    monkeypatch.setattr(sys, "argv", _human_run_args(env, run_name))
    mod.main()

    # Confirmation was attempted but its validation showed no improvement:
    # no finalist, and the failure is recorded as confirmation_seed_failed.
    assert len(train_calls) == 5
    assert len(val_calls) == 5

    run_dir = tmp_path / "data" / "processed" / "modeling_autoresearch" / run_name
    conf_summary = json.loads(
        (run_dir / "confirmation_summary.json").read_text(encoding="utf-8")
    )
    assert conf_summary["state"] == "failed"
    assert conf_summary["confirmation_seed"] == 43
    assert conf_summary["mse_improvement"] == pytest.approx(-0.45)
    assert conf_summary["heldout_test_evaluated"] is False

    summary = json.loads((run_dir / "final_summary.json").read_text(encoding="utf-8"))
    assert summary["confirmation_seed"] == 43
    assert summary["confirmation_passed"] is False
    assert summary["confirmation_seed_failed"] is True
    assert summary["selected_finalist"] is None
    assert summary["rejection_reason"] == "confirmation_seed_failed"
    assert summary["pending_final_evaluation"] is False
    assert summary["requested_annotation_batch"] is None

    decision = json.loads(
        (run_dir / "promotion_decision.json").read_text(encoding="utf-8")
    )
    assert decision["confirmation_passed"] is False
    assert decision["confirmation_seed_failed"] is True
    assert decision["selected_finalist_exp_id"] is None
    assert decision["rejection_reason"] == "confirmation_seed_failed"


def test_human_finetune_resume_zero_call_preserves_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)
    train_calls: list[str] = []
    val_calls: list[str] = []
    mse_by_exp = {
        "exp_01_human_only_mse_lr1e5": 0.08,
        "exp_02_human_only_mse_lr5e5": 0.05,
        "exp_03_human_only_mse_lr1e4": 0.02,
        "exp_04_human_only_huber_lr5e5": 0.03,
        "exp_05_confirmation_seed43": 0.015,
    }
    improvement_by_exp = {
        "exp_01_human_only_mse_lr1e5": 0.01,
        "exp_02_human_only_mse_lr5e5": 0.01,
        "exp_03_human_only_mse_lr1e4": 0.01,
        "exp_04_human_only_huber_lr5e5": 0.01,
        "exp_05_confirmation_seed43": 0.02,
    }
    env = _install_human_mocks(
        monkeypatch,
        tmp_path,
        train_calls=train_calls,
        val_calls=val_calls,
        mse_by_exp=mse_by_exp,
        improvement_by_exp=improvement_by_exp,
    )
    run_name = "zero_call_resume"
    monkeypatch.setattr(sys, "argv", _human_run_args(env, run_name))
    mod.main()
    assert len(train_calls) == 5
    assert len(val_calls) == 5

    run_dir = tmp_path / "data" / "processed" / "modeling_autoresearch" / run_name
    conf_path = run_dir / "confirmation_summary.json"
    conf_before = conf_path.read_text(encoding="utf-8")
    final_before = json.loads(
        (run_dir / "final_summary.json").read_text(encoding="utf-8")
    )

    # Unchanged resume: zero training/validation calls and identical evidence.
    monkeypatch.setattr(sys, "argv", _human_run_args(env, run_name) + ["--resume"])
    mod.main()

    assert len(train_calls) == 5
    assert len(val_calls) == 5
    assert conf_path.read_text(encoding="utf-8") == conf_before

    final_after = json.loads(
        (run_dir / "final_summary.json").read_text(encoding="utf-8")
    )
    for key in ("confirmation_seed", "confirmation_passed", "confirmation_seed_failed"):
        assert final_after[key] == final_before[key]
    assert final_after["confirmation_passed"] is True
    assert final_after["rejection_reason"] == "fresh_heldout_test_required"


def test_human_finetune_resume_rejects_tampered_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)
    train_calls: list[str] = []
    val_calls: list[str] = []
    mse_by_exp = {
        "exp_01_human_only_mse_lr1e5": 0.08,
        "exp_02_human_only_mse_lr5e5": 0.05,
        "exp_03_human_only_mse_lr1e4": 0.02,
        "exp_04_human_only_huber_lr5e5": 0.03,
        "exp_05_confirmation_seed43": 0.015,
    }
    improvement_by_exp = {k: 0.01 for k in mse_by_exp}
    improvement_by_exp["exp_05_confirmation_seed43"] = 0.02
    env = _install_human_mocks(
        monkeypatch,
        tmp_path,
        train_calls=train_calls,
        val_calls=val_calls,
        mse_by_exp=mse_by_exp,
        improvement_by_exp=improvement_by_exp,
    )
    run_name = "tampered_confirmation_resume"
    monkeypatch.setattr(sys, "argv", _human_run_args(env, run_name))
    mod.main()
    assert len(train_calls) == 5
    assert len(val_calls) == 5

    run_dir = tmp_path / "data" / "processed" / "modeling_autoresearch" / run_name
    conf_path = run_dir / "confirmation_summary.json"
    conf = json.loads(conf_path.read_text(encoding="utf-8"))
    conf["confirmation_seed"] = 99
    conf_path.write_text(json.dumps(conf), encoding="utf-8")

    monkeypatch.setattr(sys, "argv", _human_run_args(env, run_name) + ["--resume"])
    with pytest.raises(ValueError, match="Confirmation summary validation failed"):
        mod.main()
    # Fail closed: no training or evaluation ran despite the tampered evidence.
    assert len(train_calls) == 5
    assert len(val_calls) == 5


def test_human_finetune_resume_requires_prepared_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)
    train_calls: list[str] = []
    val_calls: list[str] = []
    mse_by_exp = {
        "exp_01_human_only_mse_lr1e5": 0.08,
        "exp_02_human_only_mse_lr5e5": 0.05,
        "exp_03_human_only_mse_lr1e4": 0.02,
        "exp_04_human_only_huber_lr5e5": 0.03,
        "exp_05_confirmation_seed43": 0.015,
    }
    improvement_by_exp = {k: 0.01 for k in mse_by_exp}
    improvement_by_exp["exp_05_confirmation_seed43"] = 0.02
    env = _install_human_mocks(
        monkeypatch,
        tmp_path,
        train_calls=train_calls,
        val_calls=val_calls,
        mse_by_exp=mse_by_exp,
        improvement_by_exp=improvement_by_exp,
    )
    run_name = "missing_prepared_manifest_resume"
    monkeypatch.setattr(sys, "argv", _human_run_args(env, run_name))
    mod.main()
    assert len(train_calls) == 5

    run_dir = tmp_path / "data" / "processed" / "modeling_autoresearch" / run_name
    (run_dir / "prepared_dataset_manifest.json").unlink()

    monkeypatch.setattr(sys, "argv", _human_run_args(env, run_name) + ["--resume"])
    with pytest.raises(FileNotFoundError, match="prepared dataset manifest missing"):
        mod.main()
    assert len(train_calls) == 5
    assert len(val_calls) == 5


def test_human_finetune_resume_rejects_tampered_prepared_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.modeling import run_active_scenic_autoresearch as mod

    monkeypatch.chdir(tmp_path)
    train_calls: list[str] = []
    val_calls: list[str] = []
    mse_by_exp = {
        "exp_01_human_only_mse_lr1e5": 0.08,
        "exp_02_human_only_mse_lr5e5": 0.05,
        "exp_03_human_only_mse_lr1e4": 0.02,
        "exp_04_human_only_huber_lr5e5": 0.03,
        "exp_05_confirmation_seed43": 0.015,
    }
    improvement_by_exp = {k: 0.01 for k in mse_by_exp}
    improvement_by_exp["exp_05_confirmation_seed43"] = 0.02
    env = _install_human_mocks(
        monkeypatch,
        tmp_path,
        train_calls=train_calls,
        val_calls=val_calls,
        mse_by_exp=mse_by_exp,
        improvement_by_exp=improvement_by_exp,
    )
    run_name = "tampered_prepared_resume"
    monkeypatch.setattr(sys, "argv", _human_run_args(env, run_name))
    mod.main()
    assert len(train_calls) == 5
    assert len(val_calls) == 5

    run_dir = tmp_path / "data" / "processed" / "modeling_autoresearch" / run_name
    (run_dir / "prepared_dataset.npz").write_bytes(b"tampered_prepared_dataset")

    monkeypatch.setattr(sys, "argv", _human_run_args(env, run_name) + ["--resume"])
    with pytest.raises(ValueError, match="Prepared dataset SHA-256 mismatch"):
        mod.main()
    # Fail closed before any training/validation could trust the tampered data.
    assert len(train_calls) == 5
    assert len(val_calls) == 5


def _regression_export(
    tmp_path: Path, *, paths: list[str], splits: list[str] | None = None
) -> Path:
    import numpy as np

    rows = len(paths)
    arrays = {
        "image_paths": np.array(paths),
        "vit_embeddings": np.arange(rows, dtype=np.float32).reshape(-1, 1),
        "terrain_features": np.ones((rows, 1), dtype=np.float32),
        "class_logits": np.ones((rows, 1), dtype=np.float32),
        "scenic_scores": np.full(rows, 9.0, dtype=np.float32),
        "sample_weights": np.arange(1, rows + 1, dtype=np.float32),
    }
    if splits is not None:
        arrays["splits"] = np.array(splits)
    path = tmp_path / "features.npz"
    np.savez(path, **arrays)
    return path


@pytest.mark.parametrize("embedded_splits", [False, True])
def test_baseline_excludes_benchmark_and_geographic_heldout_rows(
    tmp_path: Path, embedded_splits: bool
) -> None:
    from scripts.modeling.regression_split import holdout_population_mask

    names = ["test", "train2", "val", "train1", "geo_val", "extra"]
    paths = [
        f"images/satellite/z14/region/{10 * (i + 1)}_{10 * (i + 1)}.png"
        for i in range(len(names))
    ]
    tile = dict(zip(names, paths, strict=True))
    dataset = _regression_export(
        tmp_path,
        paths=paths,
        splits=["test", "train", "val", "train", "val", "train"]
        if embedded_splits
        else None,
    )
    labels = tmp_path / "labels.csv"
    labels.write_text(
        "image_path,scenic_score\n" + "".join(f"{path},9\n" for path in paths),
        encoding="utf-8",
    )
    benchmark = tmp_path / "benchmark.csv"
    benchmark.write_text(
        f"image_path,split\n{tile['test']},test\n{tile['val']},val\n{tile['train1']},train\n",
        encoding="utf-8",
    )
    mask = holdout_population_mask(dataset, labels, benchmark, holdout_buffer_tiles=1)
    positions = [1, 3, 5] if embedded_splits else [1, 3, 4, 5]
    assert mask.nonzero()[0].tolist() == positions

    # An explicit conflicting assignment cannot quietly turn a heldout row
    # into a training row when the export and benchmark disagree.
    if embedded_splits:
        benchmark.write_text(
            f"image_path,split\n{tile['train1']},test\n", encoding="utf-8"
        )
        with pytest.raises(ValueError, match="conflicts"):
            holdout_population_mask(dataset, labels, benchmark, holdout_buffer_tiles=1)


def test_regression_benchmark_joins_features_by_identity_and_human_targets(
    tmp_path: Path,
) -> None:
    import torch

    from scenicdriver.scenic_scorer.regression import ScenicRegressionModel
    from scripts.modeling.compare_regression_on_benchmark import (
        _evaluate,
        benchmark_dataset,
    )

    dataset = _regression_export(tmp_path, paths=["second", "training", "first"])
    labels = tmp_path / "labels.csv"
    labels.write_text(
        "image_path,scenic_score,scenic_human\ntraining,9,\nfirst,9,2\nsecond,9,8\n",
        encoding="utf-8",
    )
    benchmark = tmp_path / "benchmark.csv"
    benchmark.write_text(
        "image_path,split\nfirst,test\nsecond,test\ntraining,train\n", encoding="utf-8"
    )
    population = benchmark_dataset(dataset, labels, benchmark)
    assert [population[i][0].item() for i in range(2)] == [2, 0]
    assert [population[i][3].item() for i in range(2)] == [2, 8]
    model = ScenicRegressionModel(vit_dim=1, terrain_dim=1, num_classes=1)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    model.eval()
    metrics = _evaluate(
        model, torch.utils.data.DataLoader(population, batch_size=1), "cpu"
    )
    assert metrics == {"samples": 2, "mae": 3.0, "rmse": 3.0, "corr": 0.0}


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("missing_identity", "exported image_paths"),
        ("duplicate_identity", "duplicate image_paths"),
        ("missing_test", "test paths absent"),
        ("weak_target", "finite human score"),
    ],
)
def test_regression_benchmark_rejects_untrustworthy_population(
    tmp_path: Path, defect: str, message: str
) -> None:
    import numpy as np

    from scripts.modeling.compare_regression_on_benchmark import benchmark_dataset

    paths = (
        ["first", "first"] if defect == "duplicate_identity" else ["first", "second"]
    )
    dataset = _regression_export(tmp_path, paths=paths)
    if defect == "missing_identity":
        with np.load(dataset, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files if key != "image_paths"}
        np.savez(dataset, **arrays)
    labels = tmp_path / "labels.csv"
    labels.write_text("image_path,scenic_score\nfirst,3\nsecond,8\n", encoding="utf-8")
    benchmark = tmp_path / "benchmark.csv"
    identity = "absent" if defect == "missing_test" else "first"
    benchmark.write_text(
        f"image_path,split,scenic_human_mean\n{identity},test,"
        + ("" if defect == "weak_target" else "3")
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=message):
        benchmark_dataset(dataset, labels, benchmark)
