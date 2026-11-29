from __future__ import annotations

import csv
import json
import typing
from pathlib import Path

import numpy as np
import pytest
import torch

from scenicdriver.scenic_scorer.active_evaluation import (
    evaluate_active_baseline,
    evaluate_candidate_validation,
    evaluate_stage_two,
    file_sha256,
    promote_from_decision,
    promote_with_user_override,
    rollback_registry,
)
from scenicdriver.scenic_scorer.regression import ScenicRegressionModel


def _sha(path: Path) -> str:
    return file_sha256(path)


def create_real_checkpoint(
    path: Path,
    vit_dim: int = 8,
    terrain_dim: int = 2,
    num_classes: int = 3,
    bias_shift: float = 0.0,
    training_dataset: Path | None = None,
) -> Path:
    model = ScenicRegressionModel(
        vit_dim=vit_dim, terrain_dim=terrain_dim, num_classes=num_classes
    )
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        # Route one deterministic feature through the three linear layers.
        model.network[0].weight[0, 0] = 1.0
        model.network[3].weight[0, 0] = 1.0
        model.network[6].weight[0, 0] = 0.1
        model.network[6].bias.fill_(bias_shift)
    payload = {
        "checkpoint_schema_version": 1,
        "checkpoint_state": "completed",
        "model_state_dict": model.state_dict(),
        "vit_dim": vit_dim,
        "terrain_dim": terrain_dim,
        "num_classes": num_classes,
    }
    if training_dataset is not None:
        payload["dataset_sha256"] = _sha(training_dataset)
        with np.load(training_dataset, allow_pickle=False) as dataset:
            rows = [
                {"image_path": str(image), "split": str(split)}
                for image, split in zip(dataset["image_paths"], dataset["splits"])
            ]
        split_path = create_benchmark_csv(path.parent / "geographic_splits.csv", rows)
        payload["split_sha256"] = _sha(split_path)
        payload["split_artifact_sha256"] = _sha(split_path)
    torch.save(payload, path)
    if training_dataset is not None:
        (path.parent / "training_summary.json").write_text(
            json.dumps(
                {
                    "state": "completed",
                    "candidate_checkpoint_sha256": _sha(path),
                    "dataset_sha256": payload["dataset_sha256"],
                    "split_sha256": payload["split_sha256"],
                    "split_path": str(split_path),
                }
            )
        )
    return path


def create_legacy_checkpoint(
    path: Path,
    vit_dim: int = 8,
    terrain_dim: int = 2,
    num_classes: int = 3,
    bias_shift: float = 0.0,
) -> Path:
    model = ScenicRegressionModel(
        vit_dim=vit_dim, terrain_dim=terrain_dim, num_classes=num_classes
    )
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.network[0].weight[0, 0] = 1.0
        model.network[3].weight[0, 0] = 1.0
        model.network[6].weight[0, 0] = 0.1
        model.network[6].bias.fill_(bias_shift)
    payload = {
        "model_state_dict": model.state_dict(),
        "vit_dim": vit_dim,
        "terrain_dim": terrain_dim,
        "num_classes": num_classes,
    }
    torch.save(payload, path)
    return path


def create_npz_dataset(
    path: Path,
    image_paths: list[str],
    vit_dim: int = 8,
    terrain_dim: int = 2,
    num_classes: int = 3,
    splits: list[str] | None = None,
) -> Path:
    n = len(image_paths)
    vit = np.linspace(-1.0, 1.0, n * vit_dim, dtype=np.float32).reshape(n, vit_dim)
    terr = np.linspace(0.1, 0.9, n * terrain_dim, dtype=np.float32).reshape(
        n, terrain_dim
    )
    cls_logits = np.linspace(-0.5, 0.5, n * num_classes, dtype=np.float32).reshape(
        n, num_classes
    )
    scenic_scores = np.linspace(2.0, 8.0, n, dtype=np.float32)
    sample_weights = np.ones(n, dtype=np.float32)
    label_sources = np.array(["human"] * n)
    if splits is None:
        splits = ["test"] * n
    np.savez_compressed(
        path,
        vit_embeddings=vit,
        terrain_features=terr,
        class_logits=cls_logits,
        scenic_scores=scenic_scores,
        sample_weights=sample_weights,
        image_paths=np.array(image_paths),
        label_sources=label_sources,
        splits=np.array(splits),
    )
    return path


def create_benchmark_csv(
    path: Path,
    rows: list[dict[str, typing.Any]],
) -> Path:
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def create_override_file(
    path: Path,
    candidate_ckpt: Path,
    decision_file: Path,
    evaluation_file: Path,
    *,
    schema_version: int = 1,
    action: str = "activate_rejected_candidate",
    activation_approved: bool = True,
    candidate: dict[str, typing.Any] | None = None,
    evidence: dict[str, typing.Any] | None = None,
    acknowledged_failed_gates: list[str] | None = None,
    acknowledged_risks: list[str] | None = None,
) -> Path:
    """Write a schema_version 1 user-override JSON with real file hashes."""
    if candidate is None:
        candidate = {
            "checkpoint": str(candidate_ckpt),
            "sha256": _sha(candidate_ckpt),
        }
    if evidence is None:
        evidence = {
            "final_decision": {
                "path": str(decision_file),
                "sha256": _sha(decision_file),
            },
            "evaluation": {
                "path": str(evaluation_file),
                "sha256": _sha(evaluation_file),
            },
        }
    payload = {
        "schema_version": schema_version,
        "action": action,
        "activation_approved": activation_approved,
        "candidate": candidate,
        "evidence": evidence,
        "acknowledged_failed_gates": (
            acknowledged_failed_gates
            if acknowledged_failed_gates is not None
            else ["expanded_benchmark_improvement_pass"]
        ),
        "acknowledged_risks": (
            acknowledged_risks
            if acknowledged_risks is not None
            else ["candidate fails the expanded benchmark improvement gate"]
        ),
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


CANONICAL_GATE_NAMES = (
    "integrity_pass",
    "expanded_benchmark_corr_pass",
    "expanded_benchmark_mse_pass",
    "expanded_benchmark_improvement_pass",
    "control_benchmark_non_regression_pass",
    "control_benchmark_corr_pass",
    "worst_slice_mse_pass",
    "calibration_pass",
    "distribution_pass",
    "route_evidence_pass",
)


def _passing_gates() -> dict[str, bool]:
    return {name: True for name in CANONICAL_GATE_NAMES}


def _write_rejected_decision(path: Path, cand_ckpt: Path, base_ckpt: Path) -> Path:
    """Write a canonical evaluate_stage_two decision that failed one gate."""
    gates = _passing_gates()
    gates["expanded_benchmark_improvement_pass"] = False
    path.write_text(
        json.dumps(
            {
                "all_gates_pass": False,
                "candidate": {
                    "checkpoint": str(cand_ckpt),
                    "sha256": _sha(cand_ckpt),
                },
                "baseline": {
                    "checkpoint": str(base_ckpt),
                    "sha256": _sha(base_ckpt),
                },
                "expanded_human_benchmark": {
                    "candidate_metrics": {
                        "samples": 20,
                        "mse": 1.2,
                        "mae": 0.8,
                        "rmse": 1.0954451150103321,
                        "pearson_corr": 0.4,
                    }
                },
                "gates": gates,
            }
        ),
        encoding="utf-8",
    )
    return path


def _write_evaluation_evidence(path: Path, cand_ckpt: Path, base_ckpt: Path) -> Path:
    """Write candidate-validation evidence bound to a candidate/baseline pair."""
    path.write_text(
        json.dumps(
            {
                "candidate": {
                    "checkpoint": str(cand_ckpt),
                    "sha256": _sha(cand_ckpt),
                },
                "baseline": {
                    "checkpoint": str(base_ckpt),
                    "sha256": _sha(base_ckpt),
                },
                "candidate_metrics": {"mse": 1.2},
            }
        ),
        encoding="utf-8",
    )
    return path


def create_route_qa_json(
    path: Path,
    all_invariants_pass: bool = True,
    stability_confirmed: bool = True,
    complexity_accepted: bool = True,
    candidate_checkpoint: Path | str | None = None,
    baseline_checkpoint: Path | str | None = None,
    candidate_sha256: str | None = None,
    baseline_sha256: str | None = None,
    routes: list[dict[str, typing.Any]] | None = None,
) -> Path:
    if candidate_sha256 is None:
        if candidate_checkpoint and Path(candidate_checkpoint).exists():
            candidate_sha256 = file_sha256(candidate_checkpoint)
        elif (path.parent / "cand.pt").exists():
            candidate_sha256 = file_sha256(path.parent / "cand.pt")
        else:
            cand_dummy = path.parent / "_default_cand.pt"
            if not cand_dummy.exists():
                create_real_checkpoint(cand_dummy)
            candidate_sha256 = file_sha256(cand_dummy)

    if baseline_sha256 is None:
        if baseline_checkpoint and Path(baseline_checkpoint).exists():
            baseline_sha256 = file_sha256(baseline_checkpoint)
        elif (path.parent / "base.pt").exists():
            baseline_sha256 = file_sha256(path.parent / "base.pt")
        else:
            base_dummy = path.parent / "_default_base.pt"
            if not base_dummy.exists():
                create_real_checkpoint(base_dummy)
            baseline_sha256 = file_sha256(base_dummy)

    if routes is None:
        cand_rep = path.parent / f"{path.stem}_cand_report.json"
        cand_rep.write_text(
            json.dumps({"role": "candidate", "status": "ok"}), encoding="utf-8"
        )
        cand_rep_sha = file_sha256(cand_rep)

        base_rep = path.parent / f"{path.stem}_base_report.json"
        base_rep.write_text(
            json.dumps({"role": "baseline", "status": "ok"}), encoding="utf-8"
        )
        base_rep_sha = file_sha256(base_rep)

        routes = [
            {
                "route_id": "r1",
                "role": "candidate",
                "checkpoint_sha256": candidate_sha256,
                "report_path": str(cand_rep),
                "report_sha256": cand_rep_sha,
                "invariants_pass": True,
            },
            {
                "route_id": "r2",
                "role": "baseline",
                "checkpoint_sha256": baseline_sha256,
                "report_path": str(base_rep),
                "report_sha256": base_rep_sha,
                "invariants_pass": True,
            },
        ]

    data = {
        "candidate_checkpoint_sha256": candidate_sha256,
        "baseline_checkpoint_sha256": baseline_sha256,
        "routes": routes,
        "all_invariants_pass": all_invariants_pass,
        "stability_confirmed": stability_confirmed,
        "complexity_accepted": complexity_accepted,
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def get_default_thresholds() -> dict[str, typing.Any]:
    return {
        "min_expanded_corr": 0.0,
        "max_expanded_mse": 100.0,
        "min_expanded_mse_improvement": 0.0,
        "max_control_mse_regression": 100.0,
        "min_control_corr": 0.0,
        "max_worst_slice_mse": 100.0,
        "max_calibration_error": 100.0,
        "min_supported_slice_samples": 2,
        "min_spread_ratio": 0.0,
        "max_mean_drift": 100.0,
        "max_saturation_ratio": 1.0,
        "min_unique_ratio": 0.0,
    }


def test_evaluate_stage_two_filters_only_split_test_rows(tmp_path: Path) -> None:
    dataset_path = create_npz_dataset(
        tmp_path / "dataset.npz",
        ["img1.jpg", "img2.jpg", "img3.jpg", "img4.jpg"],
        splits=["test", "test", "train", "val"],
    )
    control_dataset_path = create_npz_dataset(
        tmp_path / "control_dataset.npz", ["img5.jpg", "img6.jpg"]
    )
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt", bias_shift=0.1)
    base_ckpt = create_real_checkpoint(tmp_path / "base.pt", bias_shift=0.0)

    exp_csv = create_benchmark_csv(
        tmp_path / "exp.csv",
        [
            {
                "image_path": "img1.jpg",
                "split": "test",
                "scenic_human_mean": "4.0",
                "region": "r1",
                "slice": "s1",
            },
            {
                "image_path": "img2.jpg",
                "split": "test",
                "scenic_human_mean": "6.0",
                "region": "r1",
                "slice": "s1",
            },
            {
                "image_path": "img3.jpg",
                "split": "train",
                "scenic_human_mean": "1.0",
                "region": "r1",
                "slice": "s1",
            },
            {
                "image_path": "img4.jpg",
                "split": "val",
                "scenic_human_mean": "9.0",
                "region": "r1",
                "slice": "s1",
            },
        ],
    )
    ctrl_csv = create_benchmark_csv(
        tmp_path / "ctrl.csv",
        [
            {
                "image_path": "img5.jpg",
                "split": "test",
                "scenic_human": "4.0",
                "region": "r1",
                "slice": "s1",
            },
            {
                "image_path": "img6.jpg",
                "split": "test",
                "scenic_human": "6.0",
                "region": "r1",
                "slice": "s1",
            },
        ],
    )
    route_qa = create_route_qa_json(tmp_path / "route_qa.json")
    out_json = tmp_path / "decision.json"

    decision = evaluate_stage_two(
        dataset_path=dataset_path,
        control_dataset_path=control_dataset_path,
        candidate_checkpoint=cand_ckpt,
        baseline_checkpoint=base_ckpt,
        expanded_benchmark_csv=exp_csv,
        control_benchmark_csv=ctrl_csv,
        route_qa_json=route_qa,
        thresholds=get_default_thresholds(),
        output_path=out_json,
    )

    assert decision["expanded_human_benchmark"]["candidate_metrics"]["samples"] == 2
    assert decision["control_benchmark"]["candidate_metrics"]["samples"] == 2


def test_evaluate_stage_two_rejects_missing_split_or_no_test_rows(
    tmp_path: Path,
) -> None:
    images = ["img1.jpg", "img2.jpg"]
    dataset_path = create_npz_dataset(tmp_path / "dataset.npz", images)
    control_dataset_path = create_npz_dataset(
        tmp_path / "control_dataset.npz", ["img3.jpg"]
    )
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt")
    base_ckpt = create_real_checkpoint(tmp_path / "base.pt")
    route_qa = create_route_qa_json(tmp_path / "route_qa.json")
    out_json = tmp_path / "decision.json"

    # Missing split column
    exp_no_split = create_benchmark_csv(
        tmp_path / "no_split.csv",
        [
            {
                "image_path": "img1.jpg",
                "scenic_human_mean": "4.0",
                "region": "r1",
                "slice": "s1",
            },
        ],
    )
    ctrl_csv = create_benchmark_csv(
        tmp_path / "ctrl.csv",
        [
            {
                "image_path": "img3.jpg",
                "split": "test",
                "scenic_human_mean": "4.0",
                "region": "r1",
                "slice": "s1",
            },
        ],
    )
    with pytest.raises(ValueError, match="requires an explicit split column"):
        evaluate_stage_two(
            dataset_path=dataset_path,
            control_dataset_path=control_dataset_path,
            candidate_checkpoint=cand_ckpt,
            baseline_checkpoint=base_ckpt,
            expanded_benchmark_csv=exp_no_split,
            control_benchmark_csv=ctrl_csv,
            route_qa_json=route_qa,
            thresholds=get_default_thresholds(),
            output_path=out_json,
        )

    # No test rows (only train)
    exp_train_only = create_benchmark_csv(
        tmp_path / "train_only.csv",
        [
            {
                "image_path": "img1.jpg",
                "split": "train",
                "scenic_human_mean": "4.0",
                "region": "r1",
                "slice": "s1",
            },
        ],
    )
    with pytest.raises(ValueError, match="contains no split=test rows"):
        evaluate_stage_two(
            dataset_path=dataset_path,
            control_dataset_path=control_dataset_path,
            candidate_checkpoint=cand_ckpt,
            baseline_checkpoint=base_ckpt,
            expanded_benchmark_csv=exp_train_only,
            control_benchmark_csv=ctrl_csv,
            route_qa_json=route_qa,
            thresholds=get_default_thresholds(),
            output_path=out_json,
        )
    split_bound_dataset = create_npz_dataset(
        tmp_path / "split_bound.npz", images, splits=["train", "test"]
    )
    exp_relabels_train = create_benchmark_csv(
        tmp_path / "relabels_train.csv",
        [
            {
                "image_path": "img1.jpg",
                "split": "test",
                "scenic_human_mean": "4.0",
                "region": "r1",
                "slice": "s1",
            }
        ],
    )
    with pytest.raises(ValueError, match="relabels non-test prepared identity"):
        evaluate_stage_two(
            dataset_path=split_bound_dataset,
            control_dataset_path=control_dataset_path,
            candidate_checkpoint=cand_ckpt,
            baseline_checkpoint=base_ckpt,
            expanded_benchmark_csv=exp_relabels_train,
            control_benchmark_csv=ctrl_csv,
            route_qa_json=route_qa,
            thresholds=get_default_thresholds(),
            output_path=out_json,
        )


def test_evaluate_stage_two_rejects_weak_only_targets(tmp_path: Path) -> None:
    images = ["img1.jpg"]
    dataset_path = create_npz_dataset(tmp_path / "dataset.npz", images)
    control_dataset_path = create_npz_dataset(
        tmp_path / "control_dataset.npz", ["img2.jpg"]
    )
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt")
    base_ckpt = create_real_checkpoint(tmp_path / "base.pt")
    route_qa = create_route_qa_json(tmp_path / "route_qa.json")
    out_json = tmp_path / "decision.json"

    exp_weak_only = create_benchmark_csv(
        tmp_path / "weak_only.csv",
        [
            {
                "image_path": "img1.jpg",
                "split": "test",
                "scenic_score": "4.0",
                "region": "r1",
                "slice": "s1",
            },
        ],
    )
    ctrl_csv = create_benchmark_csv(
        tmp_path / "ctrl.csv",
        [
            {
                "image_path": "img2.jpg",
                "split": "test",
                "scenic_human_mean": "4.0",
                "region": "r1",
                "slice": "s1",
            },
        ],
    )
    with pytest.raises(
        ValueError,
        match="must be scenic_human_mean or scenic_human, never weak/mixed scenic_score",
    ):
        evaluate_stage_two(
            dataset_path=dataset_path,
            control_dataset_path=control_dataset_path,
            candidate_checkpoint=cand_ckpt,
            baseline_checkpoint=base_ckpt,
            expanded_benchmark_csv=exp_weak_only,
            control_benchmark_csv=ctrl_csv,
            route_qa_json=route_qa,
            thresholds=get_default_thresholds(),
            output_path=out_json,
        )
    out_of_range = create_benchmark_csv(
        tmp_path / "out_of_range.csv",
        [
            {
                "image_path": "img1.jpg",
                "split": "test",
                "scenic_human_mean": "11",
                "region": "r1",
                "slice": "s1",
            }
        ],
    )
    with pytest.raises(ValueError, match=r"finite and in \[0, 10\]"):
        evaluate_stage_two(
            dataset_path=dataset_path,
            control_dataset_path=control_dataset_path,
            candidate_checkpoint=cand_ckpt,
            baseline_checkpoint=base_ckpt,
            expanded_benchmark_csv=out_of_range,
            control_benchmark_csv=ctrl_csv,
            route_qa_json=route_qa,
            thresholds=get_default_thresholds(),
            output_path=out_json,
        )


def test_evaluate_stage_two_denominator_and_hash_reporting(tmp_path: Path) -> None:
    images = ["img1.jpg", "img2.jpg"]
    dataset_path = create_npz_dataset(tmp_path / "dataset.npz", images)
    control_dataset_path = create_npz_dataset(
        tmp_path / "control_dataset.npz", ["img3.jpg", "img4.jpg"]
    )
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt", bias_shift=0.1)
    base_ckpt = create_real_checkpoint(tmp_path / "base.pt", bias_shift=0.0)

    exp_csv = create_benchmark_csv(
        tmp_path / "exp.csv",
        [
            {
                "image_path": "img1.jpg",
                "split": "test",
                "scenic_human_mean": "4.0",
                "region": "r1",
                "slice": "s1",
            },
            {
                "image_path": "img2.jpg",
                "split": "test",
                "scenic_human_mean": "6.0",
                "region": "r1",
                "slice": "s1",
            },
        ],
    )
    ctrl_csv = create_benchmark_csv(
        tmp_path / "ctrl.csv",
        [
            {
                "image_path": "img3.jpg",
                "split": "test",
                "scenic_human": "4.0",
                "region": "r1",
                "slice": "s1",
            },
            {
                "image_path": "img4.jpg",
                "split": "test",
                "scenic_human": "6.0",
                "region": "r1",
                "slice": "s1",
            },
        ],
    )
    route_qa = create_route_qa_json(tmp_path / "route_qa.json")
    out_json = tmp_path / "decision.json"

    decision = evaluate_stage_two(
        dataset_path=dataset_path,
        control_dataset_path=control_dataset_path,
        candidate_checkpoint=cand_ckpt,
        baseline_checkpoint=base_ckpt,
        expanded_benchmark_csv=exp_csv,
        control_benchmark_csv=ctrl_csv,
        route_qa_json=route_qa,
        thresholds=get_default_thresholds(),
        output_path=out_json,
    )

    assert decision["candidate"]["sha256"] == _sha(cand_ckpt)
    assert decision["baseline"]["sha256"] == _sha(base_ckpt)
    assert decision["expanded_human_benchmark"]["candidate_metrics"]["samples"] == 2

    # Path absent from prepared dataset
    exp_absent_path = create_benchmark_csv(
        tmp_path / "exp_absent.csv",
        [
            {
                "image_path": "img_missing.jpg",
                "split": "test",
                "scenic_human_mean": "4.0",
                "region": "r1",
                "slice": "s1",
            },
        ],
    )
    with pytest.raises(ValueError, match="absent from the prepared dataset"):
        evaluate_stage_two(
            dataset_path=dataset_path,
            control_dataset_path=control_dataset_path,
            candidate_checkpoint=cand_ckpt,
            baseline_checkpoint=base_ckpt,
            expanded_benchmark_csv=exp_absent_path,
            control_benchmark_csv=ctrl_csv,
            route_qa_json=route_qa,
            thresholds=get_default_thresholds(),
            output_path=out_json,
        )


def test_evaluate_stage_two_passing_decision_schema_and_gates(tmp_path: Path) -> None:
    images = ["img3.jpg", "img4.jpg"]
    dataset_path = create_npz_dataset(
        tmp_path / "dataset.npz",
        ["train.jpg", "val.jpg"] + images,
        splits=["train", "val", "test", "test"],
    )
    control_dataset_path = create_npz_dataset(
        tmp_path / "control_dataset.npz", ["img1.jpg", "img2.jpg"]
    )
    cand_ckpt = create_real_checkpoint(
        tmp_path / "cand.pt", bias_shift=0.0, training_dataset=dataset_path
    )
    base_ckpt = create_real_checkpoint(tmp_path / "base.pt", bias_shift=0.0)

    exp_csv = create_benchmark_csv(
        tmp_path / "exp.csv",
        [
            {
                "image_path": "img3.jpg",
                "split": "test",
                "scenic_human_mean": "4.0",
                "region": "r1",
                "slice": "s1",
            },
            {
                "image_path": "img4.jpg",
                "split": "test",
                "scenic_human_mean": "6.0",
                "region": "r1",
                "slice": "s1",
            },
        ],
    )
    ctrl_csv = create_benchmark_csv(
        tmp_path / "ctrl.csv",
        [
            {
                "image_path": "img1.jpg",
                "split": "test",
                "scenic_human": "4.0",
                "region": "r1",
                "slice": "s1",
            },
            {
                "image_path": "img2.jpg",
                "split": "test",
                "scenic_human": "6.0",
                "region": "r1",
                "slice": "s1",
            },
        ],
    )
    route_qa = create_route_qa_json(tmp_path / "route_qa.json")
    out_json = tmp_path / "decision.json"

    decision = evaluate_stage_two(
        dataset_path=dataset_path,
        control_dataset_path=control_dataset_path,
        candidate_checkpoint=cand_ckpt,
        baseline_checkpoint=base_ckpt,
        expanded_benchmark_csv=exp_csv,
        control_benchmark_csv=ctrl_csv,
        route_qa_json=route_qa,
        thresholds=get_default_thresholds(),
        output_path=out_json,
    )

    assert decision["expanded_dataset"]["sha256"] == _sha(dataset_path)
    assert decision["control_dataset"]["sha256"] == _sha(control_dataset_path)
    assert decision["all_gates_pass"], decision["gates"]

    # Verify structured distribution, regional, route, stability, and complexity evidence.
    gates = decision["gates"]
    assert gates["integrity_pass"] is True
    assert gates["route_evidence_pass"] is True
    assert gates["distribution_pass"] is True
    assert "r1" in decision["expanded_human_benchmark"]["region_metrics"]
    route_evidence = decision["route_qa_evidence"]
    assert route_evidence["stability_confirmed"] is True
    assert route_evidence["complexity_accepted"] is True

    # Test gate failure when route invariants fail
    route_qa_failed = create_route_qa_json(
        tmp_path / "route_failed.json", all_invariants_pass=False
    )
    decision_failed = evaluate_stage_two(
        dataset_path=dataset_path,
        control_dataset_path=control_dataset_path,
        candidate_checkpoint=cand_ckpt,
        baseline_checkpoint=base_ckpt,
        expanded_benchmark_csv=exp_csv,
        control_benchmark_csv=ctrl_csv,
        route_qa_json=route_qa_failed,
        thresholds=get_default_thresholds(),
        output_path=out_json,
    )
    assert decision_failed["gates"]["route_evidence_pass"] is False
    assert decision_failed["all_gates_pass"] is False


def test_promote_from_decision_hash_guarded_atomic(tmp_path: Path) -> None:
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt", bias_shift=0.1)
    base_ckpt = create_real_checkpoint(tmp_path / "base.pt")

    registry = tmp_path / "registry.json"
    initial_registry_data = {
        "active": {"checkpoint": str(base_ckpt), "sha256": _sha(base_ckpt)},
        "history": [],
    }
    registry.write_text(json.dumps(initial_registry_data, indent=2), encoding="utf-8")
    reg_hash = _sha(registry)

    decision_file = tmp_path / "decision.json"
    decision_payload = {
        "all_gates_pass": True,
        "candidate": {"checkpoint": str(cand_ckpt), "sha256": _sha(cand_ckpt)},
        "baseline": {"checkpoint": str(base_ckpt), "sha256": _sha(base_ckpt)},
        "expanded_human_benchmark": {
            "candidate_metrics": {
                "mse": 0.1,
                "mae": 0.05,
                "rmse": 0.1,
                "pearson_corr": 0.95,
                "samples": 20,
            }
        },
        "gates": _passing_gates(),
    }
    decision_file.write_text(json.dumps(decision_payload), encoding="utf-8")

    # Hash mismatch on registry expected sha256
    with pytest.raises(ValueError, match="Registry SHA256 mismatch"):
        promote_from_decision(
            decision_path=decision_file,
            candidate_checkpoint=cand_ckpt,
            registry_path=registry,
            expected_registry_sha256="wrong_hash" + "0" * 54,
            run_name="run_1",
        )

    # Hash mismatch on decision candidate sha256 vs actual candidate file
    bad_decision_file = tmp_path / "bad_decision.json"
    bad_decision_payload = dict(decision_payload)
    bad_decision_payload["candidate"] = {
        "checkpoint": str(cand_ckpt),
        "sha256": "0" * 64,
    }
    bad_decision_file.write_text(json.dumps(bad_decision_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Candidate SHA256 mismatch"):
        promote_from_decision(
            decision_path=bad_decision_file,
            candidate_checkpoint=cand_ckpt,
            registry_path=registry,
            expected_registry_sha256=reg_hash,
            run_name="run_1",
        )

    # Successful promotion
    result = promote_from_decision(
        decision_path=decision_file,
        candidate_checkpoint=cand_ckpt,
        registry_path=registry,
        expected_registry_sha256=reg_hash,
        run_name="run_1",
    )
    assert result["status"] == "promoted"

    updated_registry = json.loads(registry.read_text(encoding="utf-8"))
    assert updated_registry["active"]["sha256"] == _sha(cand_ckpt)
    assert len(updated_registry["history"]) == 1
    assert updated_registry["history"][0]["event"] == "promote"


def test_promotion_preserves_immutable_history(tmp_path: Path) -> None:
    cand_ckpt1 = create_real_checkpoint(tmp_path / "cand1.pt", bias_shift=0.1)
    cand_ckpt2 = create_real_checkpoint(tmp_path / "cand2.pt", bias_shift=0.2)
    base_ckpt = create_real_checkpoint(tmp_path / "base.pt")

    registry = tmp_path / "registry.json"
    initial_registry_data = {
        "active": {"checkpoint": str(base_ckpt), "sha256": _sha(base_ckpt)},
        "history": [],
    }
    registry.write_text(json.dumps(initial_registry_data, indent=2), encoding="utf-8")

    dec1 = tmp_path / "dec1.json"
    dec1.write_text(
        json.dumps(
            {
                "all_gates_pass": True,
                "candidate": {
                    "checkpoint": str(cand_ckpt1),
                    "sha256": _sha(cand_ckpt1),
                },
                "baseline": {
                    "checkpoint": str(base_ckpt),
                    "sha256": _sha(base_ckpt),
                },
                "expanded_human_benchmark": {
                    "candidate_metrics": {
                        "mse": 0.1,
                        "mae": 0.05,
                        "rmse": 0.1,
                        "pearson_corr": 0.95,
                        "samples": 20,
                    }
                },
                "gates": _passing_gates(),
            }
        ),
        encoding="utf-8",
    )

    res1 = promote_from_decision(
        decision_path=dec1,
        candidate_checkpoint=cand_ckpt1,
        registry_path=registry,
        expected_registry_sha256=_sha(registry),
        run_name="run_1",
    )

    dec2 = tmp_path / "dec2.json"
    dec2.write_text(
        json.dumps(
            {
                "all_gates_pass": True,
                "candidate": {
                    "checkpoint": str(cand_ckpt2),
                    "sha256": _sha(cand_ckpt2),
                },
                "baseline": {
                    "checkpoint": str(cand_ckpt1),
                    "sha256": _sha(cand_ckpt1),
                },
                "expanded_human_benchmark": {
                    "candidate_metrics": {
                        "mse": 0.1,
                        "mae": 0.05,
                        "rmse": 0.1,
                        "pearson_corr": 0.95,
                        "samples": 20,
                    }
                },
                "gates": _passing_gates(),
            }
        ),
        encoding="utf-8",
    )

    promote_from_decision(
        decision_path=dec2,
        candidate_checkpoint=cand_ckpt2,
        registry_path=registry,
        expected_registry_sha256=res1["new_registry_sha256"],
        run_name="run_2",
    )

    reg_data = json.loads(registry.read_text(encoding="utf-8"))
    assert len(reg_data["history"]) == 2
    assert reg_data["history"][0]["record"]["sha256"] == _sha(cand_ckpt1)
    assert reg_data["history"][1]["record"]["sha256"] == _sha(cand_ckpt2)


def test_rollback_to_exact_historical_checkpoint(tmp_path: Path) -> None:
    old_ckpt = create_real_checkpoint(tmp_path / "old.pt", bias_shift=0.0)
    new_ckpt = create_real_checkpoint(tmp_path / "new.pt", bias_shift=0.3)

    old_sha = _sha(old_ckpt)
    new_sha = _sha(new_ckpt)

    registry = tmp_path / "registry.json"
    registry_data = {
        "active": {
            "checkpoint": str(new_ckpt),
            "sha256": new_sha,
            "run_name": "run_2",
        },
        "history": [
            {
                "event": "promote",
                "record": {
                    "checkpoint": str(old_ckpt),
                    "sha256": old_sha,
                    "run_name": "run_1",
                },
            }
        ],
    }
    registry.write_text(json.dumps(registry_data, indent=2), encoding="utf-8")

    # Rollback with incorrect registry hash fails
    with pytest.raises(ValueError, match="Registry SHA256 mismatch"):
        rollback_registry(
            registry,
            target_history_index=0,
            expected_registry_sha256="wrong_hash" + "0" * 54,
        )

    # Rollback with invalid target index fails
    with pytest.raises(ValueError, match="Invalid target history index"):
        rollback_registry(
            registry, target_history_index=99, expected_registry_sha256=_sha(registry)
        )

    # Successful rollback
    result = rollback_registry(
        registry_path=registry,
        target_history_index=0,
        expected_registry_sha256=_sha(registry),
    )
    assert result["status"] == "rolled_back"

    reg_after = json.loads(registry.read_text(encoding="utf-8"))
    assert reg_after["active"]["sha256"] == old_sha
    assert len(reg_after["history"]) == 2
    assert reg_after["history"][1]["event"] == "rollback"

    # Rollback fails if historical checkpoint file is missing or corrupted (hash mismatch)
    old_ckpt.write_bytes(b"corrupted contents")
    reg_corrupt_data = {
        "active": {
            "checkpoint": str(new_ckpt),
            "sha256": new_sha,
        },
        "history": [
            {
                "event": "promote",
                "record": {
                    "checkpoint": str(old_ckpt),
                    "sha256": old_sha,
                },
            }
        ],
    }
    registry.write_text(json.dumps(reg_corrupt_data, indent=2), encoding="utf-8")
    with pytest.raises(
        ValueError, match="Historical checkpoint identity validation failed"
    ):
        rollback_registry(
            registry, target_history_index=0, expected_registry_sha256=_sha(registry)
        )


def test_rollback_restores_prior_active_from_recorded_event(tmp_path: Path) -> None:
    prior_ckpt = create_real_checkpoint(tmp_path / "prior.pt", bias_shift=0.0)
    prior_sha = _sha(prior_ckpt)
    promoted_ckpt = create_real_checkpoint(tmp_path / "promoted.pt", bias_shift=0.3)
    prior_active = {
        "checkpoint": str(prior_ckpt),
        "run_name": "prior",
    }
    promoted_active = {
        "checkpoint": str(promoted_ckpt),
        "sha256": _sha(promoted_ckpt),
        "run_name": "promoted",
    }
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps(
            {
                "active": promoted_active,
                "history": [
                    {
                        "event": "promote_policy_override",
                        "record": promoted_active,
                        "prior_active": prior_active,
                    }
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    result = rollback_registry(
        registry_path=registry,
        target_history_index=0,
        expected_registry_sha256=_sha(registry),
        expected_checkpoint_sha256=prior_sha,
    )

    expected_prior_active = {**prior_active, "sha256": prior_sha}
    assert result["active"] == expected_prior_active
    registry_data = json.loads(registry.read_text(encoding="utf-8"))
    assert registry_data["active"] == expected_prior_active
    assert registry_data["history"][-1]["prior_active"] == promoted_active


def test_rejected_decision_preserves_registry_bytes(tmp_path: Path) -> None:
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps({"active": {"checkpoint": "old.pt"}, "history": []}),
        encoding="utf-8",
    )
    before = registry.read_bytes()
    decision = tmp_path / "decision.json"
    decision.write_text(json.dumps({"all_gates_pass": False}), encoding="utf-8")
    candidate = tmp_path / "candidate.pt"
    candidate.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError):
        promote_from_decision(decision, candidate, registry, _sha(registry), "run")
    assert registry.read_bytes() == before


def test_promote_from_decision_rejects_string_false_and_non_dict(
    tmp_path: Path,
) -> None:
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt")
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps(
            {
                "active": {"checkpoint": str(cand_ckpt), "sha256": _sha(cand_ckpt)},
                "history": [],
            }
        ),
        encoding="utf-8",
    )
    reg_hash = _sha(registry)
    dec_file = tmp_path / "dec_string_false.json"
    dec_file.write_text(
        json.dumps(
            {
                "all_gates_pass": "false",
                "candidate": {"checkpoint": str(cand_ckpt), "sha256": _sha(cand_ckpt)},
                "expanded_human_benchmark": {
                    "candidate_metrics": {
                        "mse": 0.1,
                        "mae": 0.05,
                        "rmse": 0.1,
                        "pearson_corr": 0.95,
                        "samples": 20,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="all_gates_pass != True"):
        promote_from_decision(
            decision_path=dec_file,
            candidate_checkpoint=cand_ckpt,
            registry_path=registry,
            expected_registry_sha256=reg_hash,
            run_name="run_1",
        )

    dec_file_true_str = tmp_path / "dec_string_true.json"
    dec_file_true_str.write_text(
        json.dumps(
            {
                "all_gates_pass": "true",
                "candidate": {"checkpoint": str(cand_ckpt), "sha256": _sha(cand_ckpt)},
                "expanded_human_benchmark": {
                    "candidate_metrics": {
                        "mse": 0.1,
                        "mae": 0.05,
                        "rmse": 0.1,
                        "pearson_corr": 0.95,
                        "samples": 20,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="all_gates_pass != True"):
        promote_from_decision(
            decision_path=dec_file_true_str,
            candidate_checkpoint=cand_ckpt,
            registry_path=registry,
            expected_registry_sha256=reg_hash,
            run_name="run_1",
        )

    # Non-dict decision
    dec_non_dict = tmp_path / "dec_non_dict.json"
    dec_non_dict.write_text(json.dumps(["not", "a", "dict"]), encoding="utf-8")
    with pytest.raises(ValueError, match="is not a dictionary"):
        promote_from_decision(
            decision_path=dec_non_dict,
            candidate_checkpoint=cand_ckpt,
            registry_path=registry,
            expected_registry_sha256=reg_hash,
            run_name="run_1",
        )


def test_evaluate_stage_two_rejects_paused_or_legacy_candidate(
    tmp_path: Path,
) -> None:
    images = ["img1.jpg", "img2.jpg"]
    ds_path = create_npz_dataset(tmp_path / "ds.npz", images)
    control_dataset_path = create_npz_dataset(
        tmp_path / "control_dataset.npz", ["img3.jpg"]
    )
    base_ckpt = create_real_checkpoint(tmp_path / "base.pt")
    exp_csv = create_benchmark_csv(
        tmp_path / "exp.csv",
        [
            {
                "image_path": "img1.jpg",
                "split": "test",
                "scenic_human": 5.0,
                "region": "r1",
            },
            {
                "image_path": "img2.jpg",
                "split": "test",
                "scenic_human": 6.0,
                "region": "r1",
            },
        ],
    )
    ctrl_csv = create_benchmark_csv(
        tmp_path / "ctrl.csv",
        [
            {"image_path": "img1.jpg", "split": "val", "scenic_human": 5.0},
            {"image_path": "img2.jpg", "split": "val", "scenic_human": 6.0},
        ],
    )
    route_qa = create_route_qa_json(tmp_path / "route_qa.json")
    out_json = tmp_path / "dec.json"

    # Paused state candidate
    paused_cand = tmp_path / "paused_cand.pt"
    model = ScenicRegressionModel(vit_dim=8, terrain_dim=2, num_classes=3)
    torch.save(
        {
            "checkpoint_schema_version": 1,
            "checkpoint_state": "paused",
            "model_state_dict": model.state_dict(),
            "vit_dim": 8,
            "terrain_dim": 2,
            "num_classes": 3,
        },
        paused_cand,
    )

    with pytest.raises(ValueError, match="checkpoint_state must be 'completed'"):
        evaluate_stage_two(
            dataset_path=ds_path,
            control_dataset_path=control_dataset_path,
            candidate_checkpoint=paused_cand,
            baseline_checkpoint=base_ckpt,
            expanded_benchmark_csv=exp_csv,
            control_benchmark_csv=ctrl_csv,
            route_qa_json=route_qa,
            thresholds=get_default_thresholds(),
            output_path=out_json,
        )

    # Legacy candidate (missing schema version / state)
    legacy_cand = create_legacy_checkpoint(tmp_path / "legacy_cand.pt")
    with pytest.raises(ValueError, match="missing required keys"):
        evaluate_stage_two(
            dataset_path=ds_path,
            control_dataset_path=control_dataset_path,
            candidate_checkpoint=legacy_cand,
            baseline_checkpoint=base_ckpt,
            expanded_benchmark_csv=exp_csv,
            control_benchmark_csv=ctrl_csv,
            route_qa_json=route_qa,
            thresholds=get_default_thresholds(),
            output_path=out_json,
        )


def test_evaluate_stage_two_accepts_legacy_baseline(tmp_path: Path) -> None:
    images = ["img1.jpg", "img2.jpg"]
    ds_path = create_npz_dataset(
        tmp_path / "ds.npz",
        ["train.jpg", "val.jpg"] + images,
        splits=["train", "val", "test", "test"],
    )
    control_dataset_path = create_npz_dataset(
        tmp_path / "control_dataset.npz", ["img3.jpg", "img4.jpg"]
    )
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt", training_dataset=ds_path)
    legacy_base_ckpt = create_legacy_checkpoint(tmp_path / "legacy_base.pt")

    exp_csv = create_benchmark_csv(
        tmp_path / "exp.csv",
        [
            {
                "image_path": "img1.jpg",
                "split": "test",
                "scenic_human": 5.0,
                "region": "r1",
            },
            {
                "image_path": "img2.jpg",
                "split": "test",
                "scenic_human": 6.0,
                "region": "r1",
            },
        ],
    )
    ctrl_csv = create_benchmark_csv(
        tmp_path / "ctrl.csv",
        [
            {"image_path": "img3.jpg", "split": "test", "scenic_human": 5.0},
            {"image_path": "img4.jpg", "split": "test", "scenic_human": 6.0},
        ],
    )
    route_qa = create_route_qa_json(tmp_path / "route_qa.json")
    out_json = tmp_path / "dec.json"

    decision = evaluate_stage_two(
        dataset_path=ds_path,
        control_dataset_path=control_dataset_path,
        candidate_checkpoint=cand_ckpt,
        baseline_checkpoint=legacy_base_ckpt,
        expanded_benchmark_csv=exp_csv,
        control_benchmark_csv=ctrl_csv,
        route_qa_json=route_qa,
        thresholds=get_default_thresholds(),
        output_path=out_json,
    )
    assert decision["gates"]["integrity_pass"] is True


def test_evaluate_stage_two_rejects_dataset_overlap(tmp_path: Path) -> None:
    images = ["img1.jpg", "img2.jpg"]
    ds_path = create_npz_dataset(tmp_path / "ds.npz", images)
    # Control dataset must be disjoint from the expanded prepared dataset: img1.jpg
    # appears in both, so evaluation must fail closed before any benchmark work.
    control_dataset_path = create_npz_dataset(
        tmp_path / "control_dataset.npz", ["img1.jpg"]
    )
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt")
    base_ckpt = create_real_checkpoint(tmp_path / "base.pt")

    exp_csv = create_benchmark_csv(
        tmp_path / "exp.csv",
        [
            {
                "image_path": "img1.jpg",
                "split": "test",
                "scenic_human": 5.0,
                "region": "r1",
            },
            {
                "image_path": "img2.jpg",
                "split": "test",
                "scenic_human": 6.0,
                "region": "r1",
            },
        ],
    )
    ctrl_csv = create_benchmark_csv(
        tmp_path / "ctrl.csv",
        [
            {
                "image_path": "img1.jpg",
                "split": "test",
                "scenic_human": 5.0,
                "region": "r1",
            },
        ],
    )
    route_qa = create_route_qa_json(tmp_path / "route_qa.json")
    out_json = tmp_path / "dec.json"

    with pytest.raises(
        ValueError,
        match="Overlap detected between expanded and control prepared datasets",
    ):
        evaluate_stage_two(
            dataset_path=ds_path,
            control_dataset_path=control_dataset_path,
            candidate_checkpoint=cand_ckpt,
            baseline_checkpoint=base_ckpt,
            expanded_benchmark_csv=exp_csv,
            control_benchmark_csv=ctrl_csv,
            route_qa_json=route_qa,
            thresholds=get_default_thresholds(),
            output_path=out_json,
        )


def test_evaluate_stage_two_rejects_malformed_routes(tmp_path: Path) -> None:
    images = ["img1.jpg", "img2.jpg"]
    ds_path = create_npz_dataset(tmp_path / "ds.npz", images)
    control_dataset_path = create_npz_dataset(
        tmp_path / "control_dataset.npz", ["img3.jpg", "img4.jpg"]
    )
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt")
    base_ckpt = create_real_checkpoint(tmp_path / "base.pt")

    exp_csv = create_benchmark_csv(
        tmp_path / "exp.csv",
        [
            {
                "image_path": "img1.jpg",
                "split": "test",
                "scenic_human": 5.0,
                "region": "r1",
            },
            {
                "image_path": "img2.jpg",
                "split": "test",
                "scenic_human": 6.0,
                "region": "r1",
            },
        ],
    )
    ctrl_csv = create_benchmark_csv(
        tmp_path / "ctrl.csv",
        [
            {"image_path": "img3.jpg", "split": "test", "scenic_human": 5.0},
            {"image_path": "img4.jpg", "split": "test", "scenic_human": 6.0},
        ],
    )

    malformed_cases = [
        {
            "routes": {"scenic": {}},
            "all_invariants_pass": True,
            "stability_confirmed": True,
            "complexity_accepted": True,
        },  # dict instead of list
        {
            "routes": [],
            "all_invariants_pass": True,
            "stability_confirmed": True,
            "complexity_accepted": True,
        },  # empty list
        {
            "routes": ["not_a_dict"],
            "all_invariants_pass": True,
            "stability_confirmed": True,
            "complexity_accepted": True,
        },  # list of non-dicts
        {
            "routes": [{}],
            "all_invariants_pass": True,
            "stability_confirmed": True,
            "complexity_accepted": True,
        },  # list of empty dicts
    ]

    for i, data in enumerate(malformed_cases):
        rq_path = tmp_path / f"rq_{i}.json"
        rq_path.write_text(json.dumps(data), encoding="utf-8")
        out_json = tmp_path / f"dec_{i}.json"
        decision = evaluate_stage_two(
            dataset_path=ds_path,
            control_dataset_path=control_dataset_path,
            candidate_checkpoint=cand_ckpt,
            baseline_checkpoint=base_ckpt,
            expanded_benchmark_csv=exp_csv,
            control_benchmark_csv=ctrl_csv,
            route_qa_json=rq_path,
            thresholds=get_default_thresholds(),
            output_path=out_json,
        )
        assert decision["gates"]["route_evidence_pass"] is False


def test_promotion_content_addressing_isolates_from_candidate_mutation(
    tmp_path: Path,
) -> None:
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt", bias_shift=0.1)
    base_ckpt = create_real_checkpoint(tmp_path / "base.pt")

    registry = tmp_path / "registry.json"
    initial_registry_data = {
        "active": {"checkpoint": str(base_ckpt), "sha256": _sha(base_ckpt)},
        "history": [],
    }
    registry.write_text(json.dumps(initial_registry_data, indent=2), encoding="utf-8")
    reg_hash = _sha(registry)
    orig_cand_sha = _sha(cand_ckpt)

    decision_file = tmp_path / "decision.json"
    decision_payload = {
        "all_gates_pass": True,
        "candidate": {"checkpoint": str(cand_ckpt), "sha256": orig_cand_sha},
        "baseline": {"checkpoint": str(base_ckpt), "sha256": _sha(base_ckpt)},
        "expanded_human_benchmark": {
            "candidate_metrics": {
                "mse": 0.1,
                "mae": 0.05,
                "rmse": 0.1,
                "pearson_corr": 0.95,
                "samples": 20,
            }
        },
        "gates": _passing_gates(),
    }
    decision_file.write_text(json.dumps(decision_payload), encoding="utf-8")

    result = promote_from_decision(
        decision_path=decision_file,
        candidate_checkpoint=cand_ckpt,
        registry_path=registry,
        expected_registry_sha256=reg_hash,
        run_name="run_1",
    )
    # Active record stores a portable registry-relative path, never host-absolute
    assert result["active"]["checkpoint"] == f"checkpoints/{orig_cand_sha}.pt"
    published_active = registry.parent / Path(result["active"]["checkpoint"])
    assert published_active.exists()
    assert published_active != cand_ckpt.resolve()
    assert _sha(published_active) == orig_cand_sha

    # Overwrite the original candidate file in training workspace
    cand_ckpt.write_bytes(b"overwritten candidate bytes")

    # Active checkpoint in registry and published file remain unchanged
    reg_data_after = json.loads(registry.read_text(encoding="utf-8"))
    assert reg_data_after["active"]["checkpoint"] == f"checkpoints/{orig_cand_sha}.pt"
    active_after_path = registry.parent / Path(reg_data_after["active"]["checkpoint"])
    assert active_after_path.exists()
    assert _sha(active_after_path) == orig_cand_sha
    assert active_after_path.read_bytes() != cand_ckpt.read_bytes()
    assert "updated_at" in reg_data_after["active"]
    assert "promoted_at" in reg_data_after["active"]
    assert reg_data_after["active"]["metrics"]["corr"] == 0.95


def test_promote_from_decision_accepts_missing_sha_active_baseline(
    tmp_path: Path,
) -> None:
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt", bias_shift=0.1)
    base_ckpt = create_real_checkpoint(tmp_path / "base.pt")

    # Baseline active record lacks sha256 (canonical production baseline registry format)
    registry = tmp_path / "registry.json"
    initial_registry_data = {
        "active": {"checkpoint": str(base_ckpt)},
        "history": [],
    }
    registry.write_text(json.dumps(initial_registry_data, indent=2), encoding="utf-8")
    reg_hash = _sha(registry)

    decision_file = tmp_path / "decision.json"
    decision_payload = {
        "all_gates_pass": True,
        "candidate": {"checkpoint": str(cand_ckpt), "sha256": _sha(cand_ckpt)},
        "baseline": {"checkpoint": str(base_ckpt), "sha256": _sha(base_ckpt)},
        "expanded_human_benchmark": {
            "candidate_metrics": {
                "mse": 0.1,
                "mae": 0.05,
                "rmse": 0.1,
                "pearson_corr": 0.95,
                "samples": 20,
            }
        },
        "gates": _passing_gates(),
    }
    decision_file.write_text(json.dumps(decision_payload), encoding="utf-8")

    result = promote_from_decision(
        decision_path=decision_file,
        candidate_checkpoint=cand_ckpt,
        registry_path=registry,
        expected_registry_sha256=reg_hash,
        run_name="run_1",
    )
    assert result["status"] == "promoted"
    active = result["active"]
    assert "updated_at" in active
    assert "promoted_at" in active
    assert active["updated_at"] == active["promoted_at"]
    assert active["sha256"] == _sha(cand_ckpt)
    assert active["metrics"]["corr"] == 0.95
    assert active["metrics"]["mae"] == 0.05
    assert active["metrics"]["rmse"] == 0.1
    assert active["metrics"]["samples"] == 20


def test_promote_from_decision_rejects_absent_or_malformed_metrics(
    tmp_path: Path,
) -> None:
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt", bias_shift=0.1)
    base_ckpt = create_real_checkpoint(tmp_path / "base.pt")
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps(
            {
                "active": {"checkpoint": str(base_ckpt), "sha256": _sha(base_ckpt)},
                "history": [],
            }
        ),
        encoding="utf-8",
    )
    reg_hash = _sha(registry)

    bad_metrics_cases = [
        {},  # missing expanded_human_benchmark
        {"expanded_human_benchmark": {}},  # missing candidate_metrics
        {
            "expanded_human_benchmark": {
                "candidate_metrics": {"mae": 0.1, "rmse": 0.1, "samples": 10}
            }
        },  # missing corr
        {
            "expanded_human_benchmark": {
                "candidate_metrics": {"pearson_corr": 0.9, "rmse": 0.1, "samples": 10}
            }
        },  # missing mae
        {
            "expanded_human_benchmark": {
                "candidate_metrics": {"pearson_corr": 0.9, "mae": 0.1, "samples": 10}
            }
        },  # missing rmse
        {
            "expanded_human_benchmark": {
                "candidate_metrics": {"pearson_corr": 0.9, "mae": 0.1, "rmse": 0.1}
            }
        },  # missing samples
        {
            "expanded_human_benchmark": {
                "candidate_metrics": {
                    "pearson_corr": True,
                    "mae": 0.1,
                    "rmse": 0.1,
                    "samples": 10,
                }
            }
        },  # bool corr
        {
            "expanded_human_benchmark": {
                "candidate_metrics": {
                    "pearson_corr": 0.9,
                    "mae": 0.1,
                    "rmse": 0.1,
                    "samples": True,
                }
            }
        },  # bool samples
        {
            "expanded_human_benchmark": {
                "candidate_metrics": {
                    "pearson_corr": 0.9,
                    "mae": 0.1,
                    "rmse": 0.1,
                    "samples": 0,
                }
            }
        },  # non-positive samples
    ]

    for i, extra in enumerate(bad_metrics_cases):
        dec_file = tmp_path / f"dec_bad_{i}.json"
        payload = {
            "all_gates_pass": True,
            "candidate": {"checkpoint": str(cand_ckpt), "sha256": _sha(cand_ckpt)},
            "baseline": {"checkpoint": str(base_ckpt), "sha256": _sha(base_ckpt)},
            "gates": _passing_gates(),
        }
        payload.update(extra)
        dec_file.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match="candidate metric"):
            promote_from_decision(
                decision_path=dec_file,
                candidate_checkpoint=cand_ckpt,
                registry_path=registry,
                expected_registry_sha256=reg_hash,
                run_name="run_1",
            )


def test_promote_with_user_override_success_records_prior_active_and_hashes(
    tmp_path: Path,
) -> None:
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt", bias_shift=0.1)
    base_ckpt = create_real_checkpoint(tmp_path / "base.pt")
    decision_file = _write_rejected_decision(
        tmp_path / "decision.json", cand_ckpt, base_ckpt
    )
    evaluation_file = _write_evaluation_evidence(
        tmp_path / "evaluation.json", cand_ckpt, base_ckpt
    )
    override_file = create_override_file(
        tmp_path / "override.json", cand_ckpt, decision_file, evaluation_file
    )
    override_sha = _sha(override_file)

    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps(
            {
                "active": {"checkpoint": str(base_ckpt), "sha256": _sha(base_ckpt)},
                "history": [],
            }
        ),
        encoding="utf-8",
    )
    reg_hash = _sha(registry)

    result = promote_with_user_override(
        override_path=override_file,
        candidate_checkpoint=cand_ckpt,
        registry_path=registry,
        expected_registry_sha256=reg_hash,
        run_name="override_run",
    )
    assert result["status"] == "activated_by_user_override"
    assert result["new_registry_sha256"] == _sha(registry)

    updated = json.loads(registry.read_text(encoding="utf-8"))
    active = updated["active"]
    assert active["sha256"] == _sha(cand_ckpt)
    assert active["run_name"] == "override_run"
    assert active["metrics"] == {
        "samples": 20,
        "mse": 1.2,
        "mae": 0.8,
        "rmse": 1.0954451150103321,
        "pearson_corr": 0.4,
        "corr": 0.4,
    }
    # Registry stores a portable registry-relative path, never host-absolute
    assert active["checkpoint"] == f"checkpoints/{_sha(cand_ckpt)}.pt"
    published = registry.parent / Path(active["checkpoint"])
    assert published.exists()
    assert _sha(published) == _sha(cand_ckpt)
    assert active["override_path"] == str(override_file.resolve())
    assert active["override_sha256"] == override_sha
    assert active["evidence"]["final_decision"]["sha256"] == _sha(decision_file)
    assert active["evidence"]["evaluation"]["sha256"] == _sha(evaluation_file)
    assert active["acknowledged_failed_gates"] == [
        "expanded_benchmark_improvement_pass"
    ]

    assert len(updated["history"]) == 1
    event = updated["history"][0]
    assert event["event"] == "promote_user_override"
    assert event["override"]["path"] == str(override_file.resolve())
    assert event["override"]["sha256"] == override_sha
    assert event["prior_active"]["checkpoint"] == str(base_ckpt)
    assert event["prior_active"]["sha256"] == _sha(base_ckpt)
    assert event["evidence"]["final_decision"]["sha256"] == _sha(decision_file)
    assert event["evidence"]["evaluation"]["sha256"] == _sha(evaluation_file)


def test_promote_with_user_override_false_approval_leaves_registry_unchanged(
    tmp_path: Path,
) -> None:
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt", bias_shift=0.1)
    base_ckpt = create_real_checkpoint(tmp_path / "base.pt")
    decision_file = _write_rejected_decision(
        tmp_path / "decision.json", cand_ckpt, base_ckpt
    )
    evaluation_file = _write_evaluation_evidence(
        tmp_path / "evaluation.json", cand_ckpt, base_ckpt
    )
    override_file = create_override_file(
        tmp_path / "override.json",
        cand_ckpt,
        decision_file,
        evaluation_file,
        activation_approved=False,
    )
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps(
            {
                "active": {"checkpoint": str(base_ckpt), "sha256": _sha(base_ckpt)},
                "history": [],
            }
        ),
        encoding="utf-8",
    )
    before = registry.read_bytes()
    with pytest.raises(ValueError, match="activation_approved"):
        promote_with_user_override(
            override_path=override_file,
            candidate_checkpoint=cand_ckpt,
            registry_path=registry,
            expected_registry_sha256=_sha(registry),
            run_name="run",
        )
    assert registry.read_bytes() == before


def test_promote_with_user_override_missing_metrics_leaves_registry_unchanged(
    tmp_path: Path,
) -> None:
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt", bias_shift=0.1)
    base_ckpt = create_real_checkpoint(tmp_path / "base.pt")
    decision_file = _write_rejected_decision(
        tmp_path / "decision.json", cand_ckpt, base_ckpt
    )
    decision_data = json.loads(decision_file.read_text(encoding="utf-8"))
    del decision_data["expanded_human_benchmark"]
    decision_file.write_text(json.dumps(decision_data), encoding="utf-8")
    evaluation_file = _write_evaluation_evidence(
        tmp_path / "evaluation.json", cand_ckpt, base_ckpt
    )
    override_file = create_override_file(
        tmp_path / "override.json", cand_ckpt, decision_file, evaluation_file
    )
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps(
            {
                "active": {"checkpoint": str(base_ckpt), "sha256": _sha(base_ckpt)},
                "history": [],
            }
        ),
        encoding="utf-8",
    )
    before = registry.read_bytes()

    with pytest.raises(ValueError, match="missing expanded_human_benchmark"):
        promote_with_user_override(
            override_path=override_file,
            candidate_checkpoint=cand_ckpt,
            registry_path=registry,
            expected_registry_sha256=_sha(registry),
            run_name="run",
        )

    assert registry.read_bytes() == before


def test_promote_with_user_override_evidence_hash_mismatch_leaves_registry_unchanged(
    tmp_path: Path,
) -> None:
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt", bias_shift=0.1)
    base_ckpt = create_real_checkpoint(tmp_path / "base.pt")
    decision_file = _write_rejected_decision(
        tmp_path / "decision.json", cand_ckpt, base_ckpt
    )
    evaluation_file = _write_evaluation_evidence(
        tmp_path / "evaluation.json", cand_ckpt, base_ckpt
    )
    override_file = create_override_file(
        tmp_path / "override.json",
        cand_ckpt,
        decision_file,
        evaluation_file,
        evidence={
            "final_decision": {"path": str(decision_file), "sha256": "0" * 64},
            "evaluation": {
                "path": str(evaluation_file),
                "sha256": _sha(evaluation_file),
            },
        },
    )
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps(
            {
                "active": {"checkpoint": str(base_ckpt), "sha256": _sha(base_ckpt)},
                "history": [],
            }
        ),
        encoding="utf-8",
    )
    before = registry.read_bytes()
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        promote_with_user_override(
            override_path=override_file,
            candidate_checkpoint=cand_ckpt,
            registry_path=registry,
            expected_registry_sha256=_sha(registry),
            run_name="run",
        )
    assert registry.read_bytes() == before


def test_promote_with_user_override_candidate_mismatch_leaves_registry_unchanged(
    tmp_path: Path,
) -> None:
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt", bias_shift=0.1)
    other_ckpt = create_real_checkpoint(tmp_path / "other.pt", bias_shift=0.2)
    base_ckpt = create_real_checkpoint(tmp_path / "base.pt")
    decision_file = _write_rejected_decision(
        tmp_path / "decision.json", cand_ckpt, base_ckpt
    )
    evaluation_file = _write_evaluation_evidence(
        tmp_path / "evaluation.json", cand_ckpt, base_ckpt
    )
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps(
            {
                "active": {"checkpoint": str(base_ckpt), "sha256": _sha(base_ckpt)},
                "history": [],
            }
        ),
        encoding="utf-8",
    )
    before = registry.read_bytes()

    # CLI checkpoint path differs from the override declaration
    override_path_mismatch = create_override_file(
        tmp_path / "override_path.json", cand_ckpt, decision_file, evaluation_file
    )
    with pytest.raises(ValueError, match="candidate checkpoint path"):
        promote_with_user_override(
            override_path=override_path_mismatch,
            candidate_checkpoint=other_ckpt,
            registry_path=registry,
            expected_registry_sha256=_sha(registry),
            run_name="run",
        )
    assert registry.read_bytes() == before

    # Declared candidate SHA256 does not match the file at the declared path
    override_sha_mismatch = create_override_file(
        tmp_path / "override_sha.json",
        cand_ckpt,
        decision_file,
        evaluation_file,
        candidate={"checkpoint": str(cand_ckpt), "sha256": "0" * 64},
    )
    with pytest.raises(ValueError, match="candidate SHA256 mismatch"):
        promote_with_user_override(
            override_path=override_sha_mismatch,
            candidate_checkpoint=cand_ckpt,
            registry_path=registry,
            expected_registry_sha256=_sha(registry),
            run_name="run",
        )
    assert registry.read_bytes() == before


def test_promote_with_user_override_registry_mismatch_leaves_registry_unchanged(
    tmp_path: Path,
) -> None:
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt", bias_shift=0.1)
    base_ckpt = create_real_checkpoint(tmp_path / "base.pt")
    decision_file = _write_rejected_decision(
        tmp_path / "decision.json", cand_ckpt, base_ckpt
    )
    evaluation_file = _write_evaluation_evidence(
        tmp_path / "evaluation.json", cand_ckpt, base_ckpt
    )
    override_file = create_override_file(
        tmp_path / "override.json", cand_ckpt, decision_file, evaluation_file
    )
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps(
            {
                "active": {"checkpoint": str(base_ckpt), "sha256": _sha(base_ckpt)},
                "history": [],
            }
        ),
        encoding="utf-8",
    )
    before = registry.read_bytes()
    with pytest.raises(ValueError, match="Registry SHA256 mismatch"):
        promote_with_user_override(
            override_path=override_file,
            candidate_checkpoint=cand_ckpt,
            registry_path=registry,
            expected_registry_sha256="0" * 64,
            run_name="run",
        )
    assert registry.read_bytes() == before


def test_promote_with_user_override_rejects_malformed_schema_and_acknowledgements(
    tmp_path: Path,
) -> None:
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt", bias_shift=0.1)
    base_ckpt = create_real_checkpoint(tmp_path / "base.pt")
    decision_file = _write_rejected_decision(
        tmp_path / "decision.json", cand_ckpt, base_ckpt
    )
    evaluation_file = _write_evaluation_evidence(
        tmp_path / "evaluation.json", cand_ckpt, base_ckpt
    )
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps(
            {
                "active": {"checkpoint": str(base_ckpt), "sha256": _sha(base_ckpt)},
                "history": [],
            }
        ),
        encoding="utf-8",
    )
    before = registry.read_bytes()
    cases = [
        {"schema_version": 2},
        {"schema_version": "1"},
        {"action": "activate_candidate"},
        {"activation_approved": "true"},
        {"acknowledged_failed_gates": []},
        {"acknowledged_risks": []},
    ]
    for i, overrides in enumerate(cases):
        override_file = create_override_file(
            tmp_path / f"override_{i}.json",
            cand_ckpt,
            decision_file,
            evaluation_file,
            **overrides,
        )
        with pytest.raises(ValueError):
            promote_with_user_override(
                override_path=override_file,
                candidate_checkpoint=cand_ckpt,
                registry_path=registry,
                expected_registry_sha256=_sha(registry),
                run_name="run",
            )
        assert registry.read_bytes() == before


def test_promote_with_user_override_stores_portable_path_and_rollback_resolves_it(
    tmp_path: Path,
) -> None:
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt", bias_shift=0.1)
    base_ckpt = create_real_checkpoint(tmp_path / "base.pt")
    decision_file = _write_rejected_decision(
        tmp_path / "decision.json", cand_ckpt, base_ckpt
    )
    evaluation_file = _write_evaluation_evidence(
        tmp_path / "evaluation.json", cand_ckpt, base_ckpt
    )
    override_file = create_override_file(
        tmp_path / "override.json", cand_ckpt, decision_file, evaluation_file
    )
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps(
            {
                "active": {"checkpoint": str(base_ckpt), "sha256": _sha(base_ckpt)},
                "history": [],
            }
        ),
        encoding="utf-8",
    )

    result = promote_with_user_override(
        override_path=override_file,
        candidate_checkpoint=cand_ckpt,
        registry_path=registry,
        expected_registry_sha256=_sha(registry),
        run_name="override_run",
    )
    # Portable registry-relative value, not a host-absolute path
    portable = result["active"]["checkpoint"]
    assert portable == f"checkpoints/{_sha(cand_ckpt)}.pt"
    assert not Path(portable).is_absolute()
    resolved = registry.parent / Path(portable)
    assert resolved.is_file()
    assert _sha(resolved) == _sha(cand_ckpt)
    assert (
        json.loads(registry.read_text(encoding="utf-8"))["active"]["checkpoint"]
        == portable
    )

    # Rollback restores the prior active (absolute base path still resolves)
    rollback_result = rollback_registry(
        registry,
        target_history_index=0,
        expected_registry_sha256=result["new_registry_sha256"],
    )
    assert rollback_result["active"]["checkpoint"] == str(base_ckpt)
    reg_after_first = json.loads(registry.read_text(encoding="utf-8"))

    # The rollback event recorded the override active (portable path) as its
    # prior_active; rolling back again must resolve it against the registry.
    assert reg_after_first["history"][1]["prior_active"]["checkpoint"] == portable
    rollback_result2 = rollback_registry(
        registry,
        target_history_index=1,
        expected_registry_sha256=_sha(registry),
    )
    assert rollback_result2["active"]["checkpoint"] == portable
    assert rollback_result2["active"]["sha256"] == _sha(cand_ckpt)
    restored = registry.parent / Path(rollback_result2["active"]["checkpoint"])
    assert restored.is_file()
    assert _sha(restored) == _sha(cand_ckpt)


def _write_registry(registry: Path, active_ckpt: Path) -> Path:
    registry.write_text(
        json.dumps(
            {
                "active": {"checkpoint": str(active_ckpt), "sha256": _sha(active_ckpt)},
                "history": [],
            }
        ),
        encoding="utf-8",
    )
    return registry


def test_promote_from_decision_rejects_forged_aggregate_and_missing_gates(
    tmp_path: Path,
) -> None:
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt", bias_shift=0.1)
    base_ckpt = create_real_checkpoint(tmp_path / "base.pt")
    registry = _write_registry(tmp_path / "registry.json", base_ckpt)
    before = registry.read_bytes()

    failed_gate = _passing_gates()
    failed_gate["route_evidence_pass"] = False
    missing_gate = _passing_gates()
    del missing_gate["calibration_pass"]
    string_gate = _passing_gates()
    string_gate["distribution_pass"] = "true"
    unknown_gate = {**_passing_gates(), "custom_pass": True}
    cases = [
        (failed_gate, "route_evidence_pass"),
        (missing_gate, "calibration_pass"),
        (string_gate, "distribution_pass"),
        (unknown_gate, "unrecognized gates: custom_pass"),
        ({}, "compound gates missing"),
        (None, "no compound gate results"),
    ]
    for i, (gates, message) in enumerate(cases):
        payload: dict[str, typing.Any] = {
            # Forged aggregate: claims success regardless of gate results
            "all_gates_pass": True,
            "candidate": {"checkpoint": str(cand_ckpt), "sha256": _sha(cand_ckpt)},
            "baseline": {"checkpoint": str(base_ckpt), "sha256": _sha(base_ckpt)},
            "expanded_human_benchmark": {
                "candidate_metrics": {
                    "mae": 0.05,
                    "rmse": 0.1,
                    "pearson_corr": 0.95,
                    "samples": 20,
                }
            },
        }
        if gates is not None:
            payload["gates"] = gates
        dec_file = tmp_path / f"forged_{i}.json"
        dec_file.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            promote_from_decision(
                decision_path=dec_file,
                candidate_checkpoint=cand_ckpt,
                registry_path=registry,
                expected_registry_sha256=_sha(registry),
                run_name="run",
            )
        assert registry.read_bytes() == before
    assert not (tmp_path / "checkpoints").exists()


def test_promote_with_user_override_rejects_unrelated_or_stale_evidence(
    tmp_path: Path,
) -> None:
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt", bias_shift=0.1)
    other_ckpt = create_real_checkpoint(tmp_path / "other.pt", bias_shift=0.2)
    base_ckpt = create_real_checkpoint(tmp_path / "base.pt")
    newer_base = create_real_checkpoint(tmp_path / "newer_base.pt", bias_shift=0.3)
    decision_file = _write_rejected_decision(
        tmp_path / "decision.json", cand_ckpt, base_ckpt
    )
    matching_eval = _write_evaluation_evidence(
        tmp_path / "evaluation.json", cand_ckpt, base_ckpt
    )
    unrelated_cand_eval = _write_evaluation_evidence(
        tmp_path / "eval_other_cand.json", other_ckpt, base_ckpt
    )
    other_base_eval = _write_evaluation_evidence(
        tmp_path / "eval_other_base.json", cand_ckpt, newer_base
    )
    unrelated_decision = _write_rejected_decision(
        tmp_path / "decision_other.json", other_ckpt, base_ckpt
    )

    cases = [
        (
            "current",
            decision_file,
            unrelated_cand_eval,
            "evidence.evaluation candidate sha256",
        ),
        (
            "current",
            unrelated_decision,
            matching_eval,
            "evidence.final_decision candidate sha256",
        ),
        ("current", decision_file, other_base_eval, "bind different baselines"),
        # Registry active moved on after evaluation: evidence is stale
        ("newer", decision_file, matching_eval, "evidence baseline does not match"),
    ]
    for i, (active, dec, ev, message) in enumerate(cases):
        registry = _write_registry(
            tmp_path / f"registry_{i}.json",
            base_ckpt if active == "current" else newer_base,
        )
        before = registry.read_bytes()
        override_file = create_override_file(
            tmp_path / f"override_{i}.json", cand_ckpt, dec, ev
        )
        with pytest.raises(ValueError, match=message):
            promote_with_user_override(
                override_path=override_file,
                candidate_checkpoint=cand_ckpt,
                registry_path=registry,
                expected_registry_sha256=_sha(registry),
                run_name="run",
            )
        assert registry.read_bytes() == before
    assert not (tmp_path / "checkpoints").exists()


def test_promote_with_user_override_activates_real_rejected_stage_two_decision(
    tmp_path: Path,
) -> None:
    dataset_path = create_npz_dataset(
        tmp_path / "dataset.npz",
        ["train.jpg", "val.jpg", "img3.jpg", "img4.jpg"],
        splits=["train", "val", "test", "test"],
    )
    cand_ckpt = create_real_checkpoint(
        tmp_path / "cand.pt", bias_shift=0.1, training_dataset=dataset_path
    )
    base_ckpt = create_real_checkpoint(tmp_path / "base.pt")
    control_dataset_path = create_npz_dataset(
        tmp_path / "control_dataset.npz", ["img1.jpg", "img2.jpg"]
    )
    exp_csv = create_benchmark_csv(
        tmp_path / "exp.csv",
        [
            {
                "image_path": image,
                "split": "test",
                "scenic_human_mean": score,
                "region": "r1",
                "slice": "s1",
            }
            for image, score in (("img3.jpg", "4.0"), ("img4.jpg", "6.0"))
        ],
    )
    ctrl_csv = create_benchmark_csv(
        tmp_path / "ctrl.csv",
        [
            {
                "image_path": image,
                "split": "test",
                "scenic_human": score,
                "region": "r1",
                "slice": "s1",
            }
            for image, score in (("img1.jpg", "4.0"), ("img2.jpg", "6.0"))
        ],
    )
    thresholds = get_default_thresholds()
    thresholds["min_expanded_mse_improvement"] = 1000.0
    decision_file = tmp_path / "decision.json"
    decision = evaluate_stage_two(
        dataset_path=dataset_path,
        control_dataset_path=control_dataset_path,
        candidate_checkpoint=cand_ckpt,
        baseline_checkpoint=base_ckpt,
        expanded_benchmark_csv=exp_csv,
        control_benchmark_csv=ctrl_csv,
        route_qa_json=create_route_qa_json(tmp_path / "route_qa.json"),
        thresholds=thresholds,
        output_path=decision_file,
    )
    assert decision["all_gates_pass"] is False
    failed_gates = [name for name, ok in decision["gates"].items() if not ok]
    assert "expanded_benchmark_improvement_pass" in failed_gates

    val_dataset = create_npz_dataset(
        tmp_path / "val.npz", ["val1.jpg", "val2.jpg"], splits=["val", "val"]
    )
    val_csv = create_benchmark_csv(
        tmp_path / "val.csv",
        [
            {
                "image_path": image,
                "split": "val",
                "scenic_human_mean": score,
                "region": "r1",
            }
            for image, score in (("val1.jpg", "5.0"), ("val2.jpg", "7.0"))
        ],
    )
    evaluation_file = tmp_path / "validation.json"
    evaluate_candidate_validation(
        dataset_path=val_dataset,
        candidate_checkpoint=cand_ckpt,
        baseline_checkpoint=base_ckpt,
        expanded_benchmark_csv=val_csv,
        output_path=evaluation_file,
    )

    # Promotion through the passing path is refused for this real decision
    registry = _write_registry(tmp_path / "registry.json", base_ckpt)
    with pytest.raises(ValueError, match="all_gates_pass != True"):
        promote_from_decision(
            decision_path=decision_file,
            candidate_checkpoint=cand_ckpt,
            registry_path=registry,
            expected_registry_sha256=_sha(registry),
            run_name="run",
        )

    override_file = create_override_file(
        tmp_path / "override.json",
        cand_ckpt,
        decision_file,
        evaluation_file,
        acknowledged_failed_gates=failed_gates,
    )
    result = promote_with_user_override(
        override_path=override_file,
        candidate_checkpoint=cand_ckpt,
        registry_path=registry,
        expected_registry_sha256=_sha(registry),
        run_name="override_run",
    )
    assert result["status"] == "activated_by_user_override"
    expected_metrics = decision["expanded_human_benchmark"]["candidate_metrics"]
    active = json.loads(registry.read_text(encoding="utf-8"))["active"]
    assert active["sha256"] == _sha(cand_ckpt)
    assert active["metrics"]["corr"] == expected_metrics["pearson_corr"]
    assert active["metrics"]["mae"] == expected_metrics["mae"]
    assert active["metrics"]["samples"] == expected_metrics["samples"]
    assert active["evidence"]["final_decision"]["sha256"] == _sha(decision_file)
    assert active["evidence"]["evaluation"]["sha256"] == _sha(evaluation_file)

    # The same evidence is now stale: the registry baseline is the candidate
    replay = create_override_file(
        tmp_path / "override_replay.json", cand_ckpt, decision_file, evaluation_file
    )
    before = registry.read_bytes()
    with pytest.raises(ValueError, match="evidence baseline does not match"):
        promote_with_user_override(
            override_path=replay,
            candidate_checkpoint=cand_ckpt,
            registry_path=registry,
            expected_registry_sha256=_sha(registry),
            run_name="replay",
        )
    assert registry.read_bytes() == before


def test_rollback_rejects_explicit_checkpoint_hash_mismatch(tmp_path: Path) -> None:
    old_ckpt = create_real_checkpoint(tmp_path / "old.pt", bias_shift=0.0)
    new_ckpt = create_real_checkpoint(tmp_path / "new.pt", bias_shift=0.3)
    other_sha = _sha(create_real_checkpoint(tmp_path / "x.pt", bias_shift=0.5))
    active = {"checkpoint": str(new_ckpt), "sha256": _sha(new_ckpt)}
    registry = tmp_path / "registry.json"

    # Recorded history hash matches the file, but the operator requested another
    registry.write_text(
        json.dumps(
            {
                "active": active,
                "history": [
                    {
                        "event": "promote",
                        "record": active,
                        "prior_active": {
                            "checkpoint": str(old_ckpt),
                            "sha256": _sha(old_ckpt),
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    before = registry.read_bytes()
    with pytest.raises(ValueError, match="requested checkpoint SHA256"):
        rollback_registry(
            registry,
            target_history_index=0,
            expected_registry_sha256=_sha(registry),
            expected_checkpoint_sha256=other_sha,
        )
    assert registry.read_bytes() == before

    # Unrecorded history hash: the requested hash must match the actual file
    registry.write_text(
        json.dumps(
            {
                "active": active,
                "history": [
                    {
                        "event": "promote",
                        "record": active,
                        "prior_active": {"checkpoint": str(old_ckpt)},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    before = registry.read_bytes()
    with pytest.raises(ValueError, match="identity validation failed"):
        rollback_registry(
            registry,
            target_history_index=0,
            expected_registry_sha256=_sha(registry),
            expected_checkpoint_sha256=other_sha,
        )
    assert registry.read_bytes() == before

    # Matching explicit hash (case-insensitive) restores the recorded checkpoint
    result = rollback_registry(
        registry,
        target_history_index=0,
        expected_registry_sha256=_sha(registry),
        expected_checkpoint_sha256=_sha(old_ckpt).upper(),
    )
    assert result["active"]["sha256"] == _sha(old_ckpt)


def test_evaluate_active_baseline_success(tmp_path: Path) -> None:
    ckpt = create_legacy_checkpoint(tmp_path / "baseline.pt")
    npz_path = create_npz_dataset(
        tmp_path / "dataset.npz",
        image_paths=["img1.jpg", "img2.jpg"],
        splits=["test", "test"],
    )
    control_npz = create_npz_dataset(
        tmp_path / "control_dataset.npz",
        image_paths=["img3.jpg", "img4.jpg"],
        splits=["test", "test"],
    )
    exp_csv = tmp_path / "expanded.csv"
    with open(exp_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image_path", "split", "scenic_human_mean", "region", "slice"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "image_path": "img1.jpg",
                "split": "test",
                "scenic_human_mean": "5.0",
                "region": "us_west",
                "slice": "mountain",
            }
        )
        writer.writerow(
            {
                "image_path": "img2.jpg",
                "split": "test",
                "scenic_human_mean": "6.0",
                "region": "us_east",
                "slice": "coastal",
            }
        )

    ctrl_csv = tmp_path / "control.csv"
    with open(ctrl_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image_path", "split", "scenic_human_mean", "region", "slice"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "image_path": "img3.jpg",
                "split": "test",
                "scenic_human_mean": "4.5",
                "region": "us_central",
                "slice": "plains",
            }
        )
        writer.writerow(
            {
                "image_path": "img4.jpg",
                "split": "test",
                "scenic_human_mean": "7.2",
                "region": "us_south",
                "slice": "forest",
            }
        )

    output_json = tmp_path / "baseline_summary.json"
    summary = evaluate_active_baseline(
        dataset_path=npz_path,
        control_dataset_path=control_npz,
        checkpoint_path=ckpt,
        expanded_benchmark_csv=exp_csv,
        control_benchmark_csv=ctrl_csv,
        output_path=output_json,
    )

    assert output_json.exists()
    assert summary["hashes"]["dataset_sha256"] == file_sha256(npz_path)
    assert summary["hashes"]["checkpoint_sha256"] == file_sha256(ckpt)
    assert summary["hashes"]["expanded_benchmark_sha256"] == file_sha256(exp_csv)
    assert summary["hashes"]["control_benchmark_sha256"] == file_sha256(ctrl_csv)

    assert summary["deterministic_inference"]["tolerance"] == 1e-7
    assert summary["deterministic_inference"]["max_absolute_difference"] <= 1e-7

    assert summary["sample_counts"]["dataset_total"] == 2
    assert summary["sample_counts"]["dataset_test"] == 2
    assert summary["sample_counts"]["expanded_benchmark_test"] == 2
    assert summary["sample_counts"]["control_benchmark_test"] == 2

    assert "expanded_human_benchmark" in summary["benchmarks"]
    assert "control_benchmark" in summary["benchmarks"]
    exp_m = summary["benchmarks"]["expanded_human_benchmark"]["metrics"]
    assert exp_m["samples"] == 2
    assert "mae" in exp_m
    assert "rmse" in exp_m
    assert "pearson_corr" in exp_m
    assert "spearman_corr" in exp_m

    assert "expanded_human_benchmark" in summary["calibration_distribution_summary"]
    cal = summary["calibration_distribution_summary"]["expanded_human_benchmark"]
    assert "calibration_error" in cal
    assert "prediction_mean" in cal


def test_evaluate_active_baseline_missing_identity(tmp_path: Path) -> None:
    ckpt = create_legacy_checkpoint(tmp_path / "baseline.pt")
    npz_path = create_npz_dataset(
        tmp_path / "dataset.npz",
        image_paths=["img1.jpg"],
        splits=["test"],
    )
    control_npz = create_npz_dataset(
        tmp_path / "control_dataset.npz",
        image_paths=["img3.jpg"],
        splits=["test"],
    )

    exp_csv = tmp_path / "expanded.csv"
    with open(exp_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image_path", "split", "scenic_human_mean"]
        )
        writer.writeheader()
        writer.writerow(
            {"image_path": "img1.jpg", "split": "test", "scenic_human_mean": "5.0"}
        )
        writer.writerow(
            {
                "image_path": "img_missing.jpg",
                "split": "test",
                "scenic_human_mean": "6.0",
            }
        )

    ctrl_csv = tmp_path / "control.csv"
    with open(ctrl_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image_path", "split", "scenic_human_mean"]
        )
        writer.writeheader()
        writer.writerow(
            {"image_path": "img3.jpg", "split": "test", "scenic_human_mean": "4.5"}
        )

    with pytest.raises(ValueError, match="absent from the prepared dataset"):
        evaluate_active_baseline(
            dataset_path=npz_path,
            control_dataset_path=control_npz,
            checkpoint_path=ckpt,
            expanded_benchmark_csv=exp_csv,
            control_benchmark_csv=ctrl_csv,
        )


def test_evaluate_active_baseline_split_mismatch(tmp_path: Path) -> None:
    ckpt = create_legacy_checkpoint(tmp_path / "baseline.pt")
    npz_path = create_npz_dataset(
        tmp_path / "dataset.npz",
        image_paths=["img1.jpg"],
        splits=["train"],
    )
    control_npz = create_npz_dataset(
        tmp_path / "control_dataset.npz",
        image_paths=["img2.jpg"],
        splits=["test"],
    )

    exp_csv = tmp_path / "expanded.csv"
    with open(exp_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image_path", "split", "scenic_human_mean"]
        )
        writer.writeheader()
        writer.writerow(
            {"image_path": "img1.jpg", "split": "test", "scenic_human_mean": "5.0"}
        )

    ctrl_csv = tmp_path / "control.csv"
    with open(ctrl_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image_path", "split", "scenic_human_mean"]
        )
        writer.writeheader()
        writer.writerow(
            {"image_path": "img2.jpg", "split": "test", "scenic_human_mean": "4.5"}
        )

    with pytest.raises(ValueError, match="relabels non-test prepared identity"):
        evaluate_active_baseline(
            dataset_path=npz_path,
            control_dataset_path=control_npz,
            checkpoint_path=ckpt,
            expanded_benchmark_csv=exp_csv,
            control_benchmark_csv=ctrl_csv,
        )


def test_evaluate_active_baseline_nondeterminism_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = create_legacy_checkpoint(tmp_path / "baseline.pt")
    npz_path = create_npz_dataset(
        tmp_path / "dataset.npz",
        image_paths=["img1.jpg"],
        splits=["test"],
    )
    control_npz = create_npz_dataset(
        tmp_path / "control_dataset.npz",
        image_paths=["img2.jpg"],
        splits=["test"],
    )

    exp_csv = tmp_path / "expanded.csv"
    with open(exp_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image_path", "split", "scenic_human_mean"]
        )
        writer.writeheader()
        writer.writerow(
            {"image_path": "img1.jpg", "split": "test", "scenic_human_mean": "5.0"}
        )

    ctrl_csv = tmp_path / "control.csv"
    with open(ctrl_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image_path", "split", "scenic_human_mean"]
        )
        writer.writeheader()
        writer.writerow(
            {"image_path": "img2.jpg", "split": "test", "scenic_human_mean": "4.5"}
        )

    import scenicdriver.scenic_scorer.active_evaluation

    original_predict = scenicdriver.scenic_scorer.active_evaluation.predict_dataset
    call_count = 0

    def mock_predict(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        res = original_predict(*args, **kwargs)
        if call_count == 2:
            res = res + 1e-5
        return res

    monkeypatch.setattr(
        scenicdriver.scenic_scorer.active_evaluation, "predict_dataset", mock_predict
    )

    with pytest.raises(ValueError, match="Deterministic CPU inference failure"):
        evaluate_active_baseline(
            dataset_path=npz_path,
            control_dataset_path=control_npz,
            checkpoint_path=ckpt,
            expanded_benchmark_csv=exp_csv,
            control_benchmark_csv=ctrl_csv,
        )


def test_evaluate_active_baseline_disjoint_benchmark_overlap(tmp_path: Path) -> None:
    ckpt = create_legacy_checkpoint(tmp_path / "baseline.pt")
    npz_path = create_npz_dataset(
        tmp_path / "dataset.npz",
        image_paths=["img1.jpg", "img2.jpg"],
        splits=["test", "test"],
    )
    control_npz = create_npz_dataset(
        tmp_path / "control_dataset.npz",
        image_paths=["img1.jpg"],
        splits=["test"],
    )

    exp_csv = tmp_path / "expanded.csv"
    with open(exp_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image_path", "split", "scenic_human_mean"]
        )
        writer.writeheader()
        writer.writerow(
            {"image_path": "img1.jpg", "split": "test", "scenic_human_mean": "5.0"}
        )

    ctrl_csv = tmp_path / "control.csv"
    with open(ctrl_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image_path", "split", "scenic_human_mean"]
        )
        writer.writeheader()
        writer.writerow(
            {"image_path": "img1.jpg", "split": "test", "scenic_human_mean": "4.5"}
        )

    with pytest.raises(
        ValueError, match="Overlap detected between expanded and control"
    ):
        evaluate_active_baseline(
            dataset_path=npz_path,
            control_dataset_path=control_npz,
            checkpoint_path=ckpt,
            expanded_benchmark_csv=exp_csv,
            control_benchmark_csv=ctrl_csv,
        )


def test_evaluate_candidate_validation_filters_only_split_val_rows(
    tmp_path: Path,
) -> None:
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt", bias_shift=0.1)
    base_ckpt = create_legacy_checkpoint(tmp_path / "base.pt")
    npz_path = create_npz_dataset(
        tmp_path / "dataset.npz",
        image_paths=["val1.jpg", "val2.jpg", "test1.jpg"],
        splits=["val", "val", "test"],
    )

    exp_csv = tmp_path / "benchmark.csv"
    with open(exp_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image_path", "split", "scenic_human_mean", "region"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "image_path": "val1.jpg",
                "split": "val",
                "scenic_human_mean": "6.0",
                "region": "r1",
            }
        )
        writer.writerow(
            {
                "image_path": "val2.jpg",
                "split": "val",
                "scenic_human_mean": "8.0",
                "region": "r1",
            }
        )
        writer.writerow(
            {
                "image_path": "test1.jpg",
                "split": "test",
                "scenic_human_mean": "1.0",
                "region": "r2",
            }
        )

    out_json = tmp_path / "val_result.json"
    result = evaluate_candidate_validation(
        dataset_path=npz_path,
        candidate_checkpoint=cand_ckpt,
        baseline_checkpoint=base_ckpt,
        expanded_benchmark_csv=exp_csv,
        output_path=out_json,
    )

    assert result["candidate_metrics"]["samples"] == 2
    assert result["baseline_metrics"]["samples"] == 2
    assert out_json.exists()


def test_evaluate_candidate_validation_rejects_missing_val_or_no_val_rows(
    tmp_path: Path,
) -> None:
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt")
    base_ckpt = create_legacy_checkpoint(tmp_path / "base.pt")
    npz_path = create_npz_dataset(
        tmp_path / "dataset.npz",
        image_paths=["img1.jpg"],
        splits=["test"],
    )

    # 1. No split column
    csv_no_split = tmp_path / "no_split.csv"
    with open(csv_no_split, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "scenic_human_mean"])
        writer.writeheader()
        writer.writerow({"image_path": "img1.jpg", "scenic_human_mean": "5.0"})

    with pytest.raises(ValueError, match="requires an explicit split column"):
        evaluate_candidate_validation(
            dataset_path=npz_path,
            candidate_checkpoint=cand_ckpt,
            baseline_checkpoint=base_ckpt,
            expanded_benchmark_csv=csv_no_split,
            output_path=tmp_path / "out.json",
        )

    # 2. No split=val rows
    csv_no_val = tmp_path / "no_val.csv"
    with open(csv_no_val, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image_path", "split", "scenic_human_mean"]
        )
        writer.writeheader()
        writer.writerow(
            {"image_path": "img1.jpg", "split": "test", "scenic_human_mean": "5.0"}
        )

    with pytest.raises(ValueError, match="contains no split=val rows"):
        evaluate_candidate_validation(
            dataset_path=npz_path,
            candidate_checkpoint=cand_ckpt,
            baseline_checkpoint=base_ckpt,
            expanded_benchmark_csv=csv_no_val,
            output_path=tmp_path / "out.json",
        )


def test_evaluate_candidate_validation_rejects_mislabeled_or_non_val_npz_identity(
    tmp_path: Path,
) -> None:
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt")
    base_ckpt = create_legacy_checkpoint(tmp_path / "base.pt")
    npz_path = create_npz_dataset(
        tmp_path / "dataset.npz",
        image_paths=["img1.jpg"],
        splits=["test"],
    )

    exp_csv = tmp_path / "mislabeled.csv"
    with open(exp_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image_path", "split", "scenic_human_mean"]
        )
        writer.writeheader()
        writer.writerow(
            {"image_path": "img1.jpg", "split": "val", "scenic_human_mean": "5.0"}
        )

    with pytest.raises(ValueError, match="relabels non-val prepared identity"):
        evaluate_candidate_validation(
            dataset_path=npz_path,
            candidate_checkpoint=cand_ckpt,
            baseline_checkpoint=base_ckpt,
            expanded_benchmark_csv=exp_csv,
            output_path=tmp_path / "out.json",
        )


def test_evaluate_candidate_validation_rejects_weak_targets_and_nonfinite(
    tmp_path: Path,
) -> None:
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt")
    base_ckpt = create_legacy_checkpoint(tmp_path / "base.pt")
    npz_path = create_npz_dataset(
        tmp_path / "dataset.npz",
        image_paths=["val1.jpg"],
        splits=["val"],
    )

    # 1. Weak target field only (scenic_score)
    weak_csv = tmp_path / "weak.csv"
    with open(weak_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "split", "scenic_score"])
        writer.writeheader()
        writer.writerow(
            {"image_path": "val1.jpg", "split": "val", "scenic_score": "5.0"}
        )

    with pytest.raises(
        ValueError, match="val target must be scenic_human_mean or scenic_human"
    ):
        evaluate_candidate_validation(
            dataset_path=npz_path,
            candidate_checkpoint=cand_ckpt,
            baseline_checkpoint=base_ckpt,
            expanded_benchmark_csv=weak_csv,
            output_path=tmp_path / "out.json",
        )

    # 2. Out of range human target (> 10)
    range_csv = tmp_path / "range.csv"
    with open(range_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image_path", "split", "scenic_human_mean"]
        )
        writer.writeheader()
        writer.writerow(
            {"image_path": "val1.jpg", "split": "val", "scenic_human_mean": "15.0"}
        )

    with pytest.raises(
        ValueError, match="human targets must be finite and in \\[0, 10\\]"
    ):
        evaluate_candidate_validation(
            dataset_path=npz_path,
            candidate_checkpoint=cand_ckpt,
            baseline_checkpoint=base_ckpt,
            expanded_benchmark_csv=range_csv,
            output_path=tmp_path / "out.json",
        )


def test_evaluate_candidate_validation_exact_denominator_and_metrics(
    tmp_path: Path,
) -> None:
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt", bias_shift=0.0)
    base_ckpt = create_legacy_checkpoint(tmp_path / "base.pt")
    npz_path = create_npz_dataset(
        tmp_path / "dataset.npz",
        image_paths=["v1.jpg", "v2.jpg"],
        splits=["val", "val"],
    )

    exp_csv = tmp_path / "valid.csv"
    with open(exp_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image_path", "split", "scenic_human_mean", "region", "slice"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "image_path": "v1.jpg",
                "split": "val",
                "scenic_human_mean": "5.0",
                "region": "r1",
                "slice": "s1",
            }
        )
        writer.writerow(
            {
                "image_path": "v2.jpg",
                "split": "val",
                "scenic_human_mean": "7.0",
                "region": "r1",
                "slice": "s1",
            }
        )

    out_json = tmp_path / "decision_val.json"
    result = evaluate_candidate_validation(
        dataset_path=npz_path,
        candidate_checkpoint=cand_ckpt,
        baseline_checkpoint=base_ckpt,
        expanded_benchmark_csv=exp_csv,
        output_path=out_json,
    )

    assert "candidate" in result
    assert "baseline" in result
    assert "candidate_metrics" in result
    assert "baseline_metrics" in result
    assert "mse_improvement" in result
    assert "sliced_metrics" in result
    assert "region_metrics" in result
    assert result["candidate_metrics"]["samples"] == 2
    assert json.loads(out_json.read_text(encoding="utf-8")) == result


def test_route_evidence_pass_bound_two_role_fixture(tmp_path: Path) -> None:
    images = ["img1.jpg", "img2.jpg"]
    ds_path = create_npz_dataset(
        tmp_path / "ds.npz",
        ["train.jpg", "val.jpg"] + images,
        splits=["train", "val", "test", "test"],
    )
    control_dataset_path = create_npz_dataset(
        tmp_path / "control_dataset.npz", ["img3.jpg", "img4.jpg"]
    )
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt", training_dataset=ds_path)
    base_ckpt = create_real_checkpoint(tmp_path / "base.pt")

    exp_csv = create_benchmark_csv(
        tmp_path / "exp.csv",
        [
            {
                "image_path": "img1.jpg",
                "split": "test",
                "scenic_human": 5.0,
                "region": "r1",
            },
            {
                "image_path": "img2.jpg",
                "split": "test",
                "scenic_human": 6.0,
                "region": "r1",
            },
        ],
    )
    ctrl_csv = create_benchmark_csv(
        tmp_path / "ctrl.csv",
        [
            {"image_path": "img3.jpg", "split": "test", "scenic_human": 5.0},
            {"image_path": "img4.jpg", "split": "test", "scenic_human": 6.0},
        ],
    )

    rq_path = create_route_qa_json(
        tmp_path / "route_qa_bound.json",
        candidate_checkpoint=cand_ckpt,
        baseline_checkpoint=base_ckpt,
    )
    out_json = tmp_path / "decision_bound.json"
    decision = evaluate_stage_two(
        dataset_path=ds_path,
        control_dataset_path=control_dataset_path,
        candidate_checkpoint=cand_ckpt,
        baseline_checkpoint=base_ckpt,
        expanded_benchmark_csv=exp_csv,
        control_benchmark_csv=ctrl_csv,
        route_qa_json=rq_path,
        thresholds=get_default_thresholds(),
        output_path=out_json,
    )
    assert decision["gates"]["route_evidence_pass"] is True
    assert decision["all_gates_pass"] is True


def test_route_evidence_fails_baseline_only(tmp_path: Path) -> None:
    images = ["img1.jpg", "img2.jpg"]
    ds_path = create_npz_dataset(tmp_path / "ds.npz", images)
    control_dataset_path = create_npz_dataset(
        tmp_path / "control_dataset.npz", ["img3.jpg", "img4.jpg"]
    )
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt")
    base_ckpt = create_real_checkpoint(tmp_path / "base.pt")

    exp_csv = create_benchmark_csv(
        tmp_path / "exp.csv",
        [
            {
                "image_path": "img1.jpg",
                "split": "test",
                "scenic_human": 5.0,
                "region": "r1",
            },
            {
                "image_path": "img2.jpg",
                "split": "test",
                "scenic_human": 6.0,
                "region": "r1",
            },
        ],
    )
    ctrl_csv = create_benchmark_csv(
        tmp_path / "ctrl.csv",
        [
            {"image_path": "img3.jpg", "split": "test", "scenic_human": 5.0},
            {"image_path": "img4.jpg", "split": "test", "scenic_human": 6.0},
        ],
    )

    base_sha = file_sha256(base_ckpt)
    cand_sha = file_sha256(cand_ckpt)

    rep = tmp_path / "base_rep.json"
    rep.write_text("{}", encoding="utf-8")
    rep_sha = file_sha256(rep)

    data = {
        "candidate_checkpoint_sha256": cand_sha,
        "baseline_checkpoint_sha256": base_sha,
        "routes": [
            {
                "route_id": "r1",
                "role": "baseline",
                "checkpoint_sha256": base_sha,
                "report_path": str(rep),
                "report_sha256": rep_sha,
                "invariants_pass": True,
            }
        ],
        "all_invariants_pass": True,
        "stability_confirmed": True,
        "complexity_accepted": True,
    }
    rq_path = tmp_path / "route_qa_base_only.json"
    rq_path.write_text(json.dumps(data), encoding="utf-8")

    out_json = tmp_path / "decision_base_only.json"
    decision = evaluate_stage_two(
        dataset_path=ds_path,
        control_dataset_path=control_dataset_path,
        candidate_checkpoint=cand_ckpt,
        baseline_checkpoint=base_ckpt,
        expanded_benchmark_csv=exp_csv,
        control_benchmark_csv=ctrl_csv,
        route_qa_json=rq_path,
        thresholds=get_default_thresholds(),
        output_path=out_json,
    )
    assert decision["gates"]["route_evidence_pass"] is False
    assert decision["all_gates_pass"] is False


def test_route_evidence_fails_mismatched_checkpoint(tmp_path: Path) -> None:
    images = ["img1.jpg", "img2.jpg"]
    ds_path = create_npz_dataset(tmp_path / "ds.npz", images)
    control_dataset_path = create_npz_dataset(
        tmp_path / "control_dataset.npz", ["img3.jpg", "img4.jpg"]
    )
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt")
    base_ckpt = create_real_checkpoint(tmp_path / "base.pt")

    exp_csv = create_benchmark_csv(
        tmp_path / "exp.csv",
        [
            {
                "image_path": "img1.jpg",
                "split": "test",
                "scenic_human": 5.0,
                "region": "r1",
            },
            {
                "image_path": "img2.jpg",
                "split": "test",
                "scenic_human": 6.0,
                "region": "r1",
            },
        ],
    )
    ctrl_csv = create_benchmark_csv(
        tmp_path / "ctrl.csv",
        [
            {"image_path": "img3.jpg", "split": "test", "scenic_human": 5.0},
            {"image_path": "img4.jpg", "split": "test", "scenic_human": 6.0},
        ],
    )

    rq_path = create_route_qa_json(
        tmp_path / "route_qa_mismatch.json",
        candidate_checkpoint=cand_ckpt,
        baseline_checkpoint=base_ckpt,
        candidate_sha256="0000000000000000000000000000000000000000000000000000000000000000",
    )
    out_json = tmp_path / "decision_mismatch.json"
    decision = evaluate_stage_two(
        dataset_path=ds_path,
        control_dataset_path=control_dataset_path,
        candidate_checkpoint=cand_ckpt,
        baseline_checkpoint=base_ckpt,
        expanded_benchmark_csv=exp_csv,
        control_benchmark_csv=ctrl_csv,
        route_qa_json=rq_path,
        thresholds=get_default_thresholds(),
        output_path=out_json,
    )
    assert decision["gates"]["route_evidence_pass"] is False
    assert decision["all_gates_pass"] is False


def test_route_evidence_fails_missing_report(tmp_path: Path) -> None:
    images = ["img1.jpg", "img2.jpg"]
    ds_path = create_npz_dataset(tmp_path / "ds.npz", images)
    control_dataset_path = create_npz_dataset(
        tmp_path / "control_dataset.npz", ["img3.jpg", "img4.jpg"]
    )
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt")
    base_ckpt = create_real_checkpoint(tmp_path / "base.pt")

    exp_csv = create_benchmark_csv(
        tmp_path / "exp.csv",
        [
            {
                "image_path": "img1.jpg",
                "split": "test",
                "scenic_human": 5.0,
                "region": "r1",
            },
            {
                "image_path": "img2.jpg",
                "split": "test",
                "scenic_human": 6.0,
                "region": "r1",
            },
        ],
    )
    ctrl_csv = create_benchmark_csv(
        tmp_path / "ctrl.csv",
        [
            {"image_path": "img3.jpg", "split": "test", "scenic_human": 5.0},
            {"image_path": "img4.jpg", "split": "test", "scenic_human": 6.0},
        ],
    )

    cand_sha = file_sha256(cand_ckpt)
    base_sha = file_sha256(base_ckpt)

    data = {
        "candidate_checkpoint_sha256": cand_sha,
        "baseline_checkpoint_sha256": base_sha,
        "routes": [
            {
                "route_id": "r1",
                "role": "candidate",
                "checkpoint_sha256": cand_sha,
                "report_path": str(tmp_path / "nonexistent_report.json"),
                "report_sha256": "abcdef1234567890abcdef1234567890abcdef1234567890abcdef1234567890",
                "invariants_pass": True,
            },
            {
                "route_id": "r2",
                "role": "baseline",
                "checkpoint_sha256": base_sha,
                "report_path": str(tmp_path / "nonexistent_report2.json"),
                "report_sha256": "abcdef1234567890abcdef1234567890abcdef1234567890abcdef1234567890",
                "invariants_pass": True,
            },
        ],
        "all_invariants_pass": True,
        "stability_confirmed": True,
        "complexity_accepted": True,
    }
    rq_path = tmp_path / "route_qa_missing_report.json"
    rq_path.write_text(json.dumps(data), encoding="utf-8")

    out_json = tmp_path / "decision_missing_report.json"
    decision = evaluate_stage_two(
        dataset_path=ds_path,
        control_dataset_path=control_dataset_path,
        candidate_checkpoint=cand_ckpt,
        baseline_checkpoint=base_ckpt,
        expanded_benchmark_csv=exp_csv,
        control_benchmark_csv=ctrl_csv,
        route_qa_json=rq_path,
        thresholds=get_default_thresholds(),
        output_path=out_json,
    )
    assert decision["gates"]["route_evidence_pass"] is False
    assert decision["all_gates_pass"] is False


def test_route_evidence_fails_report_hash_mismatch(tmp_path: Path) -> None:
    images = ["img1.jpg", "img2.jpg"]
    ds_path = create_npz_dataset(tmp_path / "ds.npz", images)
    control_dataset_path = create_npz_dataset(
        tmp_path / "control_dataset.npz", ["img3.jpg", "img4.jpg"]
    )
    cand_ckpt = create_real_checkpoint(tmp_path / "cand.pt")
    base_ckpt = create_real_checkpoint(tmp_path / "base.pt")

    exp_csv = create_benchmark_csv(
        tmp_path / "exp.csv",
        [
            {
                "image_path": "img1.jpg",
                "split": "test",
                "scenic_human": 5.0,
                "region": "r1",
            },
            {
                "image_path": "img2.jpg",
                "split": "test",
                "scenic_human": 6.0,
                "region": "r1",
            },
        ],
    )
    ctrl_csv = create_benchmark_csv(
        tmp_path / "ctrl.csv",
        [
            {"image_path": "img3.jpg", "split": "test", "scenic_human": 5.0},
            {"image_path": "img4.jpg", "split": "test", "scenic_human": 6.0},
        ],
    )

    cand_sha = file_sha256(cand_ckpt)
    base_sha = file_sha256(base_ckpt)

    rep = tmp_path / "report_real.json"
    rep.write_text("{}", encoding="utf-8")

    data = {
        "candidate_checkpoint_sha256": cand_sha,
        "baseline_checkpoint_sha256": base_sha,
        "routes": [
            {
                "route_id": "r1",
                "role": "candidate",
                "checkpoint_sha256": cand_sha,
                "report_path": str(rep),
                "report_sha256": "bad_report_hash_0000000000000000000000000000000000000000000000",
                "invariants_pass": True,
            },
            {
                "route_id": "r2",
                "role": "baseline",
                "checkpoint_sha256": base_sha,
                "report_path": str(rep),
                "report_sha256": file_sha256(rep),
                "invariants_pass": True,
            },
        ],
        "all_invariants_pass": True,
        "stability_confirmed": True,
        "complexity_accepted": True,
    }
    rq_path = tmp_path / "route_qa_bad_report_sha.json"
    rq_path.write_text(json.dumps(data), encoding="utf-8")

    out_json = tmp_path / "decision_bad_report_sha.json"
    decision = evaluate_stage_two(
        dataset_path=ds_path,
        control_dataset_path=control_dataset_path,
        candidate_checkpoint=cand_ckpt,
        baseline_checkpoint=base_ckpt,
        expanded_benchmark_csv=exp_csv,
        control_benchmark_csv=ctrl_csv,
        route_qa_json=rq_path,
        thresholds=get_default_thresholds(),
        output_path=out_json,
    )
    assert decision["gates"]["route_evidence_pass"] is False
    assert decision["all_gates_pass"] is False


def _stage_two_inputs(tmp_path: Path) -> dict[str, typing.Any]:
    expanded = create_npz_dataset(
        tmp_path / "dataset.npz",
        ["train.jpg", "val.jpg", "e1.jpg", "e2.jpg"],
        splits=["train", "val", "test", "test"],
    )
    control = create_npz_dataset(tmp_path / "control.npz", ["c1.jpg", "c2.jpg"])
    candidate = create_real_checkpoint(tmp_path / "cand.pt", training_dataset=expanded)
    baseline = create_real_checkpoint(tmp_path / "base.pt")
    benchmarks = []
    for name, images in (
        ("expanded", ["e1.jpg", "e2.jpg"]),
        ("control", ["c1.jpg", "c2.jpg"]),
    ):
        benchmarks.append(
            create_benchmark_csv(
                tmp_path / f"{name}.csv",
                [
                    {"image_path": image, "split": "test", "scenic_human": score}
                    for image, score in zip(images, [4.0, 6.0])
                ],
            )
        )
    return {
        "dataset_path": expanded,
        "control_dataset_path": control,
        "candidate_checkpoint": candidate,
        "baseline_checkpoint": baseline,
        "expanded_benchmark_csv": benchmarks[0],
        "control_benchmark_csv": benchmarks[1],
        "route_qa_json": create_route_qa_json(tmp_path / "qa.json"),
        "thresholds": get_default_thresholds(),
        "output_path": tmp_path / "decision.json",
    }


@pytest.mark.parametrize(
    "field,value",
    [
        ("min_expanded_corr", "nan"),
        ("min_control_corr", 1.1),
        ("max_expanded_mse", float("inf")),
        ("max_mean_drift", "-1"),
        ("max_saturation_ratio", 1.1),
        ("min_unique_ratio", -0.1),
        ("min_supported_slice_samples", 0),
        ("min_supported_slice_samples", 1.5),
        ("min_supported_slice_samples", True),
    ],
)
def test_stage_two_rejects_invalid_policy(
    tmp_path: Path, field: str, value: typing.Any
) -> None:
    inputs = _stage_two_inputs(tmp_path)
    inputs["thresholds"][field] = value
    with pytest.raises(ValueError, match="Threshold"):
        evaluate_stage_two(**inputs)


@pytest.mark.parametrize("value", [None, False, "true", 1])
def test_stage_two_requires_explicit_per_route_success(
    tmp_path: Path, value: typing.Any
) -> None:
    inputs = _stage_two_inputs(tmp_path)
    qa_path = inputs["route_qa_json"]
    qa = json.loads(qa_path.read_text())
    if value is None:
        del qa["routes"][0]["invariants_pass"]
    else:
        qa["routes"][0]["invariants_pass"] = value
    qa_path.write_text(json.dumps(qa))
    assert evaluate_stage_two(**inputs)["gates"]["route_evidence_pass"] is False


@pytest.mark.parametrize(
    "field,value",
    [
        ("dataset_sha256", None),
        ("dataset_sha256", "0" * 64),
        ("split_sha256", None),
        ("split_sha256", "invalid"),
    ],
)
def test_stage_two_cannot_certify_unbound_training_provenance(
    tmp_path: Path,
    field: str,
    value: typing.Any,
) -> None:
    inputs = _stage_two_inputs(tmp_path)
    checkpoint = inputs["candidate_checkpoint"]
    payload = torch.load(checkpoint, weights_only=False)
    payload[field] = value
    torch.save(payload, checkpoint)
    inputs["route_qa_json"] = create_route_qa_json(tmp_path / "qa.json")
    result = evaluate_stage_two(**inputs)
    assert result["gates"]["integrity_pass"] is False
    assert result["all_gates_pass"] is False


def test_stage_two_records_benchmarks_and_resolved_policy(tmp_path: Path) -> None:
    inputs = _stage_two_inputs(tmp_path)
    inputs["thresholds"] = {}
    result = evaluate_stage_two(**inputs)
    assert result["expanded_human_benchmark"]["sha256"] == _sha(
        inputs["expanded_benchmark_csv"]
    )
    assert result["control_benchmark"]["sha256"] == _sha(
        inputs["control_benchmark_csv"]
    )
    assert result["thresholds_evaluated"]["min_supported_slice_samples"] == 5
    assert result["thresholds_evaluated"]["max_saturation_ratio"] == 0.20
    assert result["gates"]["integrity_pass"] is True


@pytest.mark.parametrize("state", ["paused", "failed"])
def test_baseline_rejects_incomplete_modern_checkpoint(
    tmp_path: Path, state: str
) -> None:
    from scenicdriver.scenic_scorer.active_evaluation import load_model_checkpoint

    checkpoint = create_real_checkpoint(tmp_path / "baseline.pt")
    payload = torch.load(checkpoint, weights_only=False)
    payload["checkpoint_state"] = state
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="completed"):
        load_model_checkpoint(checkpoint, is_candidate=False)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 1e100])
def test_activation_rejects_nonfinite_or_overflowing_weights(
    tmp_path: Path, value: float
) -> None:
    from scenicdriver.scenic_scorer.active_evaluation import load_model_checkpoint

    checkpoint = create_real_checkpoint(tmp_path / "candidate.pt")
    payload = torch.load(checkpoint, weights_only=False)
    key = "network.6.bias"
    payload["model_state_dict"][key] = torch.tensor([value], dtype=torch.float64)
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="non-finite"):
        load_model_checkpoint(checkpoint)


def test_inference_rejects_redistributed_feature_widths(tmp_path: Path) -> None:
    from scenicdriver.scenic_scorer.active_evaluation import (
        load_model_checkpoint,
        predict_dataset,
    )

    model = load_model_checkpoint(create_real_checkpoint(tmp_path / "candidate.pt"))
    # Combined width remains 13; a concatenation-only check would silently infer
    # using one terrain feature as a ViT feature.
    with pytest.raises(ValueError):
        predict_dataset(
            model,
            np.ones((2, 9), dtype=np.float32),
            np.ones((2, 1), dtype=np.float32),
            np.ones((2, 3), dtype=np.float32),
        )


@pytest.mark.parametrize(
    "artifact,parser,section",
    [
        ("candidate_checkpoint", "checkpoint", "candidate"),
        ("dataset_path", "dataset", "expanded_dataset"),
        ("expanded_benchmark_csv", "benchmark", "expanded_human_benchmark"),
    ],
)
def test_evaluation_hashes_deserialized_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    artifact: str,
    parser: str,
    section: str,
) -> None:
    inputs = _stage_two_inputs(tmp_path)
    path = inputs[artifact]
    original_sha = _sha(path)
    owner, name = {
        "checkpoint": (torch, "load"),
        "dataset": (np, "load"),
        "benchmark": (csv, "DictReader"),
    }[parser]
    original_parser = getattr(owner, name)
    replaced = False

    def replace_before_deserialization(
        *args: typing.Any, **kwargs: typing.Any
    ) -> typing.Any:
        nonlocal replaced
        if not replaced:
            path.write_bytes(b"replaced after snapshot read")
            replaced = True
        return original_parser(*args, **kwargs)

    monkeypatch.setattr(owner, name, replace_before_deserialization)
    result = evaluate_stage_two(**inputs)
    assert result[section]["sha256"] == original_sha
    assert result[section]["sha256"] != _sha(path)
    assert result["gates"]["integrity_pass"] is True


@pytest.mark.parametrize(
    "corruption",
    [
        "missing_summary",
        "stale_summary",
        "tampered_split",
        "wrong_membership",
        "missing_artifact_hash",
    ],
)
def test_holdout_integrity_requires_verified_run_split(
    tmp_path: Path, corruption: str
) -> None:
    inputs = _stage_two_inputs(tmp_path)
    summary_path = tmp_path / "training_summary.json"
    split_path = tmp_path / "geographic_splits.csv"
    checkpoint = inputs["candidate_checkpoint"]
    if corruption == "missing_summary":
        summary_path.unlink()
    elif corruption == "stale_summary":
        summary = json.loads(summary_path.read_text())
        summary["candidate_checkpoint_sha256"] = "0" * 64
        summary_path.write_text(json.dumps(summary))
    elif corruption == "tampered_split":
        split_path.write_text(
            split_path.read_text().replace("e1.jpg,test", "e1.jpg,train")
        )
    elif corruption == "missing_artifact_hash":
        payload = torch.load(checkpoint, weights_only=False)
        del payload["split_artifact_sha256"]
        torch.save(payload, checkpoint)
    else:
        # Even a self-consistent checkpoint/summary hash cannot certify a split
        # which trained on a prepared holdout identity.
        split_path.write_text(
            split_path.read_text().replace("e1.jpg,test", "e1.jpg,train")
        )
        payload = torch.load(checkpoint, weights_only=False)
        payload["split_sha256"] = payload["split_artifact_sha256"] = _sha(split_path)
        torch.save(payload, checkpoint)
        summary = json.loads(summary_path.read_text())
        summary["split_sha256"] = _sha(split_path)
        summary["candidate_checkpoint_sha256"] = _sha(checkpoint)
        summary_path.write_text(json.dumps(summary))
    result = evaluate_stage_two(**inputs)
    assert result["gates"]["integrity_pass"] is False
    assert result["all_gates_pass"] is False
    assert (
        "Holdout integrity uncertified"
        in result["candidate"]["training_provenance"]["validation"]["reason"]
    )
