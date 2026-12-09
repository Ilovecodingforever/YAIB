"""Synthetic tests for the strict paired-evaluation comparison utility."""

import importlib.util
import json
from pathlib import Path

import polars as pl


SCRIPT = Path(__file__).parents[1] / "scripts" / "evaluate_results" / "compare_paired_metrics.py"
SPEC = importlib.util.spec_from_file_location("compare_paired_metrics", SCRIPT)
COMPARE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(COMPARE)


def write_run(root: Path, *, metrics=None, partitions=None) -> None:
    metrics = metrics or {"AUC": 0.8, "PR": 0.4, "loss": 0.2}
    partitions = partitions or {"train": [0, 1], "val": [2], "test": [3, 4]}
    for repetition in range(5):
        for fold in range(5):
            fold_dir = root / f"repetition_{repetition}" / f"fold_{fold}"
            fold_dir.mkdir(parents=True)
            (fold_dir / "test_metrics.json").write_text(json.dumps(metrics))
            rows = [
                {"seed": 123, "repetition": repetition, "fold": fold, "split": split, "stay_id": stay_id}
                for split, stay_ids in partitions.items()
                for stay_id in stay_ids
            ]
            pl.DataFrame(rows).write_parquet(fold_dir / "split_manifest.parquet")


def test_identical_runs_and_tolerated_differences_pass(tmp_path, capsys):
    reference = tmp_path / "reference"
    candidate = tmp_path / "candidate"
    write_run(reference)
    write_run(candidate, metrics={"AUC": 0.8000001, "PR": 0.4, "loss": 0.2})

    assert COMPARE.main([str(reference), str(candidate)]) == 0
    report = capsys.readouterr().out
    assert "PASS" in report
    assert "AUC=9.99999999474e-08" in report


def test_metric_difference_reports_maximum_and_fails_outside_tolerance(tmp_path, capsys):
    reference = tmp_path / "reference"
    candidate = tmp_path / "candidate"
    write_run(reference)
    write_run(candidate, metrics={"AUC": 0.81, "PR": 0.4, "loss": 0.2})

    assert COMPARE.main([str(reference), str(candidate), "--atol", "1e-8", "--rtol", "0"]) == 1
    report = capsys.readouterr().err
    assert "repetition_0/fold_0" in report
    assert "metric AUC" in report
    assert "AUC=0.01" in report


def test_missing_nonfinite_and_missing_fold_metrics_fail(tmp_path, capsys):
    reference = tmp_path / "reference"
    candidate = tmp_path / "candidate"
    write_run(reference)
    write_run(candidate)
    (candidate / "repetition_0" / "fold_0" / "test_metrics.json").write_text(json.dumps({"AUC": 0.8, "PR": 0.4}))
    (candidate / "repetition_0" / "fold_1" / "test_metrics.json").write_text(
        json.dumps({"AUC": float("nan"), "PR": 0.4, "loss": 0.2})
    )
    (candidate / "repetition_0" / "fold_2" / "test_metrics.json").unlink()

    assert COMPARE.main([str(reference), str(candidate)]) == 1
    report = capsys.readouterr().err
    assert "missing required metric 'loss'" in report
    assert "finite and numeric" in report
    assert "missing metrics file" in report


def test_full_partition_and_duplicate_validation_fail(tmp_path, capsys):
    reference = tmp_path / "reference"
    candidate = tmp_path / "candidate"
    write_run(reference)
    write_run(candidate, partitions={"train": [0], "val": [1, 2], "test": [3, 4]})
    manifest = candidate / "repetition_0" / "fold_1" / "split_manifest.parquet"
    frame = pl.read_parquet(manifest)
    pl.concat([frame, frame.filter(pl.col("stay_id") == 0).with_columns(pl.lit("val").alias("split"))]).write_parquet(
        manifest
    )

    assert COMPARE.main([str(reference), str(candidate)]) == 1
    report = capsys.readouterr().err
    assert "patient assignments differ" in report or "multiple partitions" in report
