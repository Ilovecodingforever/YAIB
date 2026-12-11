"""Synthetic checks for paired checkpoint selection, splits, and resume safety."""

import json
from pathlib import Path
from statistics import mean, pstdev
import subprocess
import shutil

import gin
import polars as pl
import pytest

import icu_benchmarks.run as run_module
import icu_benchmarks.cross_validation as cross_validation
import icu_benchmarks.run_utils as run_utils
from icu_benchmarks.constants import RunMode
from icu_benchmarks.data.constants import DataSegment
from icu_benchmarks.data.preprocessor import PolarsClassificationPreprocessor
from icu_benchmarks.data.split_process_data import make_single_split_polars
from icu_benchmarks.paired_inference import (
    PAIRED_FOLDS,
    PAIRED_REPETITIONS,
    fold_result_is_valid,
    mark_paired_complete,
    paired_result_count,
    paired_output_status,
    prepare_paired_run,
    repair_gpu_shadowed_target_metadata,
    validate_alignment,
    validate_cross_hospital_metadata,
    validate_manifest_reconstruction,
    validate_mixed_source_manifests,
    validate_mixed_target_frequency_views,
    materialize_source_split_manifests,
    validate_completed_paired_run,
    validate_source_run,
)
from icu_benchmarks.run_utils import parse_args


VARS = {"GROUP": "stay_id", "LABEL": "label"}


@pytest.fixture(autouse=True)
def clean_gin():
    gin.clear_config()
    yield
    gin.clear_config()


def write_aggregate_files(output: Path) -> None:
    aggregated = {}
    scores = {"AUC": [], "PR": []}
    for repetition in range(PAIRED_REPETITIONS):
        aggregated[f"repetition_{repetition}"] = {}
        for fold in range(PAIRED_FOLDS):
            fold_dir = output / f"repetition_{repetition}" / f"fold_{fold}"
            metrics = json.loads((fold_dir / "test_metrics.json").read_text())
            aggregated[f"repetition_{repetition}"][f"fold_{fold}"] = metrics
            for metric in scores:
                scores[metric].append(metrics[metric])
    accumulated = {
        "avg": {metric: mean(values) for metric, values in scores.items()},
        "std": {metric: pstdev(values) / (len(values) ** 0.5) for metric, values in scores.items()},
    }
    (output / "aggregated_test_metrics.json").write_text(json.dumps(aggregated))
    (output / "accumulated_test_metrics.json").write_text(json.dumps(accumulated))


def source_run(tmp_path: Path, config: str = "model = 'same'\n") -> Path:
    root = tmp_path / "source-run"
    for repetition in range(PAIRED_REPETITIONS):
        for fold in range(PAIRED_FOLDS):
            fold_dir = root / f"repetition_{repetition}" / f"fold_{fold}"
            fold_dir.mkdir(parents=True)
            (fold_dir / "train_config.gin").write_text(config)
            (fold_dir / "model.joblib").write_text("checkpoint")
            (fold_dir / "test_metrics.json").write_text(json.dumps({"AUC": 0.5, "PR": 0.2}))
    return root


def mixed_source_run(tmp_path: Path, seed: int = 17) -> Path:
    config = (
        "execute_repeated_cv.train_frequency_dirs = "
        f"{{'1h': '{tmp_path / 'hirid'}', '5min': '{tmp_path / 'hirid_5min'}'}}\n"
        "execute_repeated_cv.test_frequency = '15min'\n"
        f"execute_repeated_cv.test_frequency_dir = '{tmp_path / 'hirid_15min'}'\n"
    )
    root = source_run(tmp_path, config)
    for repetition in range(PAIRED_REPETITIONS):
        for fold in range(PAIRED_FOLDS):
            split = make_single_split_polars(
                {DataSegment.outcome: outcomes()}, VARS, 5, repetition, 5, fold, seed=seed
            )
            rows = []
            for split_name in ("train", "val", "test"):
                rows.extend(
                    {
                        "seed": seed,
                        "repetition": repetition,
                        "fold": fold,
                        "split": split_name,
                        "stay_id": stay_id,
                    }
                    for stay_id in split[split_name][DataSegment.outcome]["stay_id"].to_list()
                )
            pl.DataFrame(rows).write_parquet(
                root / f"repetition_{repetition}" / f"fold_{fold}" / "split_manifest.parquet"
            )
    return root


def outcomes(ids=range(20)) -> pl.DataFrame:
    ids = list(ids)
    return pl.DataFrame({"stay_id": ids, "label": [value % 2 for value in ids]})


def test_all_25_source_checkpoints_are_indexed_and_missing_is_rejected(tmp_path):
    root = source_run(tmp_path)
    source, checkpoints = validate_source_run(root / "repetition_0" / "fold_0")
    assert source == root
    assert len(checkpoints) == 25
    assert checkpoints[(4, 4)] == root / "repetition_4" / "fold_4" / "model.joblib"

    (root / "repetition_3" / "fold_2" / "model.joblib").unlink()
    with pytest.raises(ValueError, match="No usable model checkpoint"):
        validate_source_run(root / "repetition_0" / "fold_0")


def test_incompatible_source_configuration_is_rejected(tmp_path):
    root = source_run(tmp_path)
    (root / "repetition_2" / "fold_1" / "train_config.gin").write_text("model = 'different'\n")
    with pytest.raises(ValueError, match="Incompatible source fold configuration"):
        validate_source_run(root / "repetition_0" / "fold_0")


def test_source_run_requires_final_test_metrics(tmp_path):
    root = source_run(tmp_path)
    (root / "repetition_1" / "fold_3" / "test_metrics.json").unlink()
    with pytest.raises(ValueError, match="Missing or invalid source test metrics"):
        validate_source_run(root / "repetition_0" / "fold_0")


def test_mixed_source_root_discovers_folds_and_validates_manifests(tmp_path):
    root = mixed_source_run(tmp_path)
    source, checkpoints = validate_source_run(root)
    assert source == root
    assert len(checkpoints) == 25
    assert checkpoints[(4, 4)] == root / "repetition_4" / "fold_4" / "model.joblib"
    assert validate_mixed_source_manifests(root / "repetition_0" / "fold_0") == {17}


def test_historical_single_source_manifests_are_reconstructed_in_output(tmp_path):
    root = source_run(tmp_path)
    source_data = tmp_path / "source-data"
    source_data.mkdir()
    outcomes().write_parquet(source_data / "outc.parquet")
    output = tmp_path / "evaluation"

    manifest_dir, mode, seed = materialize_source_split_manifests(
        root,
        output,
        source_data,
        seed=17,
        file_names={DataSegment.outcome: "outc.parquet"},
        vars=VARS,
    )
    assert mode == "reconstructed"
    assert seed == 17
    assert manifest_dir == output / "reconstructed_source_splits"
    assert len(list(manifest_dir.glob("repetition_*/fold_*/split_manifest.parquet"))) == 25
    saved = pl.read_parquet(manifest_dir / "repetition_0/fold_0/split_manifest.parquet")
    expected = make_single_split_polars({DataSegment.outcome: outcomes()}, VARS, 5, 0, 5, 0, seed=17)
    assert {
        (row["split"], row["stay_id"])
        for row in saved.to_dicts()
    } == {
        (split, stay_id)
        for split in ("train", "val", "test")
        for stay_id in expected[split][DataSegment.outcome]["stay_id"].to_list()
    }


def test_historical_source_only_output_aggregates_finalizes_and_resumes(tmp_path):
    source = source_run(tmp_path)
    source_data = tmp_path / "source-data"
    source_data.mkdir()
    outcomes().write_parquet(source_data / "outc.parquet")
    output = tmp_path / "evaluation"
    manifest_dir, mode, seed = materialize_source_split_manifests(
        source,
        output,
        source_data,
        seed=17,
        file_names={DataSegment.outcome: "outc.parquet"},
        vars=VARS,
    )
    checkpoints = validate_source_run(source)[1]
    metadata = prepare_paired_run(
        output,
        source,
        checkpoints,
        "hirid",
        "miiv",
        "LSTM",
        1234,
        source_data,
        tmp_path / "target-data",
        source_seed_status=(
            "user-asserted; source manifests reconstructed consistently from the supplied seed and source cohort; "
            "not independently verified"
        ),
        manifest_based=True,
        source_only_paired_eval=True,
        target_split_seed=19,
        target_frequency_view_fingerprint="a" * 64,
        source_preprocessing_input_fingerprint="b" * 64,
        source_manifest_dir=manifest_dir,
        source_manifest_mode=mode,
    )
    assert "user-asserted" in metadata["source_seed_status"]
    assert "not independently verified" in metadata["source_seed_status"]

    target_outcome = outcomes(range(100, 120))
    metric_paths = []
    for repetition in range(PAIRED_REPETITIONS):
        for fold in range(PAIRED_FOLDS):
            target_split = make_single_split_polars(
                {DataSegment.outcome: target_outcome},
                VARS,
                5,
                repetition,
                5,
                fold,
                seed=19,
            )
            fold_dir = output / f"repetition_{repetition}" / f"fold_{fold}"
            fold_dir.mkdir(parents=True)
            metric_paths.append(fold_dir / "test_metrics.json")
            (fold_dir / "test_metrics.json").write_text(
                json.dumps({"AUC": 0.5 + repetition / 100, "PR": 0.2 + fold / 100})
            )
            pl.DataFrame(
                [
                    {
                        "seed": 19,
                        "repetition": repetition,
                        "fold": fold,
                        "split": split_name,
                        "stay_id": stay_id,
                    }
                    for split_name in ("train", "val", "test")
                    for stay_id in target_split[split_name][DataSegment.outcome]["stay_id"].to_list()
                ]
            ).write_parquet(fold_dir / "split_manifest.parquet")

    # An interrupted run may already contain valid folds; reconstruction and
    # provenance must remain resumable without replacing those results.
    partial_folds = metric_paths[:10]
    for path in metric_paths[10:]:
        path.unlink()
    preserved = {path: path.read_bytes() for path in partial_folds}
    resumed = prepare_paired_run(
        output,
        source,
        checkpoints,
        "hirid",
        "miiv",
        "LSTM",
        1234,
        source_data,
        tmp_path / "target-data",
        source_seed_status=(
            "user-asserted; source manifests reconstructed consistently from the supplied seed and source cohort; "
            "not independently verified"
        ),
        manifest_based=True,
        source_only_paired_eval=True,
        target_split_seed=19,
        target_frequency_view_fingerprint="a" * 64,
        source_preprocessing_input_fingerprint="b" * 64,
        source_manifest_dir=manifest_dir,
        source_manifest_mode=mode,
    )
    assert resumed["status"] == "in_progress"
    assert {path: path.read_bytes() for path in partial_folds} == preserved

    for path in metric_paths[10:]:
        path.write_text(json.dumps({"AUC": 0.7, "PR": 0.3}))
    run_utils.aggregate_results(output)
    validate_completed_paired_run(output, require_aggregates=True)
    metadata = run_module.finalize_cross_hospital_metadata(
        output,
        target_split_seed=19,
        source_only=True,
    )
    mark_paired_complete(output)
    completed = json.loads((output / "paired_eval_metadata.json").read_text())
    assert metadata["source_manifest_mode"] == "reconstructed"
    assert completed["status"] == "complete"
    assert completed["completed_fold_count"] == 25
    assert len(completed["target_split_manifests"]) == 25

    manifest = manifest_dir / "repetition_0" / "fold_0" / "split_manifest.parquet"
    manifest.write_bytes(manifest.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="source manifest changed"):
        validate_completed_paired_run(output, require_aggregates=True)


def test_mixed_source_manifest_seed_and_location_metadata_are_validated(tmp_path):
    root = mixed_source_run(tmp_path)
    manifest = root / "repetition_2" / "fold_3" / "split_manifest.parquet"
    manifest_df = pl.read_parquet(manifest).with_columns(pl.lit(18).alias("seed"))
    manifest_df.write_parquet(manifest)
    assert validate_mixed_source_manifests(root) == {17, 18}

    root = mixed_source_run(tmp_path / "location")
    manifest = root / "repetition_2" / "fold_3" / "split_manifest.parquet"
    manifest_df = pl.read_parquet(manifest).with_columns(pl.lit(1).alias("fold"))
    manifest_df.write_parquet(manifest)
    with pytest.raises(ValueError, match="does not match its path"):
        validate_mixed_source_manifests(root)

    root = mixed_source_run(tmp_path / "missing")
    (root / "repetition_4" / "fold_4" / "split_manifest.parquet").unlink()
    with pytest.raises(ValueError, match="Missing source split manifest"):
        validate_mixed_source_manifests(root)


def test_mixed_paired_cli_only_requires_target_frequency_directory(tmp_path):
    root = mixed_source_run(tmp_path)
    target = tmp_path / "hirid_15min"
    target.mkdir()
    args = parse_args(
        [
            "evaluate",
            "-d",
            str(target),
            "-n",
            "hirid_15min",
            "-t",
            "BinaryClassification",
            "-m",
            "LSTM",
            "--source-dir",
            str(root),
            "--paired-fold-eval",
            "--test-frequency-dir",
            f"15min={target}",
        ]
    )
    assert args.paired_fold_eval
    assert args.train_frequency_dirs is None
    assert args.test_frequency == "15min"
    assert args.paired_source_seed is None
    assert args.paired_source_data_dir is None


def test_mixed_paired_binding_recovers_source_assignments_without_using_seed(tmp_path):
    root = mixed_source_run(tmp_path)
    target = tmp_path / "hirid_15min"
    target.mkdir()
    gin.parse_config_file(root / "repetition_0" / "fold_0" / "train_config.gin")
    args = type(
        "Args",
        (),
        {
            "train_frequency_dirs": None,
            "test_frequency": "15min",
            "test_frequency_dir": target,
            "source_dir": root,
            "seed": 1234,
            "seed_explicit": False,
            "paired_source_seed": None,
            "source_name": None,
        },
    )()
    assert run_module._bind_mixed_frequency_assignments(args, source_config_loaded=True, paired_fold_eval=True)
    assert args.seed == 1234
    assert args.source_name == "hirid"


def test_cli_parses_cross_hospital_mixed_evaluation(tmp_path):
    target = {frequency: tmp_path / frequency for frequency in ("1h", "5min", "15min")}
    for path in target.values():
        path.mkdir()
    args = parse_args(
        [
            "-d",
            str(target["1h"]),
            "-t",
            "BinaryClassification",
            "-n",
            "miiv",
            "-sn",
            "hirid_mixed_1h_5min",
            "--source-dir",
            str(tmp_path / "source"),
            "--eval",
            "--paired-fold-eval",
            "--cross-hospital-mixed-eval",
            "--target-train-frequency-dirs",
            f"1h={target['1h']}",
            f"5min={target['5min']}",
            "--test-frequency-dir",
            f"15min={target['15min']}",
        ]
    )
    assert args.cross_hospital_mixed_eval is True
    assert set(args.target_train_frequency_dirs) == {"1h", "5min"}
    with pytest.raises(SystemExit):
        parse_args(
            [
                "-d",
                str(target["1h"]),
                "-t",
                "BinaryClassification",
                "--eval",
                "--paired-fold-eval",
                "--cross-hospital-mixed-eval",
                "--test-frequency-dir",
                f"15min={target['15min']}",
            ]
        )


def test_cross_hospital_target_views_use_independent_cohort_fingerprint(tmp_path):
    target = {frequency: tmp_path / frequency for frequency in ("1h", "5min", "15min")}
    target_ids = list(range(100, 120))
    for path in target.values():
        path.mkdir()
        pl.DataFrame({"stay_id": target_ids, "label": [stay_id % 2 for stay_id in target_ids]}).write_parquet(
            path / "outc.parquet"
        )
    fingerprint = validate_mixed_target_frequency_views(
        {"1h": target["1h"], "5min": target["5min"]},
        "15min",
        target["15min"],
        {"OUTCOME": "outc.parquet"},
        VARS,
    )
    assert len(fingerprint) == 64
    pl.DataFrame({"stay_id": target_ids, "label": [1 - stay_id % 2 for stay_id in target_ids]}).write_parquet(
        target["15min"] / "outc.parquet"
    )
    with pytest.raises(ValueError, match="different stay IDs or labels"):
        validate_mixed_target_frequency_views(
            {"1h": target["1h"], "5min": target["5min"]},
            "15min",
            target["15min"],
            {"OUTCOME": "outc.parquet"},
            VARS,
        )


def test_cross_hospital_metadata_records_and_validates_target_manifests(tmp_path):
    source = mixed_source_run(tmp_path / "source")
    checkpoints = validate_source_run(source)[1]
    target_dirs = {frequency: tmp_path / "target" / frequency for frequency in ("1h", "5min", "15min")}
    for path in target_dirs.values():
        path.mkdir(parents=True)
        pl.DataFrame({"stay_id": range(100, 120), "label": [value % 2 for value in range(100, 120)]}).write_parquet(
            path / "outc.parquet"
        )
    fingerprint = validate_mixed_target_frequency_views(
        {"1h": target_dirs["1h"], "5min": target_dirs["5min"]},
        "15min",
        target_dirs["15min"],
        {"OUTCOME": "outc.parquet"},
        VARS,
    )
    output = tmp_path / "cross-output"
    metadata = prepare_paired_run(
        output,
        source,
        checkpoints,
        "hirid_mixed_1h_5min",
        "miiv_15min",
        "LSTM",
        1234,
        tmp_path / "source" / "hirid",
        target_dirs["15min"],
        source_seed_status="manifest_based; recovered source seed used for target-hospital splits",
        train_frequency_dirs={"1h": tmp_path / "source" / "hirid", "5min": tmp_path / "source" / "hirid_5min"},
        target_frequency="15min",
        manifest_based=True,
        cross_hospital_mixed_eval=True,
        target_train_frequency_dirs={"1h": target_dirs["1h"], "5min": target_dirs["5min"]},
        target_split_seed=17,
        target_frequency_view_fingerprint=fingerprint,
    )
    assert metadata["evaluation_protocol"] == "cross_hospital_mixed"
    for repetition in range(PAIRED_REPETITIONS):
        for fold in range(PAIRED_FOLDS):
            split = make_single_split_polars(
                {DataSegment.outcome: outcomes(range(100, 120))}, VARS, 5, repetition, 5, fold, seed=17
            )
            rows = [
                {"seed": 17, "repetition": repetition, "fold": fold, "split": split_name, "stay_id": stay_id}
                for split_name in ("train", "val", "test")
                for stay_id in split[split_name][DataSegment.outcome]["stay_id"].to_list()
            ]
            manifest_path = output / f"repetition_{repetition}" / f"fold_{fold}" / "split_manifest.parquet"
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            pl.DataFrame(rows).write_parquet(manifest_path)
    finalize = run_module.finalize_cross_hospital_metadata
    finalize(output, target_split_seed=17)
    validate_cross_hospital_metadata(
        output,
        target_split_seed=17,
        target_frequency_view_fingerprint=fingerprint,
    )
    manifest_path = output / "repetition_0" / "fold_0" / "split_manifest.parquet"
    manifest_path.write_bytes(manifest_path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="manifest changed"):
        validate_cross_hospital_metadata(
            output,
            target_split_seed=17,
            target_frequency_view_fingerprint=fingerprint,
        )
def test_mixed_paired_cv_routes_all_folds_and_uses_recovered_seed(tmp_path, monkeypatch):
    root = mixed_source_run(tmp_path)
    target = tmp_path / "hirid_15min"
    target.mkdir()
    output = tmp_path / "paired-output"
    preprocess_calls = []
    train_calls = []

    gin.bind_parameter("preprocess.file_names", {DataSegment.outcome: "outc.parquet"})
    gin.bind_parameter("preprocess.preprocessor", PolarsClassificationPreprocessor)
    gin.bind_parameter("preprocess.use_static", False)
    gin.bind_parameter("preprocess.vars", VARS)

    def fake_preprocess(*args, **kwargs):
        preprocess_calls.append(kwargs)
        source_manifest = (
            root
            / f"repetition_{kwargs['repetition_index']}"
            / f"fold_{kwargs['fold_index']}"
            / "split_manifest.parquet"
        )
        shutil.copyfile(source_manifest, kwargs["split_manifest_path"])
        return object()

    def fake_train(data, log_dir, source_dir, **kwargs):
        train_calls.append(Path(source_dir))
        (log_dir / "test_metrics.json").write_text(json.dumps({"AUC": 0.5, "PR": 0.2}))
        return 0.0

    monkeypatch.setattr(cross_validation, "preprocess_mixed_frequency_data", fake_preprocess)
    monkeypatch.setattr(cross_validation, "train_common", fake_train)
    monkeypatch.setattr(cross_validation, "aggregate_results", lambda *args, **kwargs: None)
    monkeypatch.setattr(cross_validation, "validate_manifest_data_paths", lambda *args, **kwargs: None)
    cross_validation.execute_repeated_cv(
        target,
        output,
        seed=1234,
        eval_only=True,
        load_weights=True,
        source_dir=root,
        mode=RunMode.classification,
        cpu=True,
        paired_fold_eval=True,
        train_frequency_dirs={"1h": tmp_path / "hirid", "5min": tmp_path / "hirid_5min"},
        test_frequency="15min",
        test_frequency_dir=target,
    )
    assert {call["seed"] for call in preprocess_calls} == {1234}
    assert train_calls[0] == root / "repetition_0" / "fold_0"
    assert train_calls[-1] == root / "repetition_4" / "fold_4"
    assert all(call["test_frequency_dir"] == target for call in preprocess_calls)


def test_cross_hospital_mixed_cv_uses_target_seed_without_source_manifest(tmp_path, monkeypatch):
    root = mixed_source_run(tmp_path)
    for path in (tmp_path / "hirid", tmp_path / "hirid_5min"):
        path.mkdir()
        outcomes().write_parquet(path / "outc.parquet")
    target_train = {"1h": tmp_path / "miiv", "5min": tmp_path / "miiv_5min"}
    target_test = tmp_path / "miiv_15min"
    output = tmp_path / "paired-output"
    target_outcomes = outcomes(range(100, 120))
    preprocess_calls = []
    train_calls = []

    gin.bind_parameter("preprocess.file_names", {DataSegment.outcome: "outc.parquet"})
    gin.bind_parameter("preprocess.preprocessor", PolarsClassificationPreprocessor)
    gin.bind_parameter("preprocess.use_static", False)
    gin.bind_parameter("preprocess.vars", VARS)

    def fake_preprocess(*args, **kwargs):
        preprocess_calls.append((args, kwargs))
        split = make_single_split_polars(
            {DataSegment.outcome: target_outcomes},
            VARS,
            5,
            kwargs["repetition_index"],
            5,
            kwargs["fold_index"],
            seed=kwargs["seed"],
        )
        rows = []
        for split_name in ("train", "val", "test"):
            rows.extend(
                {
                    "seed": kwargs["seed"],
                    "repetition": kwargs["repetition_index"],
                    "fold": kwargs["fold_index"],
                    "split": split_name,
                    "stay_id": stay_id,
                }
                for stay_id in split[split_name][DataSegment.outcome]["stay_id"].to_list()
            )
        Path(kwargs["split_manifest_path"]).parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(rows).write_parquet(kwargs["split_manifest_path"])
        return object()

    def fake_train(data, log_dir, source_dir, **kwargs):
        train_calls.append(Path(source_dir))
        (log_dir / "test_metrics.json").write_text(json.dumps({"AUC": 0.5, "PR": 0.2}))
        return 0.0

    monkeypatch.setattr(cross_validation, "preprocess_mixed_frequency_data", fake_preprocess)
    monkeypatch.setattr(cross_validation, "train_common", fake_train)
    monkeypatch.setattr(cross_validation, "aggregate_results", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        cross_validation,
        "validate_manifest_data_paths",
        lambda *args, **kwargs: pytest.fail("cross-hospital evaluation must not validate source IDs against target IDs"),
    )
    cross_validation.execute_repeated_cv(
        target_test,
        output,
        seed=1234,
        eval_only=True,
        load_weights=True,
        source_dir=root,
        mode=RunMode.classification,
        cpu=True,
        paired_fold_eval=True,
        cross_hospital_mixed_eval=True,
        target_split_seed=17,
        train_frequency_dirs=target_train,
        test_frequency="15min",
        test_frequency_dir=target_test,
    )
    assert len(preprocess_calls) == 50
    assert len(train_calls) == 25
    assert {kwargs["seed"] for _, kwargs in preprocess_calls} == {17}
    assert all(args[0] != target_train for args, _ in preprocess_calls[::2])
    assert all(args[0] == target_train for args, _ in preprocess_calls[1::2])
    assert all(kwargs["source_split_manifest_path"] for _, kwargs in preprocess_calls[::2])
    assert all(kwargs["source_split_manifest_path"] is None for _, kwargs in preprocess_calls[1::2])
    assert all(kwargs["test_frequency_dir"] == target_test for _, kwargs in preprocess_calls[1::2])
    assert train_calls[0] == root / "repetition_0" / "fold_0"


def test_manifest_provenance_prevents_resume_after_source_manifest_change(tmp_path):
    root = mixed_source_run(tmp_path)
    source, checkpoints = validate_source_run(root)
    output = tmp_path / "paired-output"
    metadata = prepare_paired_run(
        output,
        source,
        checkpoints,
        "hirid",
        "hirid_15min",
        "LSTM",
        1234,
        tmp_path / "hirid",
        tmp_path / "hirid_15min",
        source_seed_status="manifest_based; seed not used for patient membership",
        train_frequency_dirs={"1h": tmp_path / "hirid", "5min": tmp_path / "hirid_5min"},
        target_frequency="15min",
        manifest_based=True,
    )
    assert metadata["split_protocol"] == "manifest_based"
    assert len(metadata["source_manifests"]) == 25
    manifest = root / "repetition_0" / "fold_0" / "split_manifest.parquet"
    changed = pl.read_parquet(manifest).with_columns(pl.lit(999).alias("seed"))
    changed.write_parquet(manifest)
    with pytest.raises(ValueError, match="metadata does not match"):
        prepare_paired_run(
            output,
            source,
            checkpoints,
            "hirid",
            "hirid_15min",
            "LSTM",
            1234,
            tmp_path / "hirid",
            tmp_path / "hirid_15min",
            source_seed_status="manifest_based; seed not used for patient membership",
            train_frequency_dirs={"1h": tmp_path / "hirid", "5min": tmp_path / "hirid_5min"},
            target_frequency="15min",
            manifest_based=True,
        )


def test_corrupt_or_nonfinite_fold_metrics_are_not_valid(tmp_path):
    fold_dir = tmp_path / "fold"
    fold_dir.mkdir()
    metrics = fold_dir / "test_metrics.json"
    metrics.write_text(json.dumps({"AUC": "not-a-number", "PR": 0.2}))
    assert not fold_result_is_valid(fold_dir)
    metrics.write_text(json.dumps({"AUC": float("nan"), "PR": 0.2}))
    assert not fold_result_is_valid(fold_dir)


def test_target_outer_test_partition_is_reused_by_all_inner_folds():
    fold_splits = [
        make_single_split_polars({DataSegment.outcome: outcomes()}, VARS, 5, 0, 5, fold, seed=7)
        for fold in range(5)
    ]
    test_ids = [set(split["test"][DataSegment.outcome]["stay_id"].to_list()) for split in fold_splits]
    assert all(ids == test_ids[0] for ids in test_ids)

    repetitions = [
        set(
            make_single_split_polars({DataSegment.outcome: outcomes()}, VARS, 5, repetition, 5, 0, seed=7)[
                "test"
            ][DataSegment.outcome]["stay_id"].to_list()
        )
        for repetition in range(5)
    ]
    assert len({tuple(sorted(ids)) for ids in repetitions}) == 5


def test_alignment_rejects_different_within_hospital_labels(tmp_path):
    source_dir = tmp_path / "hirid"
    target_dir = tmp_path / "hirid_15min"
    source_dir.mkdir()
    target_dir.mkdir()
    outcomes().write_parquet(source_dir / "outc.parquet")
    outcomes().write_parquet(target_dir / "outc.parquet")
    validate_alignment(source_dir, target_dir, "hirid", "hirid_15min", 7, {"OUTCOME": "outc.parquet"}, VARS)

    changed = outcomes().with_columns(
        pl.when(pl.col("stay_id") == 3).then(0).otherwise(pl.col("label")).alias("label")
    )
    changed.write_parquet(target_dir / "outc.parquet")
    with pytest.raises(ValueError, match="stay IDs/labels differ"):
        validate_alignment(source_dir, target_dir, "hirid", "hirid_15min", 7, {"OUTCOME": "outc.parquet"}, VARS)


def test_paired_output_resume_and_completion_validation(tmp_path):
    source = source_run(tmp_path)
    checkpoints = validate_source_run(source / "repetition_0" / "fold_0")[1]
    output = tmp_path / "paired"
    metadata = prepare_paired_run(
        output,
        source,
        checkpoints,
        "hirid",
        "hirid_15min",
        "LSTM",
        7,
        tmp_path / "hirid",
        tmp_path / "hirid_15min",
    )
    assert metadata["protocol"] == "paired_5x5"
    for index in range(24):
        repetition, fold = divmod(index, 5)
        fold_dir = output / f"repetition_{repetition}" / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        (fold_dir / "test_metrics.json").write_text(json.dumps({"AUC": 0.5, "PR": 0.2}))
    assert paired_result_count(output) == 24
    with pytest.raises(ValueError, match="24/25"):
        validate_completed_paired_run(output)

    fold_dir = output / "repetition_4" / "fold_4"
    fold_dir.mkdir(parents=True, exist_ok=True)
    (fold_dir / "test_metrics.json").write_text(json.dumps({"AUC": 0.5, "PR": 0.2}))
    write_aggregate_files(output)
    validate_completed_paired_run(output)

    resumed = prepare_paired_run(
        output,
        source,
        checkpoints,
        "hirid",
        "hirid_15min",
        "LSTM",
        7,
        tmp_path / "hirid",
        tmp_path / "hirid_15min",
    )
    assert resumed["status"] == "in_progress"


def test_completed_output_requires_matching_seed_mapping_and_aggregates(tmp_path):
    source = source_run(tmp_path)
    checkpoints = validate_source_run(source / "repetition_0" / "fold_0")[1]
    output = tmp_path / "paired"
    prepare_paired_run(
        output,
        source,
        checkpoints,
        "hirid",
        "hirid_15min",
        "LSTM",
        7,
        tmp_path / "hirid",
        tmp_path / "hirid_15min",
    )
    for repetition in range(5):
        for fold in range(5):
            fold_dir = output / f"repetition_{repetition}" / f"fold_{fold}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            (fold_dir / "test_metrics.json").write_text(json.dumps({"AUC": 0.5, "PR": 0.2}))
    write_aggregate_files(output)
    mark_paired_complete(output)
    assert (
        paired_output_status(
            output,
            source,
            checkpoints,
            "hirid",
            "hirid_15min",
            "LSTM",
            7,
            tmp_path / "hirid",
            tmp_path / "hirid_15min",
        )
        == "complete"
    )
    with pytest.raises(ValueError, match="does not match"):
        paired_output_status(
            output,
            source,
            checkpoints,
            "hirid",
            "hirid_15min",
            "LSTM",
            8,
            tmp_path / "hirid",
            tmp_path / "hirid_15min",
        )
    mismatched = dict(checkpoints)
    mismatched[(0, 0)] = tmp_path / "different-checkpoint"
    with pytest.raises(ValueError, match="does not match"):
        paired_output_status(
            output,
            source,
            mismatched,
            "hirid",
            "hirid_15min",
            "LSTM",
            7,
            tmp_path / "hirid",
            tmp_path / "hirid_15min",
        )


def test_aggregate_validation_rejects_missing_and_unexpected_pairs(tmp_path):
    output = tmp_path / "output"
    for repetition in range(PAIRED_REPETITIONS):
        for fold in range(PAIRED_FOLDS):
            fold_dir = output / f"repetition_{repetition}" / f"fold_{fold}"
            fold_dir.mkdir(parents=True)
            (fold_dir / "test_metrics.json").write_text(json.dumps({"AUC": 0.5, "PR": 0.2}))
    write_aggregate_files(output)
    aggregated_path = output / "aggregated_test_metrics.json"
    aggregated = json.loads(aggregated_path.read_text())
    del aggregated["repetition_4"]
    aggregated_path.write_text(json.dumps(aggregated))
    with pytest.raises(ValueError, match="exactly repetitions"):
        validate_completed_paired_run(output)

    write_aggregate_files(output)
    aggregated = json.loads(aggregated_path.read_text())
    del aggregated["repetition_2"]["fold_3"]
    aggregated["repetition_2"]["fold_5"] = {}
    aggregated_path.write_text(json.dumps(aggregated))
    with pytest.raises(ValueError, match="exactly folds"):
        validate_completed_paired_run(output)


@pytest.mark.parametrize("metric", ["AUC", "PR"])
def test_aggregate_validation_rejects_fold_metric_mismatch(tmp_path, metric):
    output = tmp_path / "output"
    for repetition in range(PAIRED_REPETITIONS):
        for fold in range(PAIRED_FOLDS):
            fold_dir = output / f"repetition_{repetition}" / f"fold_{fold}"
            fold_dir.mkdir(parents=True)
            (fold_dir / "test_metrics.json").write_text(json.dumps({"AUC": 0.5, "PR": 0.2}))
    write_aggregate_files(output)
    aggregated_path = output / "aggregated_test_metrics.json"
    aggregated = json.loads(aggregated_path.read_text())
    aggregated["repetition_1"]["fold_2"][metric] += 0.01
    aggregated_path.write_text(json.dumps(aggregated))
    with pytest.raises(ValueError, match=f"Aggregated {metric}"):
        validate_completed_paired_run(output)


@pytest.mark.parametrize("section", ["avg", "std"])
def test_aggregate_validation_rejects_accumulated_mismatch(tmp_path, section):
    output = tmp_path / "output"
    for repetition in range(PAIRED_REPETITIONS):
        for fold in range(PAIRED_FOLDS):
            fold_dir = output / f"repetition_{repetition}" / f"fold_{fold}"
            fold_dir.mkdir(parents=True)
            (fold_dir / "test_metrics.json").write_text(
                json.dumps({"AUC": 0.5 + repetition / 100, "PR": 0.2 + fold / 100})
            )
    write_aggregate_files(output)
    accumulated_path = output / "accumulated_test_metrics.json"
    accumulated = json.loads(accumulated_path.read_text())
    accumulated[section]["AUC"] += 0.01
    accumulated_path.write_text(json.dumps(accumulated))
    with pytest.raises(ValueError, match=f"Accumulated {section}"):
        validate_completed_paired_run(output)


def test_stale_aggregates_are_rebuilt_without_inference(tmp_path, monkeypatch):
    source = source_run(tmp_path)
    checkpoints = validate_source_run(source / "repetition_0" / "fold_0")[1]
    output = tmp_path / "output"
    prepare_paired_run(
        output,
        source,
        checkpoints,
        "hirid",
        "hirid_15min",
        "LSTM",
        7,
        tmp_path / "hirid",
        tmp_path / "hirid_15min",
    )
    for repetition in range(PAIRED_REPETITIONS):
        for fold in range(PAIRED_FOLDS):
            fold_dir = output / f"repetition_{repetition}" / f"fold_{fold}"
            fold_dir.mkdir(parents=True)
            (fold_dir / "test_metrics.json").write_text(json.dumps({"AUC": 0.5, "PR": 0.2}))
    write_aggregate_files(output)
    aggregate_path = output / "aggregated_test_metrics.json"
    aggregate_path.write_text(json.dumps({"repetition_0": {}}))
    assert paired_result_count(output) == 25
    assert (
        paired_output_status(
            output,
            source,
            checkpoints,
            "hirid",
            "hirid_15min",
            "LSTM",
            7,
            tmp_path / "hirid",
            tmp_path / "hirid_15min",
        )
        == "resume"
    )

    calls = []
    monkeypatch.setattr(cross_validation, "preprocess_data", lambda *args, **kwargs: calls.append("preprocess"))
    monkeypatch.setattr(cross_validation, "train_common", lambda *args, **kwargs: calls.append("train"))
    cross_validation.execute_repeated_cv(
        tmp_path / "target",
        output,
        seed=7,
        eval_only=True,
        load_weights=True,
        source_dir=source / "repetition_0" / "fold_0",
        mode=RunMode.classification,
        paired_fold_eval=True,
    )
    # The real workflow reports resume, skips all valid folds, and then calls
    # YAIB's unchanged aggregate_results() to regenerate both files.
    assert calls == []
    original_fold = (output / "repetition_0" / "fold_0" / "test_metrics.json").read_text()
    monkeypatch.setattr(run_utils, "wandb_log", lambda *args, **kwargs: None)
    run_utils.aggregate_results(output)
    validate_completed_paired_run(output)
    assert (output / "repetition_0" / "fold_0" / "test_metrics.json").read_text() == original_fold
    assert not calls


def test_source_seed_provenance_is_explicitly_unverified(tmp_path):
    source = source_run(tmp_path)
    checkpoints = validate_source_run(source / "repetition_0" / "fold_0")[1]
    metadata = prepare_paired_run(
        tmp_path / "output",
        source,
        checkpoints,
        "hirid",
        "hirid_15min",
        "LSTM",
        7,
        tmp_path / "hirid",
        tmp_path / "hirid_15min",
    )
    assert metadata["source_seed_status"] == "explicit_user_supplied; not present in source artifacts"


def test_numeric_target_metadata_is_repaired_only_when_path_is_unambiguous(tmp_path):
    source = source_run(tmp_path)
    target_data = tmp_path / "data" / "hirid"
    target_data.mkdir(parents=True)
    output = tmp_path / "logs_paired_5x5" / "hirid" / "Mortality24" / "LSTM" / "_from_hirid" / "paired_5x5" / "run"
    checkpoints = validate_source_run(source / "repetition_0" / "fold_0")[1]
    metadata = prepare_paired_run(
        output,
        source,
        checkpoints,
        "hirid",
        "hirid",
        "LSTM",
        7,
        tmp_path / "data" / "hirid",
        target_data,
    )
    metadata["target_dataset"] = "0"
    (output / "paired_eval_metadata.json").write_text(json.dumps(metadata))
    sentinel = output / "repetition_0" / "fold_0"
    sentinel.mkdir(parents=True)
    metrics = sentinel / "test_metrics.json"
    metrics.write_text(json.dumps({"AUC": 0.81, "PR": 0.31}))
    assert repair_gpu_shadowed_target_metadata(output)
    assert json.loads((output / "paired_eval_metadata.json").read_text())["target_dataset"] == "hirid"
    assert json.loads(metrics.read_text())["AUC"] == 0.81


def test_run_keeps_target_name_when_cuda_is_available(tmp_path, monkeypatch):
    source_dir = tmp_path / "source" / "2026-01-01" / "repetition_0" / "fold_0"
    target_dir = tmp_path / "target"
    captured = {}

    monkeypatch.setattr(run_module, "setup_logging", lambda *args: None)
    monkeypatch.setattr(run_module, "get_config_files", lambda *args: (["BinaryClassification"], ["LSTM"]))
    monkeypatch.setattr(run_module, "get_mode", lambda: RunMode.classification)
    monkeypatch.setattr(run_module, "load_pretrained_imputation_model", lambda *args: None)
    monkeypatch.setattr(run_module, "update_wandb_config", lambda *args: None)
    monkeypatch.setattr(run_module, "log_full_line", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_module.gin, "parse_config_file", lambda *args: None)
    monkeypatch.setattr(
        run_module.gin,
        "query_parameter",
        lambda key: None if key == "preprocess.split_reference_outcomes_path" else {"GROUP": "stay_id", "LABEL": "label"},
    )
    monkeypatch.setattr(run_module, "resolve_gin_value", lambda value: value)
    monkeypatch.setattr(run_module, "validate_source_run", lambda path: (source_dir.parent.parent, {}))
    monkeypatch.setattr(run_module, "validate_alignment", lambda *args: captured.update(source=args[2], target=args[3]))

    def fake_prepare(run_dir, source_run_path, checkpoints, source_name, target_name, *args):
        captured.update(output=run_dir, metadata_target=target_name)
        return {}

    monkeypatch.setattr(run_module, "prepare_paired_run", fake_prepare)
    monkeypatch.setattr(run_module, "execute_repeated_cv", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_module, "validate_completed_paired_run", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_module, "aggregate_results", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_module, "mark_paired_complete", lambda *args: None)
    monkeypatch.setattr(run_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(run_module.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(run_module.torch.cuda, "get_device_name", lambda index: "fake-gpu")

    run_module.main(
        [
            "-d",
            str(target_dir),
            "-t",
            "BinaryClassification",
            "-n",
            "hirid",
            "-tn",
            "Mortality24",
            "-m",
            "LSTM",
            "--eval",
            "--paired-fold-eval",
            "-sn",
            "hirid",
            "--source-dir",
            str(source_dir),
            "--paired-source-data-dir",
            str(target_dir),
            "--paired-source-seed",
            "7",
            "-s",
            "7",
            "--paired-run-dir",
            str(tmp_path / "output"),
        ]
    )
    assert captured == {
        "source": "hirid",
        "target": "hirid",
        "output": tmp_path / "output",
        "metadata_target": "hirid",
    }


def test_paired_cv_uses_matching_source_checkpoint_and_skips_completed(tmp_path, monkeypatch):
    source = source_run(tmp_path)
    output = tmp_path / "output"
    calls = []
    completed = output / "repetition_0" / "fold_0"
    completed.mkdir(parents=True)
    (completed / "test_metrics.json").write_text(json.dumps({"AUC": 0.5, "PR": 0.2}))

    def fake_preprocess(*args, **kwargs):
        calls.append((kwargs["repetition_index"], kwargs["fold_index"]))
        return {}, None

    def fake_train(data, log_dir, source_dir, **kwargs):
        (log_dir / "test_metrics.json").write_text(json.dumps({"AUC": 0.5, "PR": 0.2}))
        calls.append(("source", Path(source_dir).relative_to(source)))
        return 0

    monkeypatch.setattr(cross_validation, "preprocess_data", fake_preprocess)
    monkeypatch.setattr(cross_validation, "train_common", fake_train)
    cross_validation.execute_repeated_cv(
        tmp_path / "target",
        output,
        seed=7,
        eval_only=True,
        load_weights=True,
        source_dir=source / "repetition_0" / "fold_0",
        mode=RunMode.classification,
        paired_fold_eval=True,
    )
    source_calls = [value for value in calls if value[0] == "source"]
    assert len(source_calls) == 24
    assert source_calls[0][1] == Path("repetition_0/fold_1")
    assert source_calls[-1][1] == Path("repetition_4/fold_4")


def test_cli_rejects_unpaired_or_unsafe_modes():
    common = [
        "-d",
        "target",
        "-t",
        "BinaryClassification",
        "-n",
        "hirid_15min",
        "-sn",
        "hirid",
        "--source-dir",
        "source/repetition_0/fold_0",
        "--paired-source-data-dir",
        "source-data",
        "--paired-source-seed",
        "7",
        "-s",
        "7",
    ]
    assert parse_args([*common, "--eval", "--paired-fold-eval"]).paired_fold_eval
    with pytest.raises(SystemExit):
        parse_args([*common, "--paired-fold-eval"])
    with pytest.raises(SystemExit):
        parse_args([*common, "--eval", "--paired-fold-eval", "--fine-tune", "10"])
    with pytest.raises(SystemExit):
        parse_args([*common, "--eval", "--paired-fold-eval", "--paired-source-seed", "8"])


def test_script_dry_run_discovers_one_configuration(tmp_path):
    logs = tmp_path / "logs"
    run = logs / "hirid" / "Mortality24" / "LSTM" / "2026-01-01T00-00-00"
    for repetition in range(5):
        for fold in range(5):
            fold_dir = run / f"repetition_{repetition}" / f"fold_{fold}"
            fold_dir.mkdir(parents=True)
            (fold_dir / "train_config.gin").write_text("config")
            (fold_dir / "model.joblib").write_text("checkpoint")
            (fold_dir / "test_metrics.json").write_text(json.dumps({"AUC": 0.5, "PR": 0.2}))
    (tmp_path / "data" / "hirid").mkdir(parents=True)
    (tmp_path / "data" / "hirid_15min").mkdir(parents=True)
    result = subprocess.run(
        ["bash", "run_remaining_yaib_inference_conda.sh"],
        cwd=Path(__file__).parent.parent,
        env={
            "DRY_RUN": "1",
            "MODELS": "LSTM",
            "SOURCE_DATASETS": "hirid",
            "TARGET_DATASETS": "hirid_15min",
            "ONLY": "hirid:LSTM:hirid_15min",
            "LOGS": str(logs),
            "DATA_ROOT": str(tmp_path / "data"),
            "PAIRED_LOGS": str(tmp_path / "paired"),
            "PATH": "/usr/bin:/bin",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--paired-fold-eval" in result.stdout
