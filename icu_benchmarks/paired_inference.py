"""Validation and bookkeeping helpers for paired 5x5 evaluation."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import gin
import polars as pl

from icu_benchmarks.constants import RunMode
from icu_benchmarks.data.constants import DataSegment, VarType
from icu_benchmarks.data.split_process_data import (
    load_split_manifest,
    make_single_split_polars,
    validate_manifest_reference,
    write_split_manifest,
)


PAIRED_PROTOCOL = "paired_5x5"
MIXED_SOURCE_PREPROCESSING_PROTOCOL = "cross_hospital_mixed_source_preprocessing_v1"
SINGLE_SOURCE_PREPROCESSING_PROTOCOL = "cross_hospital_single_source_preprocessing_v1"
PAIRED_REPETITIONS = 5
PAIRED_FOLDS = 5
WEIGHT_FILES = ("model.ckpt", "model-v1.ckpt", "last.ckpt", "model.joblib", "last.joblib")
METRIC_REL_TOL = 1e-7
METRIC_ABS_TOL = 1e-9


def resolve_gin_value(value: Any) -> Any:
    """Resolve a Gin macro returned as a ConfigurableReference."""
    if not isinstance(value, gin.config.ConfigurableReference):
        return value
    if not value.scopes:
        try:
            return gin.get_configurable(value.selector)
        except (KeyError, ValueError) as error:
            raise ValueError(f"Cannot resolve Gin macro: {value}") from error
    if len(value.scopes) != 1:
        raise ValueError(f"Cannot resolve scoped Gin macro: {value}")
    try:
        return gin.config._CONFIG[(value.scopes[0], value.selector)]["value"]
    except KeyError as error:
        raise ValueError(f"Cannot resolve Gin macro: {value}") from error


def source_run_from_dir(source_dir: Path) -> Path:
    """Return a training-run root from either its root or a legacy fold path."""
    source_dir = Path(source_dir)
    if source_dir.name.startswith("fold_") and source_dir.parent.name.startswith("repetition_"):
        return source_dir.parent.parent
    if source_dir.name.startswith("repetition_"):
        raise ValueError(
            "Paired evaluation requires a training-run root or a repetition/fold directory; "
            f"got incomplete source path {source_dir}"
        )
    if not (source_dir / "repetition_0").is_dir():
        raise ValueError(
            "Paired evaluation requires --source-dir to point to a training-run root or repetition_0/fold_0; "
            f"got {source_dir}"
        )
    return source_dir


def checkpoint_file(fold_dir: Path) -> Path:
    for filename in WEIGHT_FILES:
        candidate = fold_dir / filename
        if candidate.is_file():
            return candidate
    raise ValueError(f"No usable model checkpoint found in {fold_dir}")


def _compatible_config(config: str) -> str:
    # Source runs may carry stale fixed-test limits. Paired mode owns those
    # loop bounds, so exclude only those two bindings from compatibility checks.
    lines = []
    for line in config.splitlines():
        if "execute_repeated_cv.cv_repetitions_to_train" in line:
            continue
        if "execute_repeated_cv.cv_folds_to_train" in line:
            continue
        if line.strip() and not line.lstrip().startswith("#"):
            lines.append(" ".join(line.split()))
    return "\n".join(lines)


def validate_source_run(source_dir: Path) -> tuple[Path, dict[tuple[int, int], Path]]:
    """Validate and index all 25 source checkpoints."""
    source_dir = Path(source_dir)
    source_run = source_run_from_dir(source_dir)
    if not source_run.is_dir():
        raise ValueError(f"Source training run does not exist: {source_run}")

    checkpoints: dict[tuple[int, int], Path] = {}
    reference_config = None
    for repetition in range(PAIRED_REPETITIONS):
        for fold_index in range(PAIRED_FOLDS):
            fold_dir = source_run / f"repetition_{repetition}" / f"fold_{fold_index}"
            config_path = fold_dir / "train_config.gin"
            if not config_path.is_file():
                raise ValueError(f"Missing source configuration: {config_path}")
            checkpoint = checkpoint_file(fold_dir)
            if not fold_result_is_valid(fold_dir):
                raise ValueError(f"Missing or invalid source test metrics: {fold_dir / 'test_metrics.json'}")
            config = _compatible_config(config_path.read_text())
            if reference_config is None:
                reference_config = config
            elif config != reference_config:
                raise ValueError(f"Incompatible source fold configuration: {config_path}")
            checkpoints[(repetition, fold_index)] = checkpoint

    return source_run, checkpoints


def _manifest_membership(path: Path) -> tuple[int, int, int, set[tuple[str, Any]]]:
    """Read one Stage 1 manifest without using it to construct a split."""
    manifest, id_column, seed, repetition, fold = load_split_manifest(path)
    memberships = set()
    for row in manifest.select(["split", id_column]).iter_rows():
        split, stay_id = row
        if stay_id is None or (split, stay_id) in memberships:
            raise ValueError(f"Split manifest contains missing or duplicate patient assignments: {path}")
        memberships.add((split, stay_id))
    if len({stay_id for _, stay_id in memberships}) != len(memberships):
        raise ValueError(f"Split manifest assigns a patient to multiple partitions: {path}")
    return seed, repetition, fold, memberships


def recover_mixed_source_seed(source_dir: Path) -> tuple[Path, int]:
    """Validate all source manifests and recover their common Stage 1 seed."""
    source_run = source_run_from_dir(source_dir)
    seeds = validate_mixed_source_manifests(source_run)
    if len(seeds) != 1:
        raise ValueError(f"Source split manifests contain inconsistent seeds: {sorted(seeds)}")
    return source_run, seeds.pop()


def recover_source_seed(source_dir: Path) -> tuple[Path, int]:
    """Recover a common seed from any complete 5x5 source run."""
    source_run = source_run_from_dir(source_dir)
    seeds = validate_mixed_source_manifests(source_run)
    if len(seeds) != 1:
        raise ValueError(f"Source split manifests contain inconsistent seeds: {sorted(seeds)}")
    return source_run, seeds.pop()


def validate_mixed_source_manifests(source_dir: Path) -> set[int]:
    """Validate every source manifest without using its seed for splitting."""
    source_run = source_run_from_dir(source_dir)
    seeds = set()
    for repetition in range(PAIRED_REPETITIONS):
        for fold in range(PAIRED_FOLDS):
            path = source_run / f"repetition_{repetition}" / f"fold_{fold}" / "split_manifest.parquet"
            if not path.is_file():
                raise ValueError(f"Missing source split manifest: {path}")
            seed, manifest_repetition, manifest_fold, _ = _manifest_membership(path)
            if (manifest_repetition, manifest_fold) != (repetition, fold):
                raise ValueError(f"Split manifest metadata does not match its path: {path}")
            seeds.add(seed)
    return seeds


def materialize_source_split_manifests(
    source_dir: Path,
    output_dir: Path,
    source_data_dir: Path,
    *,
    seed: int,
    file_names: dict[str, str],
    vars: dict[str, Any],
    train_size: float | None = None,
    debug: bool = False,
) -> tuple[Path | None, str, int]:
    """Validate original source manifests or reconstruct them in evaluation output.

    A partial historical set is accepted only when every available manifest
    agrees with the explicitly supplied reconstruction seed and membership.
    """
    source_run = source_run_from_dir(source_dir)
    original = {
        (repetition, fold): source_run / f"repetition_{repetition}" / f"fold_{fold}" / "split_manifest.parquet"
        for repetition in range(PAIRED_REPETITIONS)
        for fold in range(PAIRED_FOLDS)
    }
    available = {key: path for key, path in original.items() if path.is_file()}
    if len(available) == len(original):
        seeds = validate_mixed_source_manifests(source_run)
        if seeds != {int(seed)}:
            raise ValueError(f"Supplied source seed {seed} disagrees with saved source seeds: {sorted(seeds)}")
        validate_manifest_data_paths(source_run, [Path(source_data_dir)], file_names, vars)
        outcome = _outcomes(Path(source_data_dir), file_names, vars)
        for (repetition, fold), manifest in original.items():
            expected = make_single_split_polars(
                {DataSegment.outcome: outcome},
                vars,
                PAIRED_REPETITIONS,
                repetition,
                PAIRED_FOLDS,
                fold,
                train_size=train_size,
                debug=debug,
                seed=seed,
                runmode=RunMode.classification,
            )
            _, _, _, saved_membership = _manifest_membership(manifest)
            expected_membership = {
                (split, stay_id)
                for split in ("train", "val", "test")
                for stay_id in expected[split][DataSegment.outcome][vars[VarType.group]].to_list()
            }
            if saved_membership != expected_membership:
                raise ValueError(f"Saved source manifest disagrees with supplied seed/cohort: {manifest}")
        return None, "original", int(seed)

    outcome = _outcomes(Path(source_data_dir), file_names, vars)
    reconstructed_dir = Path(output_dir) / "reconstructed_source_splits"
    reference_payload = json.dumps(
        outcome.select([vars[VarType.group], vars[VarType.label]]).sort(vars[VarType.group]).to_dict(as_series=False),
        sort_keys=True,
        default=str,
    )
    reference_identity = {
        "path": str(_outcome_path(Path(source_data_dir), file_names).resolve()),
        "sha256": hashlib.sha256(reference_payload.encode()).hexdigest(),
    }
    for repetition in range(PAIRED_REPETITIONS):
        for fold in range(PAIRED_FOLDS):
            expected = make_single_split_polars(
                {DataSegment.outcome: outcome},
                vars,
                PAIRED_REPETITIONS,
                repetition,
                PAIRED_FOLDS,
                fold,
                train_size=train_size,
                debug=debug,
                seed=seed,
                runmode=RunMode.classification,
            )
            existing = original[(repetition, fold)]
            if existing.is_file():
                existing_seed, existing_rep, existing_fold, existing_membership = _manifest_membership(existing)
                manifest_frame, _, _, _, _ = load_split_manifest(existing)
                validate_manifest_reference(manifest_frame, outcome, vars, existing)
                expected_membership = {
                    (split, stay_id)
                    for split in ("train", "val", "test")
                    for stay_id in expected[split][DataSegment.outcome][vars[VarType.group]].to_list()
                }
                if (existing_seed, existing_rep, existing_fold) != (seed, repetition, fold):
                    raise ValueError(f"Saved source manifest metadata is incompatible: {existing}")
                if existing_membership != expected_membership:
                    raise ValueError(f"Saved source manifest disagrees with supplied seed/cohort: {existing}")
            target = reconstructed_dir / f"repetition_{repetition}" / f"fold_{fold}" / "split_manifest.parquet"
            if target.is_file():
                generated_seed, generated_rep, generated_fold, generated_membership = _manifest_membership(target)
                if (generated_seed, generated_rep, generated_fold) != (seed, repetition, fold):
                    raise ValueError(f"Reconstructed source manifest metadata changed: {target}")
                expected_membership = {
                    (split, stay_id)
                    for split in ("train", "val", "test")
                    for stay_id in expected[split][DataSegment.outcome][vars[VarType.group]].to_list()
                }
                if generated_membership != expected_membership:
                    raise ValueError(f"Reconstructed source manifest disagrees with source cohort: {target}")
                continue
            write_split_manifest(
                target,
                expected,
                vars[VarType.group],
                seed,
                repetition,
                fold,
                reference_identity,
            )
    return reconstructed_dir, "reconstructed", int(seed)


def validate_manifest_data_paths(
    source_dir: Path,
    data_dirs: list[Path],
    file_names: dict[str, str] | None,
    vars: dict[str, Any],
) -> None:
    """Validate every source/target outcome cohort before paired resume or evaluation."""
    source_run = source_run_from_dir(source_dir)
    manifest_path = source_run / "repetition_0" / "fold_0" / "split_manifest.parquet"
    manifest, manifest_id, _, _, _ = load_split_manifest(manifest_path, expected_repetition=0, expected_fold=0)
    manifest_ids = set(manifest[manifest_id].to_list())
    for data_dir in data_dirs:
        outcome = _outcomes(Path(data_dir), file_names, vars)
        if set(outcome[vars[VarType.group]].to_list()) != manifest_ids:
            raise ValueError(f"Outcome patient IDs differ from source manifest: {data_dir}")
        validate_manifest_reference(manifest, outcome, vars, manifest_path)


def validate_manifest_reconstruction(source_manifest: Path, reconstructed_manifest: Path) -> None:
    """Assert Stage 1 seed reconstruction matches saved memberships."""
    source_seed, source_repetition, source_fold, source_membership = _manifest_membership(source_manifest)
    generated_seed, generated_repetition, generated_fold, generated_membership = _manifest_membership(
        reconstructed_manifest
    )
    if (source_seed, source_repetition, source_fold) != (generated_seed, generated_repetition, generated_fold):
        raise ValueError(f"Reconstructed split metadata differs from source manifest: {reconstructed_manifest}")
    if source_membership != generated_membership:
        raise ValueError(f"Reconstructed patient partitions differ from source manifest: {reconstructed_manifest}")


def validate_target_split_manifest(
    manifest_path: Path,
    target_data_dir: Path,
    *,
    seed: int,
    repetition: int,
    fold: int,
    file_names: dict[str, str] | None,
    vars: dict[str, Any],
) -> None:
    """Validate a saved target manifest against the canonical YAIB splitter."""
    manifest_seed, manifest_repetition, manifest_fold, saved_membership = _manifest_membership(Path(manifest_path))
    if (manifest_seed, manifest_repetition, manifest_fold) != (seed, repetition, fold):
        raise ValueError(f"Target split manifest metadata changed: {manifest_path}")
    expected = _split_ids(_outcomes(Path(target_data_dir), file_names, vars), vars, seed, repetition, fold)
    expected_membership = {(split, stay_id) for split, ids in expected.items() for stay_id in ids}
    if saved_membership != expected_membership:
        raise ValueError(f"Target split manifest does not match make_single_split_polars: {manifest_path}")


def _outcome_path(data_dir: Path, file_names: dict[str, str] | None) -> Path:
    filename = (file_names or {}).get(DataSegment.outcome, "outc.parquet")
    path = Path(data_dir) / filename
    if not path.is_file():
        raise ValueError(f"Missing processed outcome data: {path}")
    return path


def _outcomes(data_dir: Path, file_names: dict[str, str] | None, vars: dict[str, Any]) -> pl.DataFrame:
    group = vars[VarType.group]
    label = vars[VarType.label]
    if not isinstance(group, str) or not isinstance(label, str):
        raise ValueError("Paired alignment requires one GROUP and one LABEL column")
    outcome = pl.read_parquet(_outcome_path(data_dir, file_names))
    missing = {group, label} - set(outcome.columns)
    if missing:
        raise ValueError(f"Outcome data {data_dir} is missing columns: {sorted(missing)}")
    return outcome.group_by(group).agg(pl.col(label).max().alias(label)).sort(group)


def validate_mixed_target_frequency_views(
    train_frequency_dirs: dict[str, Path],
    test_frequency: str,
    test_frequency_dir: Path,
    file_names: dict[str, str] | None,
    vars: dict[str, Any],
) -> str:
    """Validate target-hospital views and return a stable outcome-cohort fingerprint."""
    frequency_dirs = {**train_frequency_dirs, test_frequency: Path(test_frequency_dir)}
    outcomes = {frequency: _outcomes(path, file_names, vars) for frequency, path in frequency_dirs.items()}
    group = vars[VarType.group]
    label = vars[VarType.label]
    canonical = outcomes[next(iter(outcomes))].select([group, label]).sort(group).rows()
    for frequency, outcome in outcomes.items():
        observed = outcome.select([group, label]).sort(group).rows()
        if observed != canonical:
            raise ValueError(
                f"Target frequency {frequency!r} has different stay IDs or labels from the canonical target view."
            )
    # Compute this once at request construction time.  It identifies both the
    # target directory/view and the actual processed inputs, rather than only
    # the outcome cohort, without repeating a full-data hash per fold.
    payload = {}
    for frequency, directory in sorted(frequency_dirs.items()):
        files = {}
        for segment, filename in sorted((file_names or {}).items(), key=lambda item: str(item[0])):
            path = Path(directory) / filename
            files[str(segment)] = {
                "path": str(path.resolve()),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None,
            }
        payload[frequency] = {
            "directory": str(Path(directory).resolve()),
            "files": files,
            "outcomes": outcomes[frequency].select([group, label]).sort(group).to_dict(as_series=False),
        }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _split_ids(outcome: pl.DataFrame, vars: dict[str, Any], seed: int, repetition: int, fold: int) -> dict[str, set]:
    group = vars[VarType.group]
    data = make_single_split_polars(
        {DataSegment.outcome: outcome},
        vars,
        PAIRED_REPETITIONS,
        repetition,
        PAIRED_FOLDS,
        fold,
        seed=seed,
        runmode=RunMode.classification,
    )
    return {split: set(data[split][DataSegment.outcome][group].to_list()) for split in ("train", "val", "test")}


def _hospital(dataset_name: str) -> str | None:
    if dataset_name.startswith("hirid"):
        return "hirid"
    if dataset_name.startswith("miiv"):
        return "miiv"
    return None


def validate_alignment(
    source_data_dir: Path,
    target_data_dir: Path,
    source_name: str,
    target_name: str,
    seed: int,
    file_names: dict[str, str] | None,
    vars: dict[str, Any],
) -> None:
    """Validate processed outcome identity and the split protocol before inference."""
    source_outcomes = _outcomes(source_data_dir, file_names, vars)
    target_outcomes = _outcomes(target_data_dir, file_names, vars)
    source_splits = []
    target_splits = []
    for repetition in range(PAIRED_REPETITIONS):
        source_split = _split_ids(source_outcomes, vars, seed, repetition, 0)
        target_split = _split_ids(target_outcomes, vars, seed, repetition, 0)
        for split in ("train", "val", "test"):
            if source_split[split] & source_split["test"] and split != "test":
                raise ValueError(f"Source development/test overlap at repetition {repetition}: {split}")
            if target_split[split] & target_split["test"] and split != "test":
                raise ValueError(f"Target development/test overlap at repetition {repetition}: {split}")
        source_splits.append(source_split)
        target_splits.append(target_split)

    if _hospital(source_name) == _hospital(target_name):
        if source_outcomes.rows() != target_outcomes.rows():
            raise ValueError(
                "Within-hospital source and target outcome stay IDs/labels differ; "
                "paired evaluation cannot establish leakage-safe alignment"
            )
        for repetition, (source_split, target_split) in enumerate(zip(source_splits, target_splits)):
            if source_split["test"] != target_split["test"]:
                raise ValueError(f"Outer test IDs differ at repetition {repetition}")


def _read_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Unreadable JSON file: {path}") from error


def _finite_metric(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _metrics_are_valid(metrics: Any) -> bool:
    return isinstance(metrics, dict) and _finite_metric(metrics.get("AUC")) and _finite_metric(metrics.get("PR"))


def fold_result_is_valid(fold_dir: Path) -> bool:
    metrics_path = Path(fold_dir) / "test_metrics.json"
    if not metrics_path.is_file():
        return False
    try:
        metrics = _read_json(metrics_path)
    except ValueError:
        return False
    return _metrics_are_valid(metrics)


def paired_result_count(run_dir: Path) -> int:
    return sum(
        fold_result_is_valid(Path(run_dir) / f"repetition_{repetition}" / f"fold_{fold}")
        for repetition in range(PAIRED_REPETITIONS)
        for fold in range(PAIRED_FOLDS)
    )


def _request_metadata(
    source_run: Path,
    checkpoints: dict[tuple[int, int], Path],
    source_name: str,
    target_name: str,
    model: str,
    seed: int,
    source_data_dir: Path,
    target_data_dir: Path,
    *,
    source_seed_status: str = "explicit_user_supplied; not present in source artifacts",
    train_frequency_dirs: dict[str, Path] | None = None,
    target_frequency: str | None = None,
    manifest_based: bool = False,
    cross_hospital_mixed_eval: bool = False,
    target_train_frequency_dirs: dict[str, Path] | None = None,
    target_split_seed: int | None = None,
    target_frequency_view_fingerprint: str | None = None,
    source_preprocessing_input_fingerprint: str | None = None,
    source_only_paired_eval: bool = False,
    source_manifest_dir: Path | None = None,
    source_manifest_mode: str = "original",
) -> dict[str, Any]:
    metadata = {
        "protocol": PAIRED_PROTOCOL,
        "source_training_run": str(Path(source_run).resolve()),
        "source_dataset": source_name,
        "target_dataset": target_name,
        "model": model,
        "seed": seed,
        "source_seed_status": source_seed_status,
        "source_data_dir": str(Path(source_data_dir).resolve()),
        "target_data_dir": str(Path(target_data_dir).resolve()),
        "checkpoints": {
            f"repetition_{repetition}/fold_{fold}": str(path.resolve())
            for (repetition, fold), path in sorted(checkpoints.items())
        },
    }
    if train_frequency_dirs is not None:
        metadata["train_frequency_dirs"] = {
            key: str(Path(value).resolve()) for key, value in train_frequency_dirs.items()
        }
    if target_frequency is not None:
        metadata["target_frequency"] = target_frequency
    if manifest_based:
        metadata["split_protocol"] = "manifest_based"
        metadata["checkpoint_sha256"] = {
            f"repetition_{repetition}/fold_{fold}": hashlib.sha256(path.read_bytes()).hexdigest()
            for (repetition, fold), path in sorted(checkpoints.items())
        }
        manifest_root = Path(source_manifest_dir) if source_manifest_dir is not None else Path(source_run)
        metadata["source_manifest_mode"] = source_manifest_mode
        metadata["source_manifests"] = {
            f"repetition_{repetition}/fold_{fold}": {
                "path": str(
                    (manifest_root / f"repetition_{repetition}" / f"fold_{fold}" / "split_manifest.parquet")
                    .resolve()
                ),
                "sha256": hashlib.sha256(
                    (
                        manifest_root
                        / f"repetition_{repetition}"
                        / f"fold_{fold}"
                        / "split_manifest.parquet"
                    ).read_bytes()
                ).hexdigest(),
            }
            for repetition in range(PAIRED_REPETITIONS)
            for fold in range(PAIRED_FOLDS)
        }
    if cross_hospital_mixed_eval:
        source_hospital = _hospital(str(source_name))
        target_hospital = _hospital(str(target_name))
        if source_hospital is None or target_hospital is None or source_hospital == target_hospital:
            raise ValueError(
                "Cross-hospital mixed evaluation requires recognized and different source/target hospitals."
            )
        if target_train_frequency_dirs is None or target_split_seed is None:
            raise ValueError("Cross-hospital mixed evaluation requires target frequency directories and split seed.")
        metadata.update(
            {
                "evaluation_protocol": "cross_hospital_mixed",
                "cross_hospital_mixed_eval": True,
                "preprocessing_protocol": MIXED_SOURCE_PREPROCESSING_PROTOCOL,
                "preprocessing_fit": "source_training_partition_only",
                "source_hospital": source_hospital,
                "target_hospital": target_hospital,
                "target_train_frequency_dirs": {
                    key: str(Path(value).resolve()) for key, value in target_train_frequency_dirs.items()
                },
                "target_split_seed": int(target_split_seed),
                "target_split_protocol": "make_single_split_polars",
                "target_split_repetitions": PAIRED_REPETITIONS,
                "target_split_folds": PAIRED_FOLDS,
                "target_frequency_view_fingerprint": target_frequency_view_fingerprint,
                "source_preprocessing_input_fingerprint": source_preprocessing_input_fingerprint,
            }
        )
    if source_only_paired_eval:
        metadata.update(
            {
                "evaluation_protocol": "cross_hospital_single",
                "source_only_paired_eval": True,
                "preprocessing_protocol": SINGLE_SOURCE_PREPROCESSING_PROTOCOL,
                "preprocessing_fit": "source_training_partition_only",
                "target_split_seed": int(target_split_seed),
                "target_split_protocol": "make_single_split_polars",
                "target_split_repetitions": PAIRED_REPETITIONS,
                "target_split_folds": PAIRED_FOLDS,
                "target_frequency_view_fingerprint": target_frequency_view_fingerprint,
                "source_preprocessing_input_fingerprint": source_preprocessing_input_fingerprint,
            }
        )
    return metadata


def prepare_paired_run(
    run_dir: Path,
    source_run: Path,
    checkpoints: dict[tuple[int, int], Path],
    source_name: str,
    target_name: str,
    model: str,
    seed: int,
    source_data_dir: Path,
    target_data_dir: Path,
    *,
    source_seed_status: str = "explicit_user_supplied; not present in source artifacts",
    train_frequency_dirs: dict[str, Path] | None = None,
    target_frequency: str | None = None,
    manifest_based: bool = False,
    cross_hospital_mixed_eval: bool = False,
    target_train_frequency_dirs: dict[str, Path] | None = None,
    target_split_seed: int | None = None,
    target_frequency_view_fingerprint: str | None = None,
    source_preprocessing_input_fingerprint: str | None = None,
    source_only_paired_eval: bool = False,
    source_manifest_dir: Path | None = None,
    source_manifest_mode: str = "original",
) -> dict[str, Any]:
    """Create or validate a resumable paired output directory."""
    run_dir = Path(run_dir)
    request = _request_metadata(
        source_run,
        checkpoints,
        source_name,
        target_name,
        model,
        seed,
        source_data_dir,
        target_data_dir,
        source_seed_status=source_seed_status,
        train_frequency_dirs=train_frequency_dirs,
        target_frequency=target_frequency,
        manifest_based=manifest_based,
        cross_hospital_mixed_eval=cross_hospital_mixed_eval,
        target_train_frequency_dirs=target_train_frequency_dirs,
        target_split_seed=target_split_seed,
        target_frequency_view_fingerprint=target_frequency_view_fingerprint,
        source_preprocessing_input_fingerprint=source_preprocessing_input_fingerprint,
        source_only_paired_eval=source_only_paired_eval,
        source_manifest_dir=source_manifest_dir,
        source_manifest_mode=source_manifest_mode,
    )
    metadata_path = run_dir / "paired_eval_metadata.json"
    if run_dir.exists() and any(run_dir.iterdir()):
        if not metadata_path.is_file() and all(path.name == "reconstructed_source_splits" for path in run_dir.iterdir()):
            # Manifest materialization precedes metadata creation so its hash
            # can be included in the request. This is the only pre-metadata
            # output allowed for a new source-only run.
            pass
        else:
            # Repair only the old numeric target name when the output path and
            # data directory identify one target unambiguously.
            repair_gpu_shadowed_target_metadata(run_dir)
            if not metadata_path.is_file():
                raise ValueError(f"Existing paired output has no provenance metadata: {run_dir}")
            existing = _read_json(metadata_path)
            if not isinstance(existing, dict) or not _metadata_request_matches(existing, request):
                raise ValueError(f"Existing paired output metadata does not match the requested run: {run_dir}")
            return existing

    run_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        **request,
        "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
        "status": "in_progress",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return metadata


def _target_split_manifest_metadata(run_dir: Path, target_split_seed: int) -> dict[str, dict[str, Any]]:
    manifests = {}
    for repetition, fold in sorted(_expected_fold_keys()):
        path = Path(run_dir) / f"repetition_{repetition}" / f"fold_{fold}" / "split_manifest.parquet"
        if not path.is_file():
            raise ValueError(f"Missing target-hospital split manifest: {path}")
        _, _, seed, manifest_repetition, manifest_fold = load_split_manifest(
            path, expected_repetition=repetition, expected_fold=fold
        )
        if seed != target_split_seed:
            raise ValueError(f"Target split seed mismatch in {path}: expected {target_split_seed}, got {seed}")
        key = f"repetition_{repetition}/fold_{fold}"
        manifests[key] = {
            "path": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "seed": seed,
            "repetition": manifest_repetition,
            "fold": manifest_fold,
        }
    return manifests


def validate_cross_hospital_metadata(
    run_dir: Path,
    *,
    target_split_seed: int,
    target_frequency_view_fingerprint: str,
    source_only: bool = False,
) -> None:
    """Validate persisted cross-hospital split identity before resuming a run."""
    protocol = SINGLE_SOURCE_PREPROCESSING_PROTOCOL if source_only else MIXED_SOURCE_PREPROCESSING_PROTOCOL
    evaluation_protocol = "cross_hospital_single" if source_only else "cross_hospital_mixed"
    metadata_path = Path(run_dir) / "paired_eval_metadata.json"
    metadata = _read_json(metadata_path)
    if metadata.get("evaluation_protocol") not in (evaluation_protocol, protocol):
        raise ValueError(f"Existing paired output is not a cross-hospital mixed evaluation: {run_dir}")
    if metadata.get("preprocessing_protocol") != protocol:
        raise ValueError(f"Existing paired output does not use source-only preprocessing: {run_dir}")
    if metadata.get("preprocessing_fit") != "source_training_partition_only":
        raise ValueError(f"Existing paired output has an incompatible preprocessing fit policy: {run_dir}")
    if metadata.get("target_split_protocol") != "make_single_split_polars":
        raise ValueError(f"Existing paired output has an incompatible target split protocol: {run_dir}")
    if metadata.get("target_split_repetitions") != PAIRED_REPETITIONS or metadata.get("target_split_folds") != PAIRED_FOLDS:
        raise ValueError(f"Existing paired output has incompatible target split dimensions: {run_dir}")
    if metadata.get("target_split_seed") != int(target_split_seed):
        raise ValueError(f"Target split seed changed for existing paired output: {run_dir}")
    if metadata.get("target_frequency_view_fingerprint") != target_frequency_view_fingerprint:
        raise ValueError(f"Target frequency-view cohort changed for existing paired output: {run_dir}")
    saved_manifests = metadata.get("target_split_manifests")
    if saved_manifests is None:
        return
    expected = {f"repetition_{repetition}/fold_{fold}" for repetition, fold in sorted(_expected_fold_keys())}
    if set(saved_manifests) != expected:
        raise ValueError(f"Existing target split provenance is incomplete: {run_dir}")
    for key, identity in saved_manifests.items():
        path = Path(identity["path"])
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != identity["sha256"]:
            raise ValueError(f"Existing target split manifest changed: {key}")
        _, _, seed, repetition, fold = load_split_manifest(path)
        expected_repetition, expected_fold = (int(part.split("_")[1]) for part in key.split("/"))
        if (seed, repetition, fold) != (target_split_seed, expected_repetition, expected_fold):
            raise ValueError(f"Existing target split manifest metadata changed: {key}")


def finalize_cross_hospital_metadata(
    run_dir: Path, *, target_split_seed: int, source_only: bool = False
) -> dict[str, Any]:
    """Record target-hospital manifest identities after all folds have materialized."""
    metadata_path = Path(run_dir) / "paired_eval_metadata.json"
    metadata = _read_json(metadata_path)
    protocol = SINGLE_SOURCE_PREPROCESSING_PROTOCOL if source_only else MIXED_SOURCE_PREPROCESSING_PROTOCOL
    evaluation_protocol = "cross_hospital_single" if source_only else "cross_hospital_mixed"
    if metadata.get("evaluation_protocol") not in (evaluation_protocol, protocol):
        raise ValueError(f"Cannot finalize non-cross-hospital paired output: {run_dir}")
    if metadata.get("preprocessing_protocol") != protocol:
        raise ValueError(f"Cannot finalize target-fitted cross-hospital output: {run_dir}")
    metadata["target_split_manifests"] = _target_split_manifest_metadata(run_dir, target_split_seed)
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return metadata


def mixed_preprocessing_fold_is_valid(
    fold_dir: Path,
    source_run: Path,
    repetition: int,
    fold: int,
    source_input_fingerprint: str | None = None,
) -> bool:
    """Check source-only preprocessing provenance before reusing a fold result."""
    path = Path(fold_dir) / "mixed_preprocessing.json"
    source_manifest = Path(source_run) / f"repetition_{repetition}" / f"fold_{fold}" / "split_manifest.parquet"
    if not path.is_file() or not source_manifest.is_file():
        return False
    try:
        metadata = _read_json(path)
        return (
            metadata.get("protocol") == MIXED_SOURCE_PREPROCESSING_PROTOCOL
            and metadata.get("source_training_run") == str(Path(source_run).resolve())
            and metadata.get("source_fold") == f"repetition_{repetition}/fold_{fold}"
            and metadata.get("source_manifest") == str(source_manifest.resolve())
            and metadata.get("source_manifest_sha256") == hashlib.sha256(source_manifest.read_bytes()).hexdigest()
            and metadata.get("fit_splits") == ["train"]
            and metadata.get("target_data_used_for_fit") is False
            and isinstance(metadata.get("recipe_sha256"), str)
            and len(metadata["recipe_sha256"]) == 64
            and (
                source_input_fingerprint is None
                or metadata.get("source_input_fingerprint") == source_input_fingerprint
            )
        )
    except (OSError, TypeError, ValueError, KeyError):
        return False


def single_preprocessing_fold_is_valid(
    fold_dir: Path,
    source_run: Path,
    repetition: int,
    fold: int,
    source_input_fingerprint: str | None = None,
    source_manifest_dir: Path | None = None,
) -> bool:
    path = Path(fold_dir) / "single_preprocessing.json"
    source_manifest_root = Path(source_manifest_dir) if source_manifest_dir is not None else Path(source_run)
    source_manifest = source_manifest_root / f"repetition_{repetition}" / f"fold_{fold}" / "split_manifest.parquet"
    if not path.is_file() or not source_manifest.is_file():
        return False
    try:
        metadata = _read_json(path)
        return (
            metadata.get("protocol") == SINGLE_SOURCE_PREPROCESSING_PROTOCOL
            and metadata.get("source_training_run") == str(Path(source_run).resolve())
            and metadata.get("source_fold") == f"repetition_{repetition}/fold_{fold}"
            and metadata.get("source_manifest") == str(source_manifest.resolve())
            and metadata.get("source_manifest_sha256") == hashlib.sha256(source_manifest.read_bytes()).hexdigest()
            and metadata.get("fit_splits") == ["train"]
            and metadata.get("target_data_used_for_fit") is False
            and isinstance(metadata.get("recipe_sha256"), str)
            and len(metadata["recipe_sha256"]) == 64
            and (
                source_input_fingerprint is None
                or metadata.get("source_input_fingerprint") == source_input_fingerprint
            )
        )
    except (OSError, TypeError, ValueError, KeyError):
        return False


def source_preprocessing_input_fingerprint(
    frequency_dirs: dict[str, Path], file_names: dict[str, str]
) -> str:
    """Identify source processed inputs used to reconstruct historical recipes."""
    digest = hashlib.sha256()
    for frequency, directory in sorted(frequency_dirs.items()):
        for segment, filename in sorted(file_names.items()):
            path = Path(directory) / filename
            if not path.is_file():
                raise ValueError(f"Missing source preprocessing input: {path}")
            digest.update(f"{frequency}:{segment}:{path.resolve()}\n".encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _expected_fold_keys() -> set[tuple[int, int]]:
    return {
        (repetition, fold)
        for repetition in range(PAIRED_REPETITIONS)
        for fold in range(PAIRED_FOLDS)
    }


def _fold_metrics(run_dir: Path) -> dict[tuple[int, int], dict[str, Any]]:
    metrics = {}
    for repetition, fold in sorted(_expected_fold_keys()):
        fold_dir = Path(run_dir) / f"repetition_{repetition}" / f"fold_{fold}"
        result = _read_json(fold_dir / "test_metrics.json")
        if not _metrics_are_valid(result):
            raise ValueError(f"Missing or invalid fold metrics: {fold_dir / 'test_metrics.json'}")
        metrics[(repetition, fold)] = result
    return metrics


def _validate_reconstructed_source_layout(run_dir: Path) -> None:
    provenance_dir = Path(run_dir) / "reconstructed_source_splits"
    expected_repetitions = {f"repetition_{repetition}" for repetition in range(PAIRED_REPETITIONS)}
    actual_repetitions = {path.name for path in provenance_dir.iterdir() if path.is_dir()}
    if actual_repetitions != expected_repetitions:
        raise ValueError(f"Reconstructed source manifests must contain exactly repetitions 0-4 in {provenance_dir}")
    for repetition in range(PAIRED_REPETITIONS):
        repetition_dir = provenance_dir / f"repetition_{repetition}"
        expected_folds = {f"fold_{fold}" for fold in range(PAIRED_FOLDS)}
        actual_folds = {path.name for path in repetition_dir.iterdir() if path.is_dir()}
        if actual_folds != expected_folds:
            raise ValueError(
                f"Reconstructed source manifests must contain exactly folds 0-4 at repetition {repetition}"
            )
        for fold in range(PAIRED_FOLDS):
            manifest = repetition_dir / f"fold_{fold}" / "split_manifest.parquet"
            if not manifest.is_file():
                raise ValueError(f"Missing reconstructed source manifest: {manifest}")
            _manifest_membership(manifest)


def _validate_fold_layout(run_dir: Path) -> None:
    metadata_path = Path(run_dir) / "paired_eval_metadata.json"
    provenance_dir = Path(run_dir) / "reconstructed_source_splits"
    allow_reconstructed = False
    metadata = None
    if provenance_dir.is_dir():
        if not metadata_path.is_file():
            raise ValueError(f"Unidentified reconstructed source-manifest directory: {provenance_dir}")
        metadata = _read_json(metadata_path)
        allow_reconstructed = (
            metadata.get("source_manifest_mode") == "reconstructed"
            and metadata.get("source_only_paired_eval") is True
            and metadata.get("evaluation_protocol") == "cross_hospital_single"
        )
        if not allow_reconstructed:
            raise ValueError(f"Unexpected reconstructed source-manifest directory: {provenance_dir}")
        source_manifests = metadata.get("source_manifests")
        expected_keys = {f"repetition_{repetition}/fold_{fold}" for repetition, fold in sorted(_expected_fold_keys())}
        if not isinstance(source_manifests, dict) or set(source_manifests) != expected_keys:
            raise ValueError(f"Reconstructed source-manifest provenance is incomplete: {run_dir}")
        for key, identity in source_manifests.items():
            repetition, fold = (int(part.split("_")[1]) for part in key.split("/"))
            path = provenance_dir / f"repetition_{repetition}" / f"fold_{fold}" / "split_manifest.parquet"
            if not isinstance(identity, dict) or identity.get("path") != str(path.resolve()):
                raise ValueError(f"Reconstructed source-manifest path changed: {key}")
            if not path.is_file():
                raise ValueError(f"Reconstructed source manifest changed: {key}")
            if identity.get("sha256") != hashlib.sha256(path.read_bytes()).hexdigest():
                raise ValueError(f"Reconstructed source manifest changed: {key}")
        _validate_reconstructed_source_layout(run_dir)

    if metadata_path.is_file():
        metadata = _read_json(metadata_path)
        if metadata.get("source_manifest_mode") == "reconstructed" and not provenance_dir.is_dir():
            raise ValueError(f"Reconstructed source-manifest directory is missing: {provenance_dir}")

    expected_repetitions = {f"repetition_{repetition}" for repetition in range(PAIRED_REPETITIONS)}
    actual_repetitions = {path.name for path in Path(run_dir).iterdir() if path.is_dir()}
    expected_layout = expected_repetitions | ({"reconstructed_source_splits"} if allow_reconstructed else set())
    if actual_repetitions != expected_layout:
        raise ValueError(f"Paired output must contain exactly repetitions 0-4 in {run_dir}")
    for repetition in range(PAIRED_REPETITIONS):
        repetition_dir = Path(run_dir) / f"repetition_{repetition}"
        expected_folds = {f"fold_{fold}" for fold in range(PAIRED_FOLDS)}
        actual_folds = {path.name for path in repetition_dir.iterdir() if path.is_dir()}
        if actual_folds != expected_folds:
            raise ValueError(f"Paired output must contain exactly folds 0-4 at repetition {repetition}")


def _close(left: Any, right: float) -> bool:
    return _finite_metric(left) and math.isclose(
        float(left), right, rel_tol=METRIC_REL_TOL, abs_tol=METRIC_ABS_TOL
    )


def _validate_aggregate_files(run_dir: Path, fold_metrics: dict[tuple[int, int], dict[str, Any]]) -> None:
    aggregated = _read_json(Path(run_dir) / "aggregated_test_metrics.json")
    if not isinstance(aggregated, dict):
        raise ValueError(f"Paired aggregated metrics are not a JSON object in {run_dir}")

    expected_repetitions = {f"repetition_{repetition}" for repetition in range(PAIRED_REPETITIONS)}
    if set(aggregated) != expected_repetitions:
        raise ValueError(f"Aggregated metrics must contain exactly repetitions 0-4 in {run_dir}")
    for repetition in range(PAIRED_REPETITIONS):
        folds = aggregated[f"repetition_{repetition}"]
        expected_folds = {f"fold_{fold}" for fold in range(PAIRED_FOLDS)}
        if not isinstance(folds, dict) or set(folds) != expected_folds:
            raise ValueError(f"Aggregated metrics must contain exactly folds 0-4 at repetition {repetition}")
        for fold in range(PAIRED_FOLDS):
            entry = folds[f"fold_{fold}"]
            expected = fold_metrics[(repetition, fold)]
            if not isinstance(entry, dict) or not _close(entry.get("AUC"), float(expected["AUC"])):
                raise ValueError(f"Aggregated AUC differs at repetition {repetition}, fold {fold}")
            if not _close(entry.get("PR"), float(expected["PR"])):
                raise ValueError(f"Aggregated PR differs at repetition {repetition}, fold {fold}")

    accumulated = _read_json(Path(run_dir) / "accumulated_test_metrics.json")
    if not isinstance(accumulated, dict):
        raise ValueError(f"Paired accumulated metrics are not a JSON object in {run_dir}")
    for section in ("avg", "std"):
        if not isinstance(accumulated.get(section), dict):
            raise ValueError(f"Paired accumulated metrics are missing {section} in {run_dir}")

    expected_values = {
        "AUC": [float(fold_metrics[key]["AUC"]) for key in sorted(fold_metrics)],
        "PR": [float(fold_metrics[key]["PR"]) for key in sorted(fold_metrics)],
    }
    expected_mean = {metric: mean(values) for metric, values in expected_values.items()}
    expected_std = {
        metric: pstdev(values) / math.sqrt(len(values)) for metric, values in expected_values.items()
    }
    for metric in ("AUC", "PR"):
        if not _close(accumulated["avg"].get(metric), expected_mean[metric]):
            raise ValueError(f"Accumulated avg differs for {metric} in {run_dir}")
        if not _close(accumulated["std"].get(metric), expected_std[metric]):
            raise ValueError(f"Accumulated std differs for {metric} in {run_dir}")


def validate_completed_paired_run(run_dir: Path, require_aggregates: bool = True) -> None:
    count = paired_result_count(run_dir)
    if count != PAIRED_REPETITIONS * PAIRED_FOLDS:
        raise ValueError(f"Paired evaluation has {count}/25 valid fold results in {run_dir}")
    _validate_fold_layout(run_dir)
    if require_aggregates:
        _validate_aggregate_files(run_dir, _fold_metrics(run_dir))


def _metadata_request_matches(metadata: dict[str, Any], request: dict[str, Any]) -> bool:
    return {key: metadata.get(key) for key in request} == request


def paired_output_status(
    run_dir: Path,
    source_run: Path,
    checkpoints: dict[tuple[int, int], Path],
    source_name: str,
    target_name: str,
    model: str,
    seed: int,
    source_data_dir: Path,
    target_data_dir: Path,
) -> str:
    """Return ``new``, ``resume``, or ``complete`` after strict metadata checks."""
    run_dir = Path(run_dir)
    if not run_dir.exists() or not any(run_dir.iterdir()):
        return "new"
    metadata_path = run_dir / "paired_eval_metadata.json"
    if not metadata_path.is_file():
        raise ValueError(f"Existing paired output has no provenance metadata: {run_dir}")
    repair_gpu_shadowed_target_metadata(run_dir)
    metadata = _read_json(metadata_path)
    request = _request_metadata(
        source_run,
        checkpoints,
        source_name,
        target_name,
        model,
        seed,
        source_data_dir,
        target_data_dir,
    )
    if not isinstance(metadata, dict) or not _metadata_request_matches(metadata, request):
        raise ValueError(f"Existing paired output metadata does not match the requested run: {run_dir}")
    if metadata.get("status") == "complete":
        try:
            validate_completed_paired_run(run_dir, require_aggregates=True)
        except ValueError:
            return "resume"
        return "complete"
    return "resume"


def _target_name_from_output_path(run_dir: Path) -> str | None:
    run_dir = Path(run_dir).resolve()
    parents = run_dir.parents
    if len(parents) < 6:
        return None
    if parents[0].name != "paired_5x5" or parents[3].name != "Mortality24":
        return None
    if parents[5].name != "logs_paired_5x5":
        return None
    return parents[4].name


def repair_gpu_shadowed_target_metadata(run_dir: Path) -> bool:
    """Repair only an unambiguous numeric target name left by the old GPU bug."""
    metadata_path = Path(run_dir) / "paired_eval_metadata.json"
    if not metadata_path.is_file():
        raise ValueError(f"Missing paired metadata: {metadata_path}")
    metadata = _read_json(metadata_path)
    target_name = metadata.get("target_dataset") if isinstance(metadata, dict) else None
    if not isinstance(target_name, str) or not target_name.isdigit():
        return False
    inferred = _target_name_from_output_path(run_dir)
    target_data_dir = Path(metadata.get("target_data_dir", ""))
    if inferred is None or target_data_dir.name != inferred or not target_data_dir.is_dir():
        raise ValueError(f"Cannot unambiguously repair target dataset metadata in {run_dir}")
    metadata["target_dataset"] = inferred
    metadata["target_dataset_repaired_from"] = target_name
    metadata["target_dataset_repair_basis"] = "paired output path and target_data_dir"
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return True


def mark_paired_complete(run_dir: Path) -> None:
    metadata_path = Path(run_dir) / "paired_eval_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata.update(
        {
            "status": "complete",
            "completed_fold_count": PAIRED_REPETITIONS * PAIRED_FOLDS,
            "completed_timestamp": datetime.now(timezone.utc).isoformat(),
        }
    )
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")

