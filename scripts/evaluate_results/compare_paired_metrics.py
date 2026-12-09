"""Compare paired-evaluation metrics and complete patient assignments fold by fold."""

import argparse
import json
import math
import sys
from numbers import Real
from pathlib import Path

import polars as pl


REQUIRED_METRICS = ("AUC", "PR", "loss")
REPETITIONS = 5
FOLDS = 5
DEFAULT_ATOL = 1e-6
DEFAULT_RTOL = 1e-5
_MANIFEST_METADATA = {"seed", "repetition", "fold", "split", "reference_path", "reference_sha256"}


def _folds(root: Path):
    for repetition in range(REPETITIONS):
        for fold in range(FOLDS):
            yield repetition, fold, root / f"repetition_{repetition}" / f"fold_{fold}"


def _fold_label(repetition: int, fold: int) -> str:
    return f"repetition_{repetition}/fold_{fold}"


def _read_metrics(path: Path) -> dict[str, float]:
    if not path.is_file():
        raise ValueError(f"missing metrics file: {path}")
    try:
        metrics = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read metrics file {path}: {error}") from error
    if not isinstance(metrics, dict):
        raise ValueError(f"metrics file is not a JSON object: {path}")
    values = {}
    for name in REQUIRED_METRICS:
        if name not in metrics:
            raise ValueError(f"metrics file {path} is missing required metric {name!r}")
        value = metrics[name]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
            raise ValueError(f"metric {name!r} in {path} must be finite and numeric")
        values[name] = float(value)
    return values


def _read_manifest(path: Path, repetition: int, fold: int) -> dict[str, set]:
    if not path.is_file():
        raise ValueError(f"missing split manifest: {path}")
    try:
        frame = pl.read_parquet(path)
    except Exception as error:
        raise ValueError(f"could not read split manifest {path}: {error}") from error
    required = {"seed", "repetition", "fold", "split"}
    if not required.issubset(frame.columns):
        raise ValueError(f"split manifest is missing metadata columns: {path}")
    id_columns = [column for column in frame.columns if column not in _MANIFEST_METADATA]
    if len(id_columns) != 1:
        raise ValueError(f"split manifest must contain exactly one patient-ID column: {path}")
    id_column = id_columns[0]
    for metadata in ("seed", "repetition", "fold"):
        values = frame.select(metadata).unique().to_series().to_list()
        if len(values) != 1 or values[0] is None:
            raise ValueError(f"split manifest has invalid {metadata} metadata: {path}")
    if int(frame["repetition"][0]) != repetition or int(frame["fold"][0]) != fold:
        raise ValueError(f"split manifest metadata does not match its path: {path}")
    if frame[id_column].null_count():
        raise ValueError(f"split manifest contains missing patient IDs: {path}")
    if set(frame["split"].unique().to_list()) != {"train", "val", "test"}:
        raise ValueError(f"split manifest must contain train, val, and test assignments: {path}")
    if frame.select(["split", id_column]).is_duplicated().any():
        raise ValueError(f"split manifest contains duplicate patient assignments: {path}")
    partitions = {
        split: set(frame.filter(pl.col("split") == split)[id_column].to_list())
        for split in ("train", "val", "test")
    }
    if any(
        not partitions[left].isdisjoint(partitions[right])
        for index, left in enumerate(("train", "val", "test"))
        for right in ("train", "val", "test")[index + 1 :]
    ):
        raise ValueError(f"split manifest assigns a patient to multiple partitions: {path}")
    return partitions


def compare_runs(
    reference: Path,
    candidate: Path,
    *,
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
) -> tuple[bool, str]:
    """Compare all expected folds, returning ``(passed, report)``."""
    if atol < 0 or rtol < 0:
        raise ValueError("atol and rtol must be non-negative")

    failures = []
    maximum = {metric: 0.0 for metric in REQUIRED_METRICS}
    compared = 0
    for repetition, fold, reference_dir in _folds(reference):
        label = _fold_label(repetition, fold)
        candidate_dir = candidate / f"repetition_{repetition}" / f"fold_{fold}"
        try:
            reference_metrics = _read_metrics(reference_dir / "test_metrics.json")
        except ValueError as error:
            failures.append(f"{label}: reference {error}")
            reference_metrics = None
        try:
            candidate_metrics = _read_metrics(candidate_dir / "test_metrics.json")
        except ValueError as error:
            failures.append(f"{label}: candidate {error}")
            candidate_metrics = None

        if reference_metrics is not None and candidate_metrics is not None:
            compared += 1
            for metric in REQUIRED_METRICS:
                difference = abs(reference_metrics[metric] - candidate_metrics[metric])
                maximum[metric] = max(maximum[metric], difference)
                if not math.isclose(reference_metrics[metric], candidate_metrics[metric], abs_tol=atol, rel_tol=rtol):
                    failures.append(f"{label}: metric {metric} differs by {difference:.12g}")

        try:
            reference_partitions = _read_manifest(reference_dir / "split_manifest.parquet", repetition, fold)
        except ValueError as error:
            failures.append(f"{label}: reference {error}")
            reference_partitions = None
        try:
            candidate_partitions = _read_manifest(candidate_dir / "split_manifest.parquet", repetition, fold)
        except ValueError as error:
            failures.append(f"{label}: candidate {error}")
            candidate_partitions = None
        if reference_partitions is not None and candidate_partitions is not None:
            for split in ("train", "val", "test"):
                if reference_partitions[split] != candidate_partitions[split]:
                    failures.append(f"{label}: {split} patient assignments differ")

    maximum_report = ", ".join(f"{metric}={maximum[metric]:.12g}" for metric in REQUIRED_METRICS)
    if failures:
        report = "FAIL: paired comparison failed\n" + "\n".join(f"- {failure}" for failure in failures)
        report += f"\nMaximum absolute differences: {maximum_report}"
        return False, report
    return True, f"PASS: compared {compared} folds; maximum absolute differences: {maximum_report}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Original training or Stage 1 paired run")
    parser.add_argument("candidate", type=Path, help="Stage 2 manifest-based paired run")
    parser.add_argument("--atol", type=float, default=DEFAULT_ATOL, help=f"Absolute tolerance (default: {DEFAULT_ATOL})")
    parser.add_argument("--rtol", type=float, default=DEFAULT_RTOL, help=f"Relative tolerance (default: {DEFAULT_RTOL})")
    args = parser.parse_args(argv)
    try:
        passed, report = compare_runs(args.reference, args.candidate, atol=args.atol, rtol=args.rtol)
    except (OSError, ValueError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print(report, file=sys.stdout if passed else sys.stderr)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
