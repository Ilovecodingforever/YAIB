"""Compare paired-evaluation metrics and test-patient assignments fold by fold."""

import argparse
import json
from pathlib import Path

import polars as pl


def _folds(root: Path):
    for repetition in range(5):
        for fold in range(5):
            yield repetition, fold, root / f"repetition_{repetition}" / f"fold_{fold}"


def _test_ids(path: Path) -> set:
    frame = pl.read_parquet(path)
    id_columns = [
        column
        for column in frame.columns
        if column not in {"seed", "repetition", "fold", "split", "reference_path", "reference_sha256"}
    ]
    if len(id_columns) != 1:
        raise ValueError(f"Could not identify one patient-ID column in {path}")
    return set(frame.filter(pl.col("split") == "test")[id_columns[0]].to_list())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Original training or Stage 1 paired run")
    parser.add_argument("candidate", type=Path, help="Stage 2 manifest-based paired run")
    args = parser.parse_args()
    compared = 0
    for repetition, fold, reference_dir in _folds(args.reference):
        candidate_dir = args.candidate / f"repetition_{repetition}" / f"fold_{fold}"
        reference_metrics = json.loads((reference_dir / "test_metrics.json").read_text())
        candidate_metrics = json.loads((candidate_dir / "test_metrics.json").read_text())
        for key in sorted(set(reference_metrics) & set(candidate_metrics)):
            if isinstance(reference_metrics[key], (int, float)) and isinstance(candidate_metrics[key], (int, float)):
                difference = abs(float(reference_metrics[key]) - float(candidate_metrics[key]))
                if difference > 1e-7:
                    raise SystemExit(
                        f"metric mismatch at repetition_{repetition}/fold_{fold}: {key} differs by {difference}"
                    )
        reference_ids = _test_ids(reference_dir / "split_manifest.parquet")
        candidate_ids = _test_ids(candidate_dir / "split_manifest.parquet")
        if reference_ids != candidate_ids:
            raise SystemExit(f"test-patient mismatch at repetition_{repetition}/fold_{fold}")
        compared += 1
    print(f"Compared {compared} folds: metrics and test-patient IDs match within tolerance.")


if __name__ == "__main__":
    main()
