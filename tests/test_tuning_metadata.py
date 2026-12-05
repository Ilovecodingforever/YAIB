import json
import sqlite3

import pytest

pytest.importorskip("gin")
pytest.importorskip("optuna")
pytest.importorskip("skopt")

from icu_benchmarks.models.utils import ensure_tuning_metadata
from icu_benchmarks.tuning.hyperparameters import _record_tuning_metadata


def write_study(path, values):
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE trials (trial_id INTEGER PRIMARY KEY, state TEXT)")
    connection.execute("CREATE TABLE trial_params (trial_id INTEGER, param_name TEXT, param_value TEXT)")
    connection.execute("CREATE TABLE trial_values (trial_id INTEGER, value REAL)")
    for trial_id, value in enumerate(values):
        connection.execute("INSERT INTO trials VALUES (?, 'COMPLETE')", (trial_id,))
        connection.execute("INSERT INTO trial_params VALUES (?, 'learning_rate', ?)", (trial_id, str(0.01 * (trial_id + 1))))
        connection.execute("INSERT INTO trial_values VALUES (?, ?)", (trial_id, value))
    connection.commit()
    connection.close()


def test_metadata_records_current_tuning_and_selected_parameters(tmp_path):
    run = tmp_path / "run"
    run.mkdir()

    @_record_tuning_metadata
    def fake_tuning(do_tune, data_dir, log_dir, checkpoint=None):
        write_study(log_dir / "hyperparameter_tuning_logs.db", [0.4, 0.2])

    fake_tuning(True, tmp_path, run)
    metadata = json.loads((run / "tuning_metadata.json").read_text())
    assert metadata["hyperparameter_source"] == "current_run_tuning"
    assert metadata["tuning_status"] == "completed"
    assert metadata["trial_count"] == metadata["completed_trials"] == 2
    assert metadata["selected_hyperparameters"] == {"learning_rate": 0.02}


def test_metadata_distinguishes_random_sampling_reuse_and_failure(tmp_path):
    random_run = tmp_path / "random"
    random_run.mkdir()

    @_record_tuning_metadata
    def random_sampling(do_tune, data_dir, log_dir, checkpoint=None):
        write_study(log_dir / "hyperparameter_tuning_logs.db", [0.0])

    random_sampling(False, tmp_path, random_run)
    assert json.loads((random_run / "tuning_metadata.json").read_text())["hyperparameter_source"] == "random_sampling"

    checkpoint = tmp_path / "checkpoint.db"
    write_study(checkpoint, [0.4, 0.2])
    reused_run = tmp_path / "reused"
    reused_run.mkdir()

    @_record_tuning_metadata
    def checkpoint_loading(do_tune, data_dir, log_dir, checkpoint=None):
        return None

    checkpoint_loading(False, tmp_path, reused_run, checkpoint=checkpoint)
    assert json.loads((reused_run / "tuning_metadata.json").read_text())["hyperparameter_source"] == "reused_tuned"

    failed_run = tmp_path / "failed"
    failed_run.mkdir()

    @_record_tuning_metadata
    def failed_tuning(do_tune, data_dir, log_dir, checkpoint=None):
        raise RuntimeError("synthetic failure")

    try:
        failed_tuning(True, tmp_path, failed_run)
    except RuntimeError:
        pass
    assert json.loads((failed_run / "tuning_metadata.json").read_text())["tuning_status"] == "failed"


def test_training_fallback_metadata_is_unknown_and_non_destructive(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    ensure_tuning_metadata(run)
    first = (run / "tuning_metadata.json").read_text()
    ensure_tuning_metadata(run)
    assert (run / "tuning_metadata.json").read_text() == first
    assert json.loads(first)["hyperparameter_source"] == "unknown"
