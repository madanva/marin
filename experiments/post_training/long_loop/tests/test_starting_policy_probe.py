# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, materialized_config
from rolloutengine.models import RolloutLimits, TaskRolloutSpec
from rolloutengine.test_support import arithmetic_task

from experiments.post_training.long_loop import starting_policy_probe as probe_module
from experiments.post_training.long_loop.campaign_data import load_mix
from experiments.post_training.long_loop.starting_policy_probe import (
    ATTEMPTS_PER_GROUP,
    EXPECTED_SOURCE_COUNT,
    MIX_ID,
    ProbeSelection,
    _probe_config,
    select_probe_groups,
    starting_policy_probe,
)


def _row(task_id: str, source: str) -> dict:
    task = arithmetic_task().model_copy(update={"id": task_id})
    rollout = TaskRolloutSpec(
        task=task,
        harness="test",
        task_machine=None,
        verifier_machine=None,
        limits=RolloutLimits(
            max_turns=None,
            max_total_tokens=None,
            model_turn_timeout=None,
            tool_turn_timeout=None,
            total_turn_timeout=None,
            attempt_timeout=None,
            verifier_timeout=None,
            cleanup_timeout=1,
        ),
    )
    return {
        "task_spec": task.model_dump_json(),
        "task_rollout_spec": rollout.model_dump_json(),
        "teacher_route": source,
    }


def test_probe_selection_is_balanced_deterministic_and_content_addressed(tmp_path):
    pool = tmp_path / "pool"
    pool.mkdir()
    files, training_files = {}, {}
    for index, label in enumerate(("agentic-source", "reasoning-source")):
        relative = f"source-{index}/train.parquet"
        path = pool / relative
        path.parent.mkdir()
        rows = [_row(f"{label}-b", label), _row(f"{label}-a", label)]
        for row in rows:
            row[f"source_{index}_metadata"] = "retained"
        pq.write_table(pa.Table.from_pylist(rows), path)
        files[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        training_files[label] = relative
    manifest = {
        "mix": {
            "id": MIX_ID,
            "candidates_sha256": "a" * 64,
            "catalog_sha256": "b" * 64,
        },
        "training_files": training_files,
        "files": files,
        "routes": {"agentic-source": "agentic", "reasoning-source": "nonagentic"},
    }
    payload = json.dumps(manifest).encode()
    (pool / "manifest.json").write_bytes(payload)
    model = tmp_path / "model"
    model.mkdir()
    config_payload = b"{}"
    export_payload = json.dumps({"request": {"config": {"checkpoint": "/checkpoints/step-2100"}}}).encode()
    (model / "config.json").write_bytes(config_payload)
    (model / "export-manifest.json").write_bytes(export_payload)

    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    arguments = {
        "pool_uri": str(pool),
        "mix_id": MIX_ID,
        "candidates_sha256": "a" * 64,
        "catalog_sha256": "b" * 64,
        "source_labels": tuple(training_files),
        "model_uri": str(model),
        "model_step": 2100,
        "model_export_manifest_sha256": hashlib.sha256(export_payload).hexdigest(),
        "model_config_sha256": hashlib.sha256(config_payload).hexdigest(),
    }
    select_probe_groups(output=str(first), **arguments)
    select_probe_groups(output=str(second), **arguments)

    first_receipt = json.loads((first / "selection.json").read_text())
    second_receipt = json.loads((second / "selection.json").read_text())
    assert first_receipt == second_receipt
    assert first_receipt["task_groups"] == 2
    assert first_receipt["planned_attempts"] == 2 * ATTEMPTS_PER_GROUP
    assert {row["source"] for row in first_receipt["selections"]} == set(training_files)
    assert {row["route"] for row in first_receipt["selections"]} == {"agentic", "nonagentic"}
    assert (first / "probe.parquet").read_bytes() == (second / "probe.parquet").read_bytes()
    assert {"source_0_metadata", "source_1_metadata"} <= set(pq.read_schema(first / "probe.parquet").names)


def test_probe_config_is_generation_only_and_retains_every_attempt():
    mix = load_mix(MIX_ID)
    config, plan, execution = _probe_config(mix)
    assert len(mix.sources) == EXPECTED_SOURCE_COUNT
    assert "entrypoint" not in config
    assert config["data"]["train_data"] == []
    assert config["data"]["shuffle"] is False
    assert config["trainer"]["callbacks"] == []
    assert config["trainer"]["evaluation_runner"] == "task"
    assert config["generator"]["eval_n_samples_per_prompt"] == ATTEMPTS_PER_GROUP
    assert plan.n_samples_per_prompt == ATTEMPTS_PER_GROUP
    retention = config["generator"]["trajectory_retention"]
    assert retention["phases"] == ["eval"]
    assert retention["required"] is True
    assert retention["eval_sample_fraction"] == 1.0
    assert retention["max_bytes_per_step"] is None
    assert retention["max_bytes_per_run"] is None
    assert len({execution}) == 1
    serialized = yaml.safe_dump(config)
    assert "optimizer_steps" not in serialized


def test_probe_graph_has_no_training_or_export_path(monkeypatch, tmp_path):
    mix = load_mix(MIX_ID)
    data = ArtifactStep.adopt("tests/mochi-probe/data", "2026.12.01.1", source=str(tmp_path), kind=Artifact)
    monkeypatch.setattr(
        probe_module,
        "probe_selection",
        lambda _mix: ProbeSelection(data, tuple(sorted(mix.sources))),
    )
    step = starting_policy_probe()
    run = materialized_config(step, str(tmp_path / "artifacts"))
    launch = yaml.safe_load(run.launch_config_yaml)
    assert launch["skyrl"]["entrypoint"] == "generate"
    assert launch["inputs"]["train_data"] == []
    assert launch["inputs"]["validation_data"][0]["relative_path"] == "probe.parquet"
    assert launch["skyrl"]["generator"]["trajectory_retention"]["eval_sample_fraction"] == 1.0
    assert run.export_hf is False
