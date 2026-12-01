# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Outcome-free starting-policy probe for the Mochi RL data campaign."""

import copy
import dataclasses
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import click
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from fray.types import ResourceConfig
from marin.execution.lazy import OUT, ArtifactStep, StepContext, apply, materialized_config
from marin.execution.remote import remote
from marin.rl.cli import rl_build_options
from marin.rl.skyrl import (
    ArtifactDataSource,
    ArtifactHfModel,
    IrisSkyRLExecution,
    SkyRLGenerationPlan,
    SkyRLRetentionPolicy,
    SkyRLRun,
    SkyRLSpec,
    SkyRLTopology,
    _materialize_role_plan_config,
    skyrl_step,
)
from marin.training.training import LevanterCheckpoint
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.timing import Duration
from rolloutengine.models import TaskRolloutSpec

from experiments.post_training.long_loop.campaign import campaign_round
from experiments.post_training.long_loop.campaign_data import CampaignMix, load_mix

PROBE_NAME = "rl-data-campaign/starting-policy-probe/v2-mix-043"
PROBE_VERSION = "2026.12.01.1"
MIX_ID = "v2-mix-043"
POOL_VERSION = "2026.11.26.534"
POOL_URI = (
    "s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop/" "rl-data-campaign/v2-mix-043/pools/2026.11.26.534"
)
OUTPUT_PREFIX = "s3://marin-us-east-08a/marin/users/vmadan/mochi-starting-policy-probe"
MODEL_URI = (
    "s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop/"
    "long-loop-mochi-sft-exp3-v5-bankadam-128/sft/2026.11.24.128/exports/step-2100"
)
MODEL_STEP = 2100
MODEL_EXPORT_MANIFEST_SHA256 = "b4b8316a9b74556543e2eb4ed433436e31dd0d9b93c1f888d3ee0cd3b2ee01b1"
MODEL_CONFIG_SHA256 = "1a05f3dbaddd2c1aa28064dc0d4140d53d80cf5c25a7c8418b0e013c91b1a43e"
TOKENIZER_URI = "marin-community/marin-tokenizer-tools"
TOKENIZER_REVISION = "3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09"
ATTEMPTS_PER_GROUP = 8
EXPECTED_SOURCE_COUNT = 8
SELECTION_SEED = 20261126


@dataclass(frozen=True)
class ProbeSelection:
    data: ArtifactStep
    source_labels: tuple[str, ...]


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _copy_and_hash(source: StoragePath, destination: Path) -> str:
    digest = hashlib.sha256()
    with source.open("rb") as input_stream, destination.open("wb") as output_stream:
        while chunk := input_stream.read(8 * 1024 * 1024):
            digest.update(chunk)
            output_stream.write(chunk)
    return digest.hexdigest()


def _selected_row(path: Path, label: str) -> tuple[dict, dict]:
    selected: tuple[str, str, dict] | None = None
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
        for row in batch.to_pylist():
            rollout = TaskRolloutSpec.model_validate_json(row["task_rollout_spec"])
            identity = hashlib.sha256(
                f"{SELECTION_SEED}\0{label}\0{rollout.task.id}\0{row['task_rollout_spec']}".encode()
            ).hexdigest()
            candidate = (identity, rollout.task.id, row)
            if selected is None or candidate[:2] < selected[:2]:
                selected = candidate
    if selected is None:
        raise ValueError(f"Prepared pool source is empty: {label}")
    identity, task_id, row = selected
    return row, {
        "source": label,
        "task_id": task_id,
        "selection_sha256": identity,
        "task_rollout_spec_sha256": _sha256_bytes(row["task_rollout_spec"].encode()),
        "teacher_route": row.get("teacher_route"),
    }


def select_probe_groups(
    *,
    output: str,
    pool_uri: str,
    mix_id: str,
    candidates_sha256: str,
    catalog_sha256: str,
    source_labels: tuple[str, ...],
    model_uri: str,
    model_step: int,
    model_export_manifest_sha256: str,
    model_config_sha256: str,
) -> None:
    """Verify regional inputs and select one deterministic task group per source."""
    for name, expected in (
        ("export-manifest.json", model_export_manifest_sha256),
        ("config.json", model_config_sha256),
    ):
        observed = _sha256_bytes((StoragePath(model_uri) / name).read_bytes())
        if observed != expected:
            raise ValueError(f"Pinned starting policy {name} changed")
    producer = json.loads((StoragePath(model_uri) / "export-manifest.json").read_bytes())
    if not producer["request"]["config"]["checkpoint"].endswith(f"/step-{model_step}"):
        raise ValueError("Starting-policy export does not come from the pinned SFT step")

    manifest_payload = (StoragePath(pool_uri) / "manifest.json").read_bytes()
    manifest = json.loads(manifest_payload)
    observed_manifest_sha256 = _sha256_bytes(manifest_payload)
    if manifest["mix"]["id"] != mix_id:
        raise ValueError("Prepared pool belongs to a different campaign mixture")
    if manifest["mix"]["candidates_sha256"] != candidates_sha256:
        raise ValueError("Prepared pool candidate definition changed")
    if manifest["mix"]["catalog_sha256"] != catalog_sha256:
        raise ValueError("Prepared pool catalog binding changed")
    if tuple(sorted(manifest["training_files"])) != tuple(sorted(source_labels)):
        raise ValueError("Prepared pool source membership changed")

    rows, selections, source_files = [], [], {}
    with tempfile.TemporaryDirectory() as directory:
        for label in sorted(source_labels):
            relative_path = manifest["training_files"][label]
            source = StoragePath(pool_uri) / relative_path
            local = Path(directory) / f"{len(rows)}.parquet"
            observed = _copy_and_hash(source, local)
            expected = manifest["files"][relative_path]
            if observed != expected:
                raise ValueError(f"Prepared source changed: {label}")
            row, receipt = _selected_row(local, label)
            receipt["route"] = manifest["routes"][label]
            rows.append(row)
            selections.append(receipt)
            source_files[label] = {"path": relative_path, "sha256": observed}

    table = pa.concat_tables([pa.Table.from_pylist([row]) for row in rows], promote_options="permissive")
    destination = StoragePath(output)
    with tempfile.NamedTemporaryFile(suffix=".parquet") as local_output:
        pq.write_table(table, local_output.name, compression="zstd")
        payload = Path(local_output.name).read_bytes()
    (destination / "probe.parquet").write_bytes(payload)
    receipt = {
        "format": "mochi_starting_policy_probe_selection_v1",
        "campaign_mix": mix_id,
        "pool_uri": pool_uri,
        "pool_manifest_sha256": observed_manifest_sha256,
        "candidate_definition_sha256": manifest["mix"]["candidates_sha256"],
        "catalog_sha256": manifest["mix"]["catalog_sha256"],
        "selection_seed": SELECTION_SEED,
        "task_groups": len(rows),
        "attempts_per_group": ATTEMPTS_PER_GROUP,
        "planned_attempts": len(rows) * ATTEMPTS_PER_GROUP,
        "source_files": source_files,
        "selections": selections,
        "probe_parquet_sha256": _sha256_bytes(payload),
    }
    (destination / "selection.json").write_text(json.dumps(receipt, indent=2, sort_keys=True))


def probe_selection(mix: CampaignMix) -> ProbeSelection:
    labels = tuple(sorted(mix.sources))
    data = apply(
        f"{PROBE_NAME}/selection",
        remote(
            select_probe_groups,
            resources=ResourceConfig.with_cpu(cpu=8, ram="64GB", disk="256GB"),
            timeout=Duration.from_hours(2),
        ),
        version=PROBE_VERSION,
        output=OUT,
        pool_uri=POOL_URI,
        mix_id=mix.id,
        candidates_sha256=mix.candidates_sha256,
        catalog_sha256=mix.catalog_sha256,
        source_labels=labels,
        model_uri=MODEL_URI,
        model_step=MODEL_STEP,
        model_export_manifest_sha256=MODEL_EXPORT_MANIFEST_SHA256,
        model_config_sha256=MODEL_CONFIG_SHA256,
    )
    return ProbeSelection(data, labels)


def _probe_config(mix: CampaignMix) -> tuple[dict, SkyRLGenerationPlan, IrisSkyRLExecution]:
    campaign = campaign_round(mix, POOL_VERSION, max_steps=50)
    config = copy.deepcopy(campaign.rl.recipe)
    config.pop("entrypoint", None)
    config["data"].update(shuffle=False, train_data=[], val_data=[])
    config["trainer"].update(
        evaluation_runner="task",
        eval_interval=1,
        eval_batch_size=EXPECTED_SOURCE_COUNT,
        resume_mode="none",
        logger="console",
    )
    config["trainer"]["callbacks"] = []
    config["generator"].update(
        eval_n_samples_per_prompt=ATTEMPTS_PER_GROUP,
        n_samples_per_prompt=ATTEMPTS_PER_GROUP,
        num_inference_engines=1,
        inference_engine_tensor_parallel_size=1,
        inference_engine_pipeline_parallel_size=1,
        inference_engine_data_parallel_size=16,
        inference_engine_expert_parallel_size=16,
    )
    config["generator"]["trajectory_retention"] = {
        **config["generator"]["trajectory_retention"],
        "enabled": True,
        "required": True,
        "phases": ["eval"],
        "sample_fraction": 0.0,
        "eval_sample_fraction": 1.0,
        "sample_count_per_step": 0,
        "always_retain_failures": True,
        "always_retain_non_terminating": True,
        "always_retain_loops": True,
        "max_bytes_per_step": None,
        "max_bytes_per_run": None,
    }
    plan = SkyRLGenerationPlan(
        gpus_per_node=4,
        num_inference_engines=1,
        inference_engine_tensor_parallel_size=1,
        inference_engine_pipeline_parallel_size=1,
        inference_engine_data_parallel_size=16,
        inference_engine_expert_parallel_size=16,
        n_samples_per_prompt=ATTEMPTS_PER_GROUP,
    )
    _materialize_role_plan_config(config, plan)
    execution_values = {
        **campaign.rl.execution,
        "required_env_vars": tuple(campaign.rl.execution.get("required_env_vars", ())),
        "coordinator_secret_sources": tuple(
            tuple(binding) for binding in campaign.rl.execution.get("coordinator_secret_sources", ())
        ),
        "excluded_nvlink_domains": tuple(campaign.rl.execution.get("excluded_nvlink_domains", ())),
    }
    execution = dataclasses.replace(
        IrisSkyRLExecution(**execution_values),
        cpu=64,
        memory="512GiB",
        disk="1TB",
        coordinator_name=f"mochi-starting-policy-probe-{PROBE_VERSION}",
        role_topology=None,
        job_timeout_seconds=24 * 3600,
    )
    return config, plan, execution


def starting_policy_probe() -> ArtifactStep[SkyRLRun]:
    mix = load_mix(MIX_ID)
    if len(mix.sources) != EXPECTED_SOURCE_COUNT:
        raise ValueError("The probe requires the frozen eight-source campaign mixture")
    selection = probe_selection(mix)
    config, plan, execution = _probe_config(mix)
    model = ArtifactHfModel(
        ArtifactStep.adopt(f"{PROBE_NAME}/model", PROBE_VERSION, source=MODEL_URI, kind=LevanterCheckpoint),
        tokenizer_uri=TOKENIZER_URI,
        tokenizer_revision=TOKENIZER_REVISION,
        relative_path="",
    )
    step = skyrl_step(
        SkyRLSpec(
            name=PROBE_NAME,
            version=PROBE_VERSION,
            config_yaml=yaml.safe_dump(config),
            model=model,
            train_data=(),
            validation_data=(ArtifactDataSource(selection.data, relative_path="probe.parquet"),),
            topology=SkyRLTopology(
                num_nodes=plan.num_nodes,
                gpus_per_node=plan.gpus_per_node,
                gpu_variant="GB200",
                role_plan=plan,
            ),
            retention=SkyRLRetentionPolicy(resume_checkpoint_count=-1, temporary_storage_ttl_days=14),
            seed=SELECTION_SEED,
        ),
        execution,
        export_hf=False,
    )
    original = step.build_config

    def build_config(ctx: StepContext):
        run = original(ctx)
        launch = yaml.safe_load(run.launch_config_yaml)
        locator = launch["inputs"]["model"]
        launch["skyrl"]["generator"]["trajectory_retention"].update(
            model_path=locator["uri"],
            model_source_identity=locator["identity"],
            model_checkpoint_step=MODEL_STEP,
        )
        return replace(run, launch_config_yaml=yaml.safe_dump(launch))

    step = replace(step, build_config=build_config)
    return replace(step, expected_fingerprint=step.fingerprint())


def write_plan(output: Path) -> ArtifactStep[SkyRLRun]:
    """Write the strictly composed launch document without submitting compute."""
    mix = load_mix(MIX_ID)
    step = starting_policy_probe()
    output.mkdir(parents=True, exist_ok=True)
    run = materialized_config(step, OUTPUT_PREFIX)
    (output / "launch.yaml").write_text(run.launch_config_yaml)
    (output / "plan.json").write_text(
        json.dumps(
            {
                "format": "mochi_starting_policy_probe_v1",
                "campaign_mix": MIX_ID,
                "pool_uri": POOL_URI,
                "pool_version": POOL_VERSION,
                "candidate_definition_sha256": mix.candidates_sha256,
                "catalog_sha256": mix.catalog_sha256,
                "model_uri": MODEL_URI,
                "model_step": MODEL_STEP,
                "model_export_manifest_sha256": MODEL_EXPORT_MANIFEST_SHA256,
                "model_config_sha256": MODEL_CONFIG_SHA256,
                "task_groups": EXPECTED_SOURCE_COUNT,
                "attempts_per_group": ATTEMPTS_PER_GROUP,
                "planned_attempts": EXPECTED_SOURCE_COUNT * ATTEMPTS_PER_GROUP,
                "optimizer_steps": 0,
                "model_exports": 0,
                "trajectory_record_schema_version": 8,
            },
            indent=2,
        )
    )
    return step


@click.command(help=__doc__)
@click.option("--validation-output", type=click.Path(path_type=Path), required=True)
@rl_build_options
def main(validation_output: Path) -> ArtifactStep[SkyRLRun]:
    """Compose the frozen probe and optionally submit it through Marin's native runner."""
    configure_coreweave_s3()
    os.environ.update(MARIN_PREFIX=OUTPUT_PREFIX, MARIN_TEMP_PREFIX="s3://marin-us-east-08a/tmp")
    return write_plan(validation_output)


if __name__ == "__main__":
    main()
