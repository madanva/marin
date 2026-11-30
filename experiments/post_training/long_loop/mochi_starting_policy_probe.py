# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compile the draft Mochi starting-policy probe against the campaign pins."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import yaml

CAMPAIGN = Path(__file__).with_name("campaign")
SPEC = CAMPAIGN / "mochi-starting-policy-probe.yaml"
MAX_GENERATION_SEED = 2**31 - 1


def _candidate_sources(candidate_id: str, files: dict[str, str]) -> tuple[str, ...]:
    generation, separator, suffix = candidate_id.partition("-")
    if not separator or generation not in files:
        raise ValueError(f"Unsupported campaign candidate: {candidate_id}")
    path = CAMPAIGN / files[generation]
    expected_id = candidate_id if generation == "v3" else suffix
    with path.open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["mix_id"] == expected_id]
    if len(rows) != 1:
        raise ValueError(f"Expected one campaign row for {candidate_id}, found {len(rows)}")
    sources = tuple(rows[0]["sources"].split(";"))
    if len(sources) != int(rows[0]["k"]) or len(sources) != len(set(sources)):
        raise ValueError(f"Campaign row has invalid source membership: {candidate_id}")
    return sources


def generation_seed(namespace: str, stage: str, cohort: str, prompt_group: str, repetition: int) -> int:
    """Return the stable seed recorded for one repeated generation."""
    if repetition < 0:
        raise ValueError("Repetition must be non-negative")
    identity = "\0".join((namespace, stage, cohort, prompt_group, str(repetition)))
    return int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], "big") % MAX_GENERATION_SEED


def compile_probe(path: Path = SPEC) -> dict:
    """Validate the authored plan and resolve its campaign memberships."""
    document = yaml.safe_load(path.read_text())
    if document["status"] != "draft_not_executed":
        raise ValueError("The probe must remain a non-executed draft until its gates pass")
    runtime = document["runtime"]
    sampling = document["sampling"]
    if runtime["operation"] != "generation_only_evaluation" or runtime["optimizer_updates"] != 0:
        raise ValueError("The starting-policy probe must not train the policy")
    if runtime["training_inputs"]:
        raise ValueError("The starting-policy probe cannot bind training inputs")
    if runtime["eval_n_samples_per_prompt"] != sampling["attempts_per_prompt_group"]:
        raise ValueError("The runtime and sampling attempt counts disagree")
    retention = runtime["retention"]
    if not (
        retention["enabled"]
        and retention["required"]
        and retention["eval_sample_fraction"] == 1.0
        and set(retention["phases"]) == {"eval"}
        and retention["always_retain_failures"]
        and retention["always_retain_non_terminating"]
        and retention["always_retain_loops"]
    ):
        raise ValueError("The probe must retain every evaluation attempt and failure")
    prerequisites = document["prerequisites"]
    if prerequisites["trajectory_record_schema_version"] < 8:
        raise ValueError("The probe requires trajectory record schema version 8 or later")
    if set(prerequisites["required_fields"]) != {"loss_eligible", "baseline_eligible"}:
        raise ValueError("The probe requires exact loss and baseline eligibility")

    campaign = document["campaign"]
    candidates = campaign["development_candidates"]
    if len(candidates) != len(set(candidates)) or campaign["canary_candidate"] not in candidates:
        raise ValueError("Development candidates must be unique and include the canary")
    memberships = {candidate: _candidate_sources(candidate, campaign["candidate_files"]) for candidate in candidates}
    sources = sorted({source for members in memberships.values() for source in members})
    pins = json.loads((CAMPAIGN / campaign["source_pins"]).read_text())
    missing = sorted(set(sources) - set(pins["sources"]))
    if missing:
        raise ValueError(f"Development sources are absent from the pinned catalog: {missing}")
    catalog_status = {source: pins["sources"][source]["status"] for source in sources}

    attempts = sampling["attempts_per_prompt_group"]
    expected = {
        "canary": sampling["canary_prompt_groups"] * attempts,
        "development": (
            (len(sources) * sampling["source_prompt_groups"] + len(candidates) * sampling["mixture_prompt_groups"])
            * attempts
        ),
        "prospective": document["stages"]["prospective"]["mixture_count"] * sampling["mixture_prompt_groups"] * attempts,
    }
    for stage, count in expected.items():
        authored = document["stages"][stage]
        if authored["planned_attempts"] != count:
            raise ValueError(f"{stage} attempt count disagrees with the authored cohorts")
        if authored["launch_enabled"]:
            raise ValueError(f"{stage} cannot be launch-enabled in the draft")
    development = document["stages"]["development"]
    if development["source_count"] != len(sources) or development["mixture_count"] != len(candidates):
        raise ValueError("Development stage counts disagree with campaign membership")

    return {
        "schema": document["schema"],
        "status": document["status"],
        "name": document["name"],
        "version": document["version"],
        "starting_policy": document["starting_policy"],
        "campaign": {
            "reference": campaign["reference"],
            "canary_candidate": campaign["canary_candidate"],
            "development_candidates": {key: list(value) for key, value in memberships.items()},
            "development_sources": sources,
            "catalog_status": catalog_status,
            "catalog_divergence": {source: status for source, status in catalog_status.items() if status != "Available"},
        },
        "sampling": sampling,
        "runtime": runtime,
        "prerequisites": prerequisites,
        "stages": document["stages"],
        "gates": document["gates"],
        "spec_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_pins_sha256": hashlib.sha256((CAMPAIGN / campaign["source_pins"]).read_bytes()).hexdigest(),
        "candidate_sha256": pins["candidate_sha256"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the compiled probe manifest to this path")
    args = parser.parse_args()
    payload = json.dumps(compile_probe(), indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(payload)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
