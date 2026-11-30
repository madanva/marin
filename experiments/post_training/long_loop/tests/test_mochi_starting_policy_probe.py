# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.long_loop.mochi_starting_policy_probe import compile_probe, generation_seed


def test_probe_compiles_against_pinned_campaign_memberships():
    plan = compile_probe()
    assert plan["status"] == "draft_not_executed"
    assert len(plan["campaign"]["development_candidates"]) == 7
    assert len(plan["campaign"]["development_sources"]) == 26
    assert set(plan["campaign"]["catalog_divergence"].values()) == {"Excluded", "Missing", "Pending"}
    assert plan["stages"]["canary"]["planned_attempts"] == 64
    assert plan["stages"]["development"]["planned_attempts"] == 6912
    assert plan["stages"]["prospective"]["planned_attempts"] == 2048
    assert all(not stage["launch_enabled"] for stage in plan["stages"].values())
    assert plan["runtime"]["training_inputs"] == []
    assert plan["runtime"]["optimizer_updates"] == 0
    assert plan["gates"]["require_native_source_preflight"]


def test_repeated_attempt_seeds_are_stable_and_distinct():
    namespace = "mochi-starting-policy-probe-v1"
    seeds = [generation_seed(namespace, "canary", "v3-mix-048", "prompt-17", index) for index in range(8)]
    assert seeds == [generation_seed(namespace, "canary", "v3-mix-048", "prompt-17", index) for index in range(8)]
    assert len(set(seeds)) == 8
    assert seeds != [generation_seed(namespace, "canary", "v3-mix-048", "prompt-18", index) for index in range(8)]
