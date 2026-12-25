"""Tests for the 6-World Equal-Budget Scientific Attribution Audit (§5 Deliverable 6)."""

from __future__ import annotations

from codas.core import attribution_benchmark


def test_six_world_equal_budget_attribution_audit():
    res = attribution_benchmark.run_six_world_attribution_audit(n_seeds=5, base_seed=2026)
    comp = res["overall_system_comparison"]
    bw = res["by_world"]

    # Equal budget invariants
    for sys_name in ("fixed_statistical_pipeline", "single_agent_scientist", "full_codas_architecture"):
        assert comp[sys_name]["total_episodes"] == 30
        assert comp[sys_name]["total_evaluator_calls"] <= 30 * 24

    # 1. Fixed statistical pipeline cannot synthesize hidden ratio constructs in World 2 or World 5/6
    assert bw["hidden_biological_signal_world"]["fixed_statistical_pipeline"]["total_valid_recoveries"] == 0

    # 2. Single-agent scientist recovers hidden constructs in World 2, BUT suffers high false claims in
    #    sensor_artifact_world and competing_explanations_world due to missing adversarial falsification!
    assert bw["hidden_biological_signal_world"]["single_agent_scientist"]["valid_recovery_rate"] >= 0.60
    assert bw["sensor_artifact_world"]["single_agent_scientist"]["total_false_claims"] > (
        bw["sensor_artifact_world"]["full_codas_architecture"]["total_false_claims"]
    )

    # 3. Full CoDaS architecture achieves high valid recovery across hidden/within-person/competing worlds
    #    while suppressing false discoveries across null, confounded, and sensor-artifact worlds!
    assert comp["full_codas_architecture"]["total_valid_recoveries"] > comp["fixed_statistical_pipeline"]["total_valid_recoveries"]
    assert comp["full_codas_architecture"]["total_false_claims"] < comp["single_agent_scientist"]["total_false_claims"]
    assert bw["null_world"]["full_codas_architecture"]["total_false_claims"] == 0
    assert bw["sensor_artifact_world"]["full_codas_architecture"]["total_false_claims"] == 0
