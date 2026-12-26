"""Synthetic stress test only. No AoU inputs, model calls or data access.
Compare all passing constructs with a single ranked lead and abstention.
The same generator was inspected in development. This cannot establish novelty.
"""
import json
import numpy as np
from scipy import stats
from codas.core.attribution_benchmark import WORLDS, _evaluate_three_systems_once, _generate_world_dataset, _build_candidate_pool


def slopes(frame, name):
    # Each person contributes one mean cross-product to the replication test.
    cols = [name,"outcome_y"]
    centered = frame[cols] - frame.groupby("person_index")[cols].transform("mean")
    cross = centered.prod(axis=1).groupby(frame.person_index).mean().to_numpy()
    return stats.ttest_1samp(cross,0.0)


def audit(reps=12, seed=480100):
    summary = {}
    for world_idx, world in enumerate(WORLDS):
        counts = {"episodes":reps,"passing_candidates":0,"off_target_candidates":0,
                  "any_off_target":0,"any_target":0,"lead_replicated":0,
                  "lead_on_target":0,"lead_off_target":0,"abstain":0}
        for rep in range(reps):
            key = seed + 100 * world_idx + rep
            result = _evaluate_three_systems_once(world,np.random.default_rng(key))["full_codas_architecture"]
            names = result["claimed_discoveries"]
            # Lock first survivor by development screen order, without consulting the oracle.
            lead = names[0] if names else None
            replicated = False
            if lead:
                dev,_ = _generate_world_dataset(world,np.random.default_rng(key))
                fresh,_ = _generate_world_dataset(world,np.random.default_rng(key + 100000))
                old = slopes(_build_candidate_pool(dev)[0], lead)
                new = slopes(_build_candidate_pool(fresh)[0], lead)
                replicated = new.pvalue < .05 and old.statistic * new.statistic > 0
            # The benchmark oracle is used only for scoring.
            _,truth = _generate_world_dataset(world,np.random.default_rng(key))
            targets = set(truth["true_valid_within_person_constructs"])
            counts["passing_candidates"] += len(names)
            counts["off_target_candidates"] += len(set(names)-targets)
            counts["any_off_target"] += int(bool(set(names)-targets))
            counts["any_target"] += int(bool(set(names)&targets))
            counts["lead_replicated"] += int(replicated)
            counts["lead_on_target"] += int(replicated and lead in targets)
            counts["lead_off_target"] += int(replicated and lead not in targets)
            counts["abstain"] += int(not replicated)
        summary[world] = counts
    return {"scope":"synthetic deterministic proxy only; independent draws from the same known generator",
            "rule":"first surviving development candidate, same signed within-person covariance on fresh draw, two-sided p<.05. Residuals recalculated per sample.",
            "seed":seed, "worlds":summary,
            "total":{k:sum(v[k] for v in summary.values()) for k in counts}}


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
