"""Audit raw pilot logs; missing or failed runs remain explicitly incomplete."""

import json
from pathlib import Path
from typing import Any

import numpy as np


# JSONL path -> ordered event dictionaries, or empty evidence when no log exists.
def read_events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    text = path.read_text()
    lines = text.splitlines()
    if text and not text.endswith("\n"):
        lines = lines[:-1]
    return [json.loads(line) for line in lines if line.strip()]


# Evaluation directory -> actual policy-control counts and actions executed before round completion.
def evaluate_evidence(directory: Path, publication: str) -> dict[str, Any]:
    controls = read_events(directory / "control.jsonl")
    controls = [event for event in controls if event["publication_condition"] == publication]
    reasoning = read_events(directory / "ipc/system2/events.jsonl")
    end_times = {}
    starts = {}
    for event in reasoning:
        if event["event"] == "round_start":
            starts[(event["episode_id"], event["round_id"])] = event["wall_time"] + event.get("clock_uncertainty_seconds", 0.0)
        if event["event"] == "discard_reset":
            end_times[(event["episode_id"], event["round_id"])] = event["wall_time"] - event.get("clock_uncertainty_seconds", 0.0)
        if event["event"] == "snapshot" and (event["reasoning_finished"] or event["truncated"]):
            end_times[(event["episode_id"], event["round_id"])] = event["publish_wall_time"] - event.get("clock_uncertainty_seconds", 0.0)
    policy_steps = 0
    prefix_steps = 0
    controls_during_reasoning = 0
    successes = {}
    causal = True
    latencies = []
    snapshot_ages = []
    lateness = []
    action_values_finite = True
    for event in controls:
        lateness.append(event["deadline_lateness_seconds"])
        action_values_finite = action_values_finite and bool(np.isfinite(event["action"]).all())
        if any(key[0] == event["episode_id"] and start <= event["execute_wall_time"] < end_times.get(key, float("inf"))
               for key, start in starts.items()):
            controls_during_reasoning += 1
        successes[event["episode_id"]] = successes.get(event["episode_id"], False) or event["official_success"]
        prediction = event["prediction"]
        if prediction is None:
            continue
        policy_steps += 1
        latencies.append(event["execute_wall_time"] - prediction["observation_wall_time"])
        causal = causal and prediction["episode_id"] == event["episode_id"]
        causal = causal and prediction["observation_step"] < event["step"]
        causal = causal and prediction["finish_wall_time"] <= event["execute_wall_time"]
        snapshot = prediction["snapshot"]
        if snapshot is None:
            continue
        snapshot_ages.append(prediction["snapshot_sim_age_seconds"])
        causal = causal and snapshot["episode_id"] == event["episode_id"]
        causal = causal and snapshot["publish_wall_time"] <= prediction["start_wall_time"]
        causal = causal and snapshot["observation_step"] <= prediction["observation_step"]
        key = (snapshot["episode_id"], snapshot["round_id"])
        if snapshot["prefix_length"] and not snapshot["reasoning_finished"] and event["execute_wall_time"] < end_times.get(key, float("inf")):
            prefix_steps += 1
    return {"control_steps": len(controls), "policy_control_steps": policy_steps,
            "fallback_steps": len(controls) - policy_steps,
            "reasoner_failed": (directory / "ipc/system2/failed.json").exists(),
            "causal_metadata_valid": causal, "actions_before_reasoning_end": prefix_steps,
            "action_values_finite": action_values_finite,
            "controls_during_reasoning": controls_during_reasoning,
            "official_successes": sum(successes.values()), "episodes": len(successes),
            "latency_p50_p95_seconds": np.percentile(latencies, [50, 95]).tolist() if latencies else None,
            "snapshot_age_p50_p95_seconds": np.percentile(snapshot_ages, [50, 95]).tolist() if snapshot_ages else None,
            "deadline_lateness_p50_p95_seconds": np.percentile(lateness, [50, 95]).tolist() if lateness else None,
            "realtime_20hz_met": bool(lateness) and max(lateness) < 0.05,
            "runtime_acceptance_exists": (directory / "runtime_acceptance.json").exists(),
            "result_file_exists": (directory / "result.json").exists()}


# Eight training/evaluation artifacts -> explicit requirement audit and compact per-run results.
def main() -> None:
    config = json.loads(Path("configs/pilot.json").read_text())
    rows = []
    for seed in config["seeds"]:
        for condition in config["conditions"]:
            name = f"{condition}_seed{seed}"
            directory = Path("work_dirs/runs") / name
            updates = read_events(directory / "metrics.jsonl")
            steps = [row["optimizer_step"] for row in updates]
            conditioned = sum(row["condition_available"] for row in updates)
            evaluation = evaluate_evidence(Path("work_dirs/evaluation") / name, condition)
            training_result = json.loads((directory / "training_result.json").read_text()) if (directory / "training_result.json").exists() else {}
            run_config = json.loads((directory / "config.json").read_text()) if (directory / "config.json").exists() else {}
            actor_log = Path("work_dirs/evaluation") / name / "actor.log"
            actor_lines = actor_log.read_text().splitlines() if actor_log.exists() else []
            loaded = json.loads(actor_lines[0]) if actor_lines and actor_lines[0].startswith('{"event": "checkpoint_loaded"') else {}
            row = {"run": name, "condition": condition, "seed": seed,
                   "optimizer_updates": len(updates), "conditioned_updates": conditioned,
                   "updates_contiguous": steps == list(range(1, len(updates) + 1)),
                   "normal_batch_valid": bool(updates) and all(item["effective_batch_size"] == item["samples"] == len(item["sample_provenance"]) == config["effective_batch_size_per_run"] for item in updates),
                   "normal_config_matched": all(run_config.get(key) == value for key, value in config.items()),
                   "evaluated_checkpoint_step": loaded.get("optimizer_step", 0),
                   "losses_finite": bool(updates) and all(np.isfinite(item["loss"]) and np.isfinite(item["gradient_norm"]) for item in updates),
                   "checkpoint_exists": (directory / "checkpoint.pkl").exists(), "evaluation": evaluation}
            row["checkpoint_step"] = training_result.get("checkpoint_step", 0)
            row["runtime_gate_passed"] = (
                row["updates_contiguous"] and row["losses_finite"] and row["normal_batch_valid"]
                and row["normal_config_matched"] and row["evaluated_checkpoint_step"] >= config["runtime_acceptance_updates"]
                and row["checkpoint_exists"] and row["checkpoint_step"] >= config["runtime_acceptance_updates"]
                and (evaluation["result_file_exists"] or evaluation["runtime_acceptance_exists"]) and evaluation["causal_metadata_valid"]
                and not evaluation["reasoner_failed"]
                and evaluation["action_values_finite"]
                and evaluation["policy_control_steps"] >= config["minimum_simulation_control_steps"]
            )
            row["conditioning_gate_passed"] = condition == "A" or conditioned > 0
            row["run_gate_passed"] = row["runtime_gate_passed"] and row["conditioning_gate_passed"]
            rows.append(row)
    paired = {str(seed): evaluate_evidence(Path(f"work_dirs/evaluation/D_seed{seed}"), "E") for seed in config["seeds"]}
    pair_checks = {}
    for seed in config["seeds"]:
        path = Path(f"work_dirs/evaluation/D_seed{seed}/progress.json")
        episodes = json.loads(path.read_text())["episodes"] if path.exists() else []
        pairs = list(zip(episodes[::2], episodes[1::2]))
        starts = read_events(path.parent / "ipc/system2/events.jsonl")
        rounds = {}
        for event in starts:
            if event["event"] == "round_start":
                rounds.setdefault(event["episode_id"], []).append(event)
        anchors_equal = bool(pairs)
        for left, right in pairs:
            left_rounds = rounds.get(left["episode_id"], [])
            right_rounds = rounds.get(right["episode_id"], [])
            single_round = len(left_rounds) == len(right_rounds) == 1
            anchors_equal = anchors_equal and single_round
            if single_round:
                a, b = left_rounds[0], right_rounds[0]
                anchors_equal = anchors_equal and a["observation_step"] == b["observation_step"] == 0
                anchors_equal = anchors_equal and all(key in a and a[key] == b.get(key) for key in (
                    "sampling_seed", "observation_image_sha256", "observation_wrist_sha256"))
        pair_checks[str(seed)] = {"completed_pairs": len(pairs), "initial_states_equal": bool(pairs) and all(
            left["publication_condition"] == "D" and right["publication_condition"] == "E"
            and "initial" in left and left["initial"] == right.get("initial") for left, right in pairs),
            "single_round_anchor_schedule_verified": anchors_equal,
            "scope": "Completed pairs must each have one reasoning round anchored at step 0; additional rounds require a separate schedule audit."}
    report = {"runs": rows, "E_evaluation": paired, "D_E_initial_state_audit": pair_checks,
              "eight_runtime_gates_passed": all(row["runtime_gate_passed"] for row in rows),
              "eight_run_gates_passed": all(row["run_gate_passed"] for row in rows),
              "paired_E_runtime_gates_passed": all(value["policy_control_steps"] >= config["minimum_simulation_control_steps"]
                  and value["causal_metadata_valid"] and value["runtime_acceptance_exists"]
                  and value["action_values_finite"] and not value["reasoner_failed"] for value in paired.values())
                  and all(value["initial_states_equal"] and value["single_round_anchor_schedule_verified"] for value in pair_checks.values()),
              "note": "Short pilot; no mechanism benefit or statistically meaningful success-rate improvement is asserted."}
    Path("work_dirs/summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
