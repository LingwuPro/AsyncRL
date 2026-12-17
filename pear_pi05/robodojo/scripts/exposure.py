"""Separate PEAR recipe membership by task and actual public layout, before aggregating performance."""

import hashlib
import itertools
import json
import re
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import stdev

from audit import avg, csvfile, metrics
from runtime import PROJ, PROTOCOL, RAM, atomic, cases, sha

PUBLIC = PROJ / "config/exposure"
SCHEDULE = json.loads((PROJ / "config/benchmark.json").read_text())
RECIPE = PUBLIC / "pickup_align_all.json"
LAYOUTS = PUBLIC / "public_layout_sha256.json"
GROUPS = ("listed_layout", "listed_task_other_layout", "task_outside_recipe")
# Public LeRobot v3 instructions in task_index order. Index 5 (spell RoboDojo) is not a tested task.
DEMO_NAMES = (
    "arrange_largest_number",
    "build_tower",
    "classify_objects",
    "cover_blocks",
    "deposit_coin",
    None,
    "fasten_screws",
    "fill_egg_holder",
    "fill_pen_holder",
    "fold_clothes",
    "hang_mugs",
    "imitate_sorting_sequence",
    "insert_key",
    "insert_tubes",
    "make_kong",
    "make_toast",
    "match_and_pick_from_conveyor",
    "organize_table",
    "pack_objects_into_box",
    "play_Xylophone",
    "play_stacking_toy",
    "play_tic_tac_toe",
    "plug_in_charger",
    "pour_balls_into_vase",
    "pour_liquid_into_cup",
    "press_by_number",
    "push_T",
    "put_bottles_into_dustbin",
    "sort_nesting_dolls_by_size",
    "stack_blocks",
    "stack_bowls",
    "store_laptop_and_headphones",
    "swap_T",
    "swap_blocks",
    "sweep_blocks",
)
DEMO_INDEX = {name: i for i, name in enumerate(DEMO_NAMES) if name}


def numbers(encoded):
    """Expand inclusive public layout ranges without silently filling any holes."""
    for part in encoded.split(","):
        ends = list(map(int, part.split("-")))
        assert 1 <= len(ends) <= 2 and ends[-1] >= ends[0]
        yield from range(ends[0], ends[-1] + 1)


def load_protocol():
    """Return listed (controller, exact task, layout set, layout id) tuples with PEAR's separate simulator seeds."""
    table = {}
    for env in json.loads(RECIPE.read_text())["env"]:
        for key in itertools.product(
            env["config_name"], env["task_name"], env["layout_set"], numbers(env["layout_id"])
        ):
            assert key not in table
            table[key] = env["random_seed"]
    assert len(table) == 328 and set(k[0] for k in table) == {"arx_x5"}
    assert Counter(k[1] for k in table) == {"align_blocks": 165, "general_pickup": 163}
    return table


TRAIN = load_protocol()
KNOWN = {k[1] for k in TRAIN}


@lru_cache
def file_digests():
    """Return the complete, pinned mapping, including spare layouts used by the seed manager."""
    return json.loads(LAYOUTS.read_text())


def hash_layouts():
    """Check initial benchmark hashes and index every eligible replacement on this asset revision."""
    files = {}
    for c in cases():
        base = RAM / "Assets/Eval_Layout/RoboDojo/arx_x5"
        expected = SCHEDULE["layout"][c["key"]]
        digest = hashlib.sha256()
        for i in range(expected["available"]):
            key = f"{c['seed']}/{c['task']}_{i}.json"
            data = (base / key).read_bytes()
            files[key] = hashlib.sha256(data).hexdigest()
            if i in expected["layout_indices"]:
                digest.update(data)
        assert digest.hexdigest() == expected["sha256"]
    if LAYOUTS.exists():
        assert files == file_digests(), "Layout bytes changed"
    else:
        atomic(LAYOUTS, files)
    return len(files)


def annotate(r):
    """Classify from the executed layout_id; the result row number is never a layout proxy."""
    seed = int(r["seed"])
    task = r["task"]
    base = r["base"]
    lid = int(r["layout_id"])
    assert task in (base, base + "_random") and seed in (0, 1, 2)
    key = ("arx_x5", task, seed, lid)
    group = GROUPS[0] if key in TRAIN else GROUPS[1] if base in KNOWN else GROUPS[2]
    family = (
        "standard_demo_task"
        if task in DEMO_INDEX
        else "randomized_demo_family"
        if base in DEMO_INDEX
        else "no_public_demo_match"
    )
    layout_file = f"{seed}/{task}_{lid}.json"
    return {
        **r,
        "config_name": "arx_x5",
        "pear_group": group,
        "pear_task_listed": base in KNOWN,
        "pear_layout_listed": key in TRAIN,
        "pear_training_sim_seeds": ",".join(map(str, TRAIN.get(key, ()))),
        "public_demo_match": family,
        "public_demo_index": DEMO_INDEX.get(base),
        "layout_file": layout_file,
        "layout_sha256": file_digests()[layout_file],
    }


def planned():
    """Planned layouts are for denominator checks only; allow the benchmark to replace unstable layouts."""
    return [
        annotate(dict(**c, layout_id=i))
        for c in cases()
        for i in SCHEDULE["layout"][c["key"]]["layout_indices"]
    ]


def keyed(rows, field):
    out = defaultdict(list)
    for r in rows:
        out[r[field]].append(r)
    return out


def report_slice(rows, complete):
    """Report rates, native progress, and separate task averages strictly within one exposure stratum."""
    group = {r["pear_group"] for r in rows}
    assert len(group) <= 1
    result: dict = dict(
        episode_weighted=metrics(rows),
        by_task={k: metrics(v) for k, v in sorted(keyed(rows, "base").items())},
        by_variant={k: metrics(v) for k, v in sorted(keyed(rows, "task").items())},
        by_demonstration_coverage={
            k: metrics(v) for k, v in sorted(keyed(rows, "public_demo_match").items())
        },
    )
    result["seeds"] = {}
    for seed in (0, 1, 2):
        sub = [r for r in rows if int(r["seed"]) == seed]
        tasks = {k: metrics(v) for k, v in sorted(keyed(sub, "base").items())}
        dimensions = {}
        for d, names in PROTOCOL["dimensions"].items():
            visible = [tasks[k] for k in names if k in tasks]
            if visible:
                dimensions[d] = avg(visible)
        result["seeds"][str(seed)] = {
            "episode_weighted": metrics(sub),
            "tasks": tasks,
            "dimensions": dimensions,
        }
        if complete and group == {GROUPS[2]}:
            assert (
                len(tasks) == 40
                and len(sub) == 2000
                and all(v["n"] == 50 for v in tasks.values())
                and len(dimensions) == 5
            )
            result["seeds"][str(seed)]["five_dimension_mean"] = avg(list(dimensions.values()))
    if complete and group == {GROUPS[2]}:
        values = [r["five_dimension_mean"] for r in result["seeds"].values()]
        result["five_dimension_mean"] = avg(values)
        result["layout_seed_sd"] = {k: stdev(x[k] for x in values) for k in ("sr_pct", "score")}
        result["task_mean"] = avg(list(result["by_task"].values()))
    return result


def separate(records, verified) -> tuple[list, dict]:
    """Only coverage counts may cross the boundary between listed and unlisted tasks."""
    enriched = [annotate(r) for r in records]
    identities = {(r["task"], r["seed"], r["layout_id"]) for r in enriched}
    assert len(identities) == len(enriched)
    done = len(verified) == 162 and len(enriched) == 6300
    groups = keyed(enriched, "pear_group")
    if done:
        assert set(r["key"] for r in verified) == {c["key"] for c in cases()}
        assert len(groups[GROUPS[0]]) + len(groups[GROUPS[1]]) == 300
        assert len(groups[GROUPS[2]]) == 6000
    return enriched, dict(
        complete=done,
        planned_groups=162,
        planned_episodes=6300,
        validated_groups=len(verified),
        validated_episodes=len(records),
        training_recipe_sha256=sha(RECIPE),
        grouped_by="PEAR public stage 3 task and layout ID, independent of S1 training data",
        strata={g: report_slice(groups[g], done) for g in GROUPS},
    )


def verify_config():
    total_layouts = hash_layouts()
    table = planned()
    labels = Counter(r["pear_group"] for r in table)
    assert labels == dict(zip(GROUPS, [298, 2, 6000], strict=True))
    assert {(r["seed"], r["layout_id"]) for r in table if r["pear_group"] == GROUPS[1]} == {(0, 29), (1, 5)}
    assert all(r["task"] == "general_pickup" for r in table if r["pear_group"] == GROUPS[1])
    assert Counter(r["public_demo_match"] for r in table) == {
        "standard_demo_task": 4200,
        "randomized_demo_family": 900,
        "no_public_demo_match": 1200,
    }
    assert set(DEMO_INDEX) == {r["base"] for r in table if r["dim"] != "Open"}
    # Verify ordinal-to-filename mapping in the official seed manager before comparing IDs to PEAR.

    for c in cases():
        base = RAM / "Assets/Eval_Layout/RoboDojo/arx_x5" / str(c["seed"])
        task = c["task"]
        nums = sorted(
            int(f.stem.rsplit("_", 1)[1])
            for f in base.glob(task + "_*.json")
            if re.fullmatch(re.escape(task) + r"_\d+\.json", f.name)
        )
        assert nums == list(range(SCHEDULE["layout"][c["key"]]["available"])), c
    roles = {
        ep["task_index"]: ep["instruction"]
        for ep in json.loads((PROJ / "data/selection.json").read_text())["episodes"]
    }
    assert len(roles) == 35
    csvfile(
        PUBLIC / "demonstration_map.csv",
        [
            dict(index=i, benchmark_family=task or "", instruction=roles[i])
            for i, task in enumerate(DEMO_NAMES)
        ],
    )
    csvfile(PUBLIC / "planned_layouts.csv", table)
    atomic(
        PUBLIC / "protocol.json",
        dict(
            pear_revision="65176e435e5fa80a059ebfafaf8215e6ad00a83e",
            recipe_revision="b8dbee647068c3e5bfec389e7236d0b29174e6ef",
            stage3_unique_config_rows=len(TRAIN),
            indexed_layout_files=total_layouts,
            indexed_layouts_sha256=sha(LAYOUTS),
            scheduled_counts=labels,
            scheduled_total=len(table),
            known_tasks=sorted(KNOWN),
            comparison_fields=["config_name", "task", "layout_set=eval_seed", "layout_id"],
            scope="Public task/ID inclusion. Not evidence of exact rendered frames, gradient updates or general pretraining absence.",
            dataset_recipe="X5 35 demonstration instruction IDs. Family match is not exact random scene identity.",
            hashes={
                p.name: sha(p)
                for p in [
                    RECIPE,
                    PUBLIC / "pear_env.py.txt",
                    PUBLIC / "pear_stage3_README.md",
                    PUBLIC / "pear_stage3_run_stage3.sh",
                ]
            },
        ),
    )
    print("PASS", dict(labels), "328 PEAR recipe rows, exact layout set and ID crosscheck")


if __name__ == "__main__":
    verify_config()
