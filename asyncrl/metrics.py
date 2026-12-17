from collections import defaultdict
from statistics import mean

def summary(rows, bench):
    if not rows:
        raise ValueError("empty evaluation")
    result = dict(
        n=len(rows),
        wins=sum(int(r["success"]) for r in rows),
        sr=mean(int(r["success"]) for r in rows),
    )
    if bench == "libero_pro":
        parts = defaultdict(list)
        for r in rows:
            parts[r["task"].rsplit("_", 1)[1]].append(int(r["success"]))
        result["by_shift"] = {k: mean(v) for k, v in parts.items()}
        if set(parts) == {"lan", "object", "swap", "task"}:
            result["macro"] = mean(result["by_shift"].values())
    if bench == "libero_plus":
        categories = defaultdict(list)
        for r in rows:
            categories[r["category"]].append(int(r["success"]))
        result["by_category"] = {k: mean(v) for k,v in categories.items()}
    if bench == "rmbench":
        result["mean_max_reward"] = mean(r["max_reward"] for r in rows)
    if bench == "calvin":
        result["chain_success"] = [mean(int(x["length"]>=k) for x in rows) for k in range(1,6)]
        result["avg_length"] = mean(x["length"] for x in rows)
    return result
