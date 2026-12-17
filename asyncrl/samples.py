import json
import numpy as np

def read(path):
    with np.load(path, allow_pickle=False) as d:
        meta = json.loads(str(d["meta"]))
        frames = [(k, d["rgb_" + k]) for k in meta.pop("cameras")]
        pi = {k[3:]: d[k] for k in d.files if k.startswith("pi_")}
        images = {k[4:]: d[k] for k in d.files if k.startswith("img_")}
        if images:
            pi["images"] = images
        pi["prompt"] = meta.pop("pi_prompt", meta["instruction"])
        label = d["actions"] if "actions" in d else json.loads(str(d["json_action"])) if "json_action" in d else None
        return dict(**meta, frames=frames, pi=pi), label


def save_sample(path, obs, label=None):
    meta = {k: v for k, v in obs.items() if k not in ("frames", "pi")}
    meta.update(cameras=[k for k, _ in obs["frames"]], pi_prompt=obs["pi"]["prompt"])
    values = {"rgb_" + k: v for k, v in obs["frames"]}
    for k, v in obs["pi"].items():
        if k == "images":
            values.update({"img_" + name: im for name, im in v.items()})
        elif k != "prompt":
            values["pi_" + k] = v
    if isinstance(label, dict):
        values["json_action"] = json.dumps(label)
    elif label is not None:
        values["actions"] = label
    np.savez(path, meta=json.dumps(meta), **values)


def rows(path):
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r["split"] != "train" or r["age"] < 0:
            raise ValueError(r)
        yield r
