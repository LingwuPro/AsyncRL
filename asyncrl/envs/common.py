import hashlib
import json

import numpy as np

def fingerprint(obs):
    h = hashlib.sha256()
    h.update(obs["instruction"].encode())
    h.update(json.dumps(obs["state"], sort_keys=True).encode())
    for _, img in obs["frames"]:
        h.update(img.tobytes())
    return h.hexdigest()


def dual(images, q, instruction, state=None, environment="", schema=None):
    names = ["head", "left_wrist", "right_wrist"]
    frames = list(zip(names, images, strict=True))
    pi = dict(
        images={
            name: np.ascontiguousarray(im.transpose(2, 0, 1))
            for name, im in zip(["cam_high", "cam_left_wrist", "cam_right_wrist"], images)
        },
        state=np.asarray(q, np.float32),
        prompt=instruction,
    )
    return dict(
        frames=frames,
        pi=pi,
        instruction=instruction,
        state=state or np.asarray(q).tolist(),
        environment=environment,
        schema=schema,
    )
