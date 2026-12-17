"""Machine-local, atomic publication of complete X5 observations and causal raw snapshots."""

import hashlib
import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np

SHAPE = (2, 10, 3, 480, 640, 3)


def atomic_json(path, obj):
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False, ensure_ascii=False))
    os.replace(tmp, path)


def log(path, **event):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, separators=(",", ":"), allow_nan=False, ensure_ascii=False) + "\n")


def fingerprint(h, mask, ids):
    """Raw BF16[32,5120], validity[32], token IDs[32] -> fixed wire digest."""
    digest = hashlib.sha256(h.tobytes())
    digest.update(mask.tobytes())
    digest.update(ids.tobytes())
    return digest.hexdigest()


class Inbox:
    def __init__(self, root, writer=False):
        self.root = Path(root)
        self.root.mkdir(exist_ok=True, parents=True)
        self.current = self.root / "current.json"
        self.frames_path = self.root / "image.rgb"
        self.frames = None
        self.seq = 0
        self.miss = "no_snapshot"
        if writer:
            self.set_idle()
            if not self.frames_path.exists():
                with self.frames_path.open("wb") as f:
                    f.truncate(int(np.prod(SHAPE)))
            self.frames = np.memmap(self.frames_path, mode="r+", dtype=np.uint8, shape=SHAPE)

    def set_idle(self):
        atomic_json(self.current, dict(active=False))
        self.discard_hidden()

    def discard_hidden(self):
        """Drop published tensors after a reasoner outage without touching the control queue or image slot."""
        for i in range(SHAPE[1]):
            (self.root / f"h{i}.npz").unlink(missing_ok=True)

    def peek(self) -> dict:
        try:
            return json.loads(self.current.read_text())
        except FileNotFoundError:
            return dict(active=False)

    def send(self, epoch, step, ids, observations, wall, case, pose_extractor) -> dict:
        assert self.frames is not None
        self.seq += 1
        slot = self.seq % 2
        q = []
        instructions = []
        for i, obs in zip(ids, observations, strict=True):
            assert int(obs["env_idx"]) == i
            for j, cam in enumerate(("cam_head", "cam_left_wrist", "cam_right_wrist")):
                image = obs["vision"][cam]
                if isinstance(image, dict):
                    image = image.get("color", image.get("rgb"))
                image = np.asarray(image)
                if image.dtype.kind == "f":
                    image = (image.clip(0, 1) * 255).astype(np.uint8)
                assert image.shape[:2] == (480, 640) and image.dtype == np.uint8 and image.shape[2] >= 3
                self.frames[slot, i, j] = image[:, :, :3]
            q.append(pose_extractor(obs).tolist())
            assert isinstance(obs["instruction"], str) and obs["instruction"]
            instructions.append(obs["instruction"])
        msg = dict(
            active=True,
            case=case,
            epoch=epoch,
            seq=self.seq,
            slot=slot,
            step=step,
            wall=wall,
            ids=ids,
            state=q,
            instruction=instructions,
        )
        atomic_json(self.current, msg)
        return msg

    def read(self, msg):
        if not msg.get("active"):
            return None
        if self.frames is None:
            self.frames = np.memmap(self.frames_path, mode="r", dtype=np.uint8, shape=SHAPE)
        # Advanced indexing copies. If a new frame was committed meanwhile, discard the copy.
        ims = self.frames[msg["slot"], msg["ids"]]
        m = self.peek()
        if (m.get("epoch"), m.get("seq")) != (msg["epoch"], msg["seq"]):
            return None
        return [
            dict(images=im, state=np.array(q, np.float32), instruction=txt)
            for im, q, txt in zip(ims, msg["state"], msg["instruction"], strict=True)
        ]

    def publish(self, meta, hidden, mask, ids):
        i = meta["env_idx"]
        p = self.root / f"h{i}.npz"
        tmp = p.with_suffix(f".{os.getpid()}.tmp")
        if not self.valid(meta):
            return False
        with tmp.open("wb") as f:
            np.savez(
                f, meta=json.dumps(dict(**meta, publish=time.monotonic())), hidden=hidden, mask=mask, ids=ids
            )
        if not self.valid(meta):
            tmp.unlink(missing_ok=True)
            return False
        os.replace(tmp, p)
        return True

    def valid(self, meta):
        now = self.peek()
        return (
            now.get("epoch") == meta["epoch"]
            and meta["env_idx"] in now["ids"]
            and now["step"] >= meta["observation_step"]
        )

    def receive(self, msg, i, prior=None):
        self.miss = "no_snapshot"
        try:
            with np.load(self.root / f"h{i}.npz", allow_pickle=False) as f:
                meta = json.loads(str(f["meta"]))
                if meta["epoch"] != msg["epoch"] or meta["env_idx"] != i:
                    self.miss = "wrong_episode_or_lane"
                    return None
                if meta["observation_step"] > msg["step"] or meta["publish"] > time.monotonic():
                    self.miss = "future_snapshot"
                    return None
                if prior is not None and (meta["round_id"], meta["snapshot_id"]) < prior:
                    self.miss = "out_of_order"
                    return None
                h = f["hidden"]
                mask = f["mask"]
                if not (
                    h.shape == (32, 5120)
                    and h.dtype == np.uint16
                    and mask.shape == (32,)
                    and mask.dtype == np.bool_
                ):
                    self.miss = "invalid_payload"
                    return None
                length = 32 if meta["kind"] == "prefill" else min(meta["prefix_length"], 32)
                ids = f["ids"]
                if (
                    mask.sum() != length
                    or not np.array_equal(mask, ids >= 0)
                    or fingerprint(h, mask, ids) != meta["payload_sha256"]
                ):
                    self.miss = "invalid_payload"
                    return None
                self.miss = ""
                return meta, h, mask
        except FileNotFoundError:
            return None
        except (zipfile.BadZipFile, EOFError, KeyError, ValueError):
            self.miss = "invalid_payload"
            return None
