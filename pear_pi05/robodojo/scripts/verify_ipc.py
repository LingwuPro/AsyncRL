"""Exercise the same local mailbox as native evaluation, using real demonstration and reasoning tensors."""

import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import numpy as np

from dojo_ipc import Inbox, fingerprint
from pairing import OBS, S2
from runtime import PROJ, RAM


def check(directory):
    """Send 3-view X5 observations and 32-token snapshots, then verify reordering, contention and reset."""
    plan = json.loads((PROJ / "config/pairs.json").read_text())
    snap = next(e for e in plan["snapshots"] if e and e["k"] == 16)
    name = Path(snap["path"]).parent.name
    with np.load(OBS / (name + ".npz"), allow_pickle=False) as f:
        rgb = f["images"]
        obs = dict(
            env_idx=0,
            instruction=str(f["instruction"]),
            state=f["state"],
            vision=dict(zip(("cam_head", "cam_left_wrist", "cam_right_wrist"), rgb, strict=True)),
        )
    with np.load(S2 / snap["path"], allow_pickle=False) as f:
        h, mask, ids = f["hidden"], f["attention_mask"], f["token_ids"]
    sender = Inbox(directory, writer=True)
    s1 = Inbox(directory)
    s2 = Inbox(directory)

    def send(epoch, t):
        return sender.send(epoch, t, [0], [obs], time.monotonic(), "unit", lambda r: r["state"])

    def commit(meta):
        return s2.publish(meta, h, mask, ids)

    a = send("old", 0)
    current = s2.read(a)
    assert current is not None and np.array_equal(current[0]["images"], rgb)
    meta = dict(
        epoch="old",
        env_idx=0,
        round_id=1,
        snapshot_id=2,
        observation_step=0,
        prefix_length=16,
        kind="reasoning",
        payload_sha256=fingerprint(h, mask, ids),
    )
    blocked = Event()
    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(blocked.wait, 10)
        try:
            for t in range(1, 101):
                m = send("old", t)
                assert s1.receive(m, 0) is None and s1.miss == "no_snapshot"
            assert not job.done() and s2.read(a) is None
        finally:
            blocked.set()
        assert job.result()
    msg = sender.peek()
    assert not commit(dict(meta, observation_step=101))
    assert commit(meta)
    got = s1.receive(msg, 0)
    assert got and got[0]["publish"] <= time.monotonic()
    assert np.array_equal(got[1], h) and np.array_equal(got[2], mask)
    assert s1.receive(msg, 0, (1, 3)) is None and s1.miss == "out_of_order"
    assert s1.receive(msg, 0, (2, 0)) is None and s1.miss == "out_of_order"
    assert s1.receive(msg, 0, (1, 2)) is not None
    assert commit(dict(meta, observation_step=90))
    assert s1.receive(a, 0) is None and s1.miss == "future_snapshot"
    assert commit(dict(meta, payload_sha256="0" * 64))
    assert s1.receive(msg, 0) is None and s1.miss == "invalid_payload"
    (directory / "h0.npz").write_bytes(b"partial")
    assert s1.receive(msg, 0) is None and s1.miss == "invalid_payload"
    assert commit(meta)
    s2.discard_hidden()
    assert s1.receive(msg, 0) is None and s1.miss == "no_snapshot"
    assert s2.read(msg) is not None
    assert commit(meta)
    b = send("next", 0)
    assert s1.receive(b, 0) is None and s1.miss == "wrong_episode_or_lane"
    assert not commit(meta)
    sender.set_idle()
    assert not (directory / "h0.npz").exists()
    assert not commit(dict(meta, epoch="next"))
    assert s1.receive(b, 0) is None
    print(
        "PASS raw BF16/mask/token identity, future, stale, out-of-order, invalid and cross-episode rejection, outage fallback"
    )
    print("PASS 100 observation publications and empty reads while S2 is paused; this is an IPC test only")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=RAM) as tmp:
        check(Path(tmp))
