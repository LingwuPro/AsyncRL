"""Bind StarVLA on loopback and start a fresh RNG stream for each simulator case."""

import json
import logging
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from deployment.model_server import server_policy as entry


class LocalPolicyServer(entry.WebsocketPolicyServer):
    def __init__(self, *args, **kwargs):
        kwargs["host"] = "127.0.0.1"
        super().__init__(*args, **kwargs)
        self.request_group = None
        print("READY_METADATA", json.dumps(self._metadata), flush=True)

    def _route_message(self, msg):
        # The marker only contains a run/attempt identifier and the declared policy seed.
        # The observation, prediction path and actions are left untouched.
        mark = json.loads(Path(os.environ["DOJO_SEED_FILE"]).read_text())
        if mark != self.request_group:
            value = mark["seed"]
            random.seed(value)
            np.random.seed(value)
            torch.manual_seed(value)
            self.request_group = mark
            print("RNG", json.dumps(mark), flush=True)
            self.calls = 0
        tic = time.perf_counter()
        result = super()._route_message(msg)
        self.calls += 1
        if self.calls == 1 or self.calls % 25 == 0 or result.get("status") == "error":
            print(
                "INFERENCE",
                self.calls,
                "batch",
                len(msg.get("examples", [])),
                "ms",
                round(1000 * (time.perf_counter() - tic), 1),
                "status",
                result.get("status"),
                flush=True,
            )
        return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    entry.WebsocketPolicyServer = LocalPolicyServer
    entry.main(entry.build_argparser().parse_args())
