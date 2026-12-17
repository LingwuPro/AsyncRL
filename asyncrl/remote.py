"""One persistent S1 process per benchmark task, using a private socketpair."""
import os
import socket
import subprocess

from .wire import Channel


class RemotePolicy:
    def __init__(self, args):
        self.out = args.out
        self.episode = -1
        self.turn = 0
        local, child = socket.socketpair()
        with child:
            self.process = subprocess.Popen(
                [os.environ["S1_PYTHON"], "-m", "asyncrl.serve", str(child.fileno())],
                pass_fds=(child.fileno(),),
                env=dict(os.environ, PYTHONPATH=os.environ["ACTOR_PATH"]),
            )
        self.conn = Channel(local.detach())
        self.call("init", args)

    def call(self, op, payload=None):
        self.conn.send((op, payload))
        success, result = self.conn.recv()
        if not success:
            self.conn.close()
            self.process.wait()
            raise RuntimeError(result)
        return result

    def reset(self):
        self.call("reset")
        self.episode += 1
        self.turn = 0

    def act(self, obs):
        action = self.call("act", obs)
        self.turn += 1
        return action

    def close(self):
        if not self.conn.closed:
            try:
                self.call("finish")
            finally:
                self.conn.close()
                self.process.wait()
