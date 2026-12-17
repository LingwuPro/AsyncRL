"""Launch the official ffmpeg pipeline with posix_spawn, avoiding a fork of the whole Kit runtime."""

import os
import shutil
import signal
import subprocess


class Pipe:
    def __init__(self, argv):
        rd, wr = os.pipe()
        try:
            exe = shutil.which(argv[0])
            assert exe
            self.pid = os.posix_spawn(
                exe,
                [exe, *map(str, argv[1:])],
                os.environ,
                file_actions=[
                    (os.POSIX_SPAWN_DUP2, rd, 0),
                    (os.POSIX_SPAWN_CLOSE, rd),
                    (os.POSIX_SPAWN_CLOSE, wr),
                ],
                setsigdef=(signal.SIGPIPE,),
            )
        except BaseException:
            os.close(wr)
            raise
        finally:
            os.close(rd)
        self.stdin = os.fdopen(wr, "wb")
        self.returncode = None

    def wait(self):
        if self.returncode is None:
            self.returncode = os.waitstatus_to_exitcode(os.waitpid(self.pid, 0)[1])
        return self.returncode

    def kill(self):
        if self.returncode is None:
            try:
                os.kill(self.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


class VideoSpawn:
    def __getattr__(self, attr):
        return getattr(subprocess, attr)

    def Popen(self, argv, *a, **kw):
        if argv[0] == "ffmpeg" and not a and kw == {"stdin": subprocess.PIPE}:
            return Pipe(argv)
        return subprocess.Popen(argv, *a, **kw)


def install():
    # Only the utils.save_file module sees this Popen-equivalent. Its encoder arguments remain intact.
    from utils import save_file

    save_file.subprocess = VideoSpawn()


if __name__ == "__main__":
    import hashlib
    import tempfile
    import time

    import numpy as np
    from utils.save_file import VideoStreamWriter

    with tempfile.TemporaryDirectory() as tmp:
        rng = np.random.default_rng(42)
        video = rng.integers(0, 256, (25, 480, 640, 3), np.uint8)
        sums = []
        for k in range(2):
            out = f"{tmp}/{k}.mp4"
            if k:
                install()
            t = time.monotonic()
            writer = VideoStreamWriter(out, 480, 640, 3, fps=25)
            for frame in video:
                writer.append(frame)
            writer.close(announce=False)
            sums.append(hashlib.sha256(open(out, "rb").read()).hexdigest())
            print("encoder", k, sums[-1], "wall", time.monotonic() - t)
        assert sums[0] == sums[1]
