import sys
import traceback

from .models.policy import Policy
from .wire import Channel


def serve(fd):
    with Channel(fd) as channel:
        policy = None
        try:
            while True:
                op, payload = channel.recv()
                value = None
                if op == "init":
                    policy = Policy(payload, payload.out)
                elif op == "reset":
                    policy.reset()
                elif op == "act":
                    value = policy.act(payload)
                elif op == "finish":
                    if policy.live and policy.live.error:
                        raise policy.live.error
                    channel.send((True, None))
                    return
                channel.send((True, value))
        except EOFError:
            return
        except Exception:
            channel.send((False, traceback.format_exc()))
        finally:
            if policy is not None:
                policy.close()


if __name__ == "__main__":
    serve(int(sys.argv[1]))
