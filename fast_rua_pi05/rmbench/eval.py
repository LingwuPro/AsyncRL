from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from asyncrl.evaluation import launch


# The simulator imports stay inside its dedicated worker.
def evaluate(args, policy, record):
    from asyncrl.envs.robotwin import twin
    return twin(args, policy, record)


if __name__ == "__main__":
    launch(__file__, evaluate)
