import subprocess

from runtime import PY, R, env

e = env("w0_sim", 0, True)
ret = subprocess.run(
    [
        str(PY),
        "-c",
        "import sys; print(sys.version);import torch;print(torch.__version__,torch.cuda.get_device_properties(0));import isaaclab; print(isaaclab.__version__); from isaaclab.app import AppLauncher;import isaacsim; print(isaacsim.__file__); import curobo;import omegaconf; import cv2; import pinocchio;print('SIM IMPORTS PASS')",
    ],
    env=e,
    cwd=R,
)
raise SystemExit(ret.returncode)
