"""OpenPI actor with local Orbax conversion and per-robot observation transforms."""
import dataclasses
import hashlib
import os
import shutil
import tempfile
from pathlib import Path

import jax
import numpy as np
import torch
from convert_jax_model_to_pytorch import convert_pi0_checkpoint
from filelock import FileLock
from openpi import transforms
from openpi.models.model import Observation
from openpi.policies.policy_config import create_trained_policy
from openpi.shared.normalize import load as load_norm_stats
from openpi.training import config


# Local checkpoint directory -> PyTorch weights with the same normalization assets.
def torch_weights(source, model):
    if (source / "model.safetensors").is_file():
        return source
    stamp = (source / "params").stat().st_mtime_ns
    digest = hashlib.sha256(f"{source}-{stamp}-{model}".encode()).hexdigest()[:24]
    root = Path(os.environ["CONVERTED_DIR"])
    root.mkdir(exist_ok=True, parents=True)
    ready = root / digest
    with FileLock(str(ready) + ".lock"):
        if not ready.exists():
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                output = Path(tmp) / "output"
                convert_pi0_checkpoint(str(source), "float32", str(output), model)
                if (source / "assets").is_dir():
                    shutil.copytree(source / "assets", output / "assets", dirs_exist_ok=True)
                output.rename(ready)
    return ready


@dataclasses.dataclass(frozen=True)
class MultiCameraInputs:
    cameras: tuple[str,...]

    # Sensor dictionary -> OpenPI canonical cameras and raw state.
    def __call__(self, data):
        frames = [data["images"][name] for name in self.cameras]
        keys = ["base_0_rgb","left_wrist_0_rgb","right_wrist_0_rgb"]
        images = {k: frames[i] if i < len(frames) else np.zeros_like(frames[0]) for i,k in enumerate(keys)}
        out = dict(image=images, image_mask={k:np.bool_(i<len(frames)) for i,k in enumerate(keys)},
                   state=np.asarray(data["state"],np.float32),prompt=data["prompt"])
        if "actions" in data:
            out["actions"]=data["actions"]
        return out


@dataclasses.dataclass(frozen=True)
class TrimActions:
    dim: int

    def __call__(self, data):
        return {"actions": np.asarray(data["actions"])[..., :self.dim]}


@dataclasses.dataclass(frozen=True)
class CameraConfig(config.DataConfigFactory):
    cameras: tuple[str,...] = ()
    action_dim: int = 7

    def create(self, assets_dirs, model_config):
        group = transforms.Group(inputs=[MultiCameraInputs(self.cameras)], outputs=[TrimActions(self.action_dim)])
        return dataclasses.replace(self.create_base_config(assets_dirs,model_config),
                                   data_transforms=group, model_transforms=config.ModelTransformFactory()(model_config))


def recipe(name):
    if name in ("pi05_x5", "pi05_robotwin"):
        cfg=config.get_config("pi05_aloha")
        cfg=dataclasses.replace(cfg,data=dataclasses.replace(cfg.data,adapt_to_pi=name=="pi05_robotwin"))
    elif name in ("pi05_calvin", "pi05_robocasa"):
        cfg=config.get_config("pi05_aloha")
        cameras=("rgb_static","rgb_gripper") if name=="pi05_calvin" else ("agentview_left","agentview_right","eye_in_hand")
        data=CameraConfig(cameras=cameras,action_dim=int(os.environ["ACTION_DIM"]),repo_id=name)
        cfg=dataclasses.replace(cfg,data=data)
    else:
        cfg=config.get_config(name)
    model=dataclasses.replace(cfg.model,pytorch_compile_mode=None,action_horizon=int(os.environ["ACTION_HORIZON"]))
    return dataclasses.replace(cfg,model=model)


class Pi:
    def __init__(self, path, device):
        cfg = recipe(os.environ["PI_CONFIG"])
        source = Path(path).resolve()
        weights = torch_weights(source, cfg.model)
        asset = os.environ.get("ASSET_ID")
        if asset:
            folder = source / "assets" / asset
        else:
            candidates = list((source / "assets").rglob("norm_stats.json"))
            if len(candidates)!=1:
                raise ValueError(f"{source}/assets contains {len(candidates)} normalization files. Specify ASSET_ID.")
            folder = candidates[0].parent
        self.policy = create_trained_policy(cfg, weights, pytorch_device=device, norm_stats=load_norm_stats(folder))
        self.model = self.policy._model.eval().requires_grad_(False)
        self.model.time_mlp_out.register_forward_hook(self.inject)
        self.width = self.model.time_mlp_out.out_features
        self.device = device
        self.delta = None
    def inject(self, mod, args, y):
        return y if self.delta is None else y + self.delta.mean(0).to(y)

    def act(self, obs):
        return self.policy.infer(obs["pi"])["actions"]

    def loss(self, obs, label):

        data = self.policy._input_transform(dict(obs["pi"], actions=np.asarray(label, dtype=np.float32).copy()))
        batch = jax.tree.map(lambda v: torch.as_tensor(np.array(v), device=self.device)[None], data)
        target = batch.pop("actions")
        if target.shape[1] != self.model.config.action_horizon:
            raise ValueError(target.shape)
        return self.model(Observation.from_dict(batch), target).mean()
