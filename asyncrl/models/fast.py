import json
import numpy as np
import torch
from .reasoner import encode,load_vlm

class Fast:
    def __init__(self, path, device):
        self.proc, self.model = load_vlm(path, device)
        self.width = self.model.config.text_config.hidden_size
        self.device = device
        self.delta = None
        self.index = None
        self.model.get_input_embeddings().register_forward_hook(self.inject)

    def inject(self, mod, args, y):
        if self.delta is None or y.shape[1] < self.index:
            return y
        y = y.clone()
        y[:, self.index - 4 : self.index] += self.delta.to(y)
        return y

    def inputs(self, obs):
        inputs = encode(self.proc, obs, self.device, False)
        self.index = inputs.input_ids.shape[1]
        return inputs

    def act(self, obs):
        from spar.inference.edge_engine import parse_and_validate_action

        x = self.inputs(obs)
        out = self.model.generate(**x, max_new_tokens=192, do_sample=False)
        raw = self.proc.tokenizer.decode(out[0, self.index :], skip_special_tokens=False)
        if "<think>" in raw:
            raise ValueError("Fast actor generated reasoning")
        action = parse_and_validate_action(raw, obs["schema"])
        if not all(np.isfinite(v) for part in action.values() for v in part.values()):
            raise ValueError("nonfinite action")
        return action

    def loss(self, obs, label):
        from spar.inference.edge_engine import parse_and_validate_action

        x = self.inputs(obs)
        text = "```json\n" + json.dumps(label) + "\n```"
        parse_and_validate_action(text, obs["schema"])
        tok = self.proc.tokenizer
        ids = tok.encode(text, add_special_tokens=False) + [tok.eos_token_id]
        y = x.input_ids.new_tensor([ids])
        x["input_ids"] = torch.cat([x.input_ids, y], 1)
        x["attention_mask"] = torch.ones_like(x.input_ids)
        for k in ["token_type_ids", "mm_token_type_ids"]:
            if k in x:
                x[k] = torch.cat([x[k], torch.zeros_like(y)], 1)
        labels = x.input_ids.clone()
        labels[:, : self.index] = -100
        return self.model(**x, labels=labels, use_cache=False).loss
