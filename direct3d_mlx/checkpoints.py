"""Load published PyTorch safetensors directly into native MLX modules."""

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from huggingface_hub import hf_hub_download
from mlx.utils import tree_flatten


def resolve(repo, filename, *, revision=None, local_only=False):
    path = Path(repo).expanduser()
    if path.is_dir():
        return path / filename
    return Path(hf_hub_download(repo, filename, revision=revision, local_files_only=local_only))


class Weights:
    def __init__(self, path, anchor, prefixes=("",)):
        source = mx.load(str(path))
        prefix = next((p for p in prefixes if p + anchor in source), None)
        if prefix is None:
            raise ValueError(f"{path} does not contain {anchor}.")
        self.source = {k[len(prefix):]: v for k, v in source.items() if k.startswith(prefix)}
        self.path = path

    def get(self, name):
        if name not in self.source:
            raise ValueError(f"Missing checkpoint tensor {name} in {self.path}.")
        return self.source[name]


def geometry_tensor(source, name, cfg, dtype):
    module, _, field = name.rpartition(".")
    if module.endswith((".qkv", ".kv")):
        parent, fused = module.rsplit(".", 1)
        fields = ("q", "k", "v") if fused == "qkv" else ("k", "v")
        return mx.concatenate([source.get(f"{parent}.to_{part}.{field}").astype(dtype) for part in fields])
    if module.endswith((".mod_in", ".mod_out")):
        parent, projection = module.rsplit(".", 1)
        raw = source.get(f"{parent}.adaLN_modulation.1.{field}")
        patches, channels = cfg.patch_size**3, cfg.decoder_hidden_size
        tail = raw.shape[1:]
        raw = raw.reshape(patches, 6, channels, *tail)
        group = raw[:, :2] if projection == "mod_in" else raw[:, 2:]
        return group.reshape(-1, *tail).astype(dtype)
    return source.get(name).astype(dtype)


def load_pretrained(model, path, dtype):
    source = Weights(path, "x_embedder.weight", ("", "model.", "model.model."))
    weights = []
    for name, parameter in tree_flatten(model.parameters()):
        value = geometry_tensor(source, name, model._config, dtype)
        if parameter.shape != value.shape:
            raise ValueError(f"Wrong shape for {name}: expected {parameter.shape}, got {value.shape}.")
        mx.eval(value)
        weights.append((name, value))
    model.load_weights(weights, strict=True)
    model.eval()
    return model


def quantize(model, bits):
    if bits:
        nn.quantize(
            model, bits=bits, group_size=64,
            class_predicate=lambda _, module: (
                isinstance(module, nn.Linear)
                and module.weight.shape[1] >= 512
                and module.weight.shape[1] % 64 == 0
            ),
        )
        mx.eval(model.parameters())
        mx.clear_cache()
    return model
