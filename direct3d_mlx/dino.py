"""Native DINOv3 ViT conditioning for the released geometry checkpoints."""

import json
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten
from PIL import Image, ImageOps

from .checkpoints import Weights, quantize, resolve
from .model import _attention

_CAPTURE_LAYERS = (4, 8, 16, 32)


def image_pixels(image, size):
    """Match the reference RGBA crop, compositing, BGR order and padding."""
    if not isinstance(image, Image.Image):
        with Image.open(image) as source:
            image = source.copy()
    if image.mode != "RGBA":
        raise ValueError("Provide a background-removed RGBA image with an alpha channel.")
    rgba = np.asarray(image)
    foreground = rgba[:, :, 3] > 0
    if foreground.mean() >= 0.001:
        y, x = np.where(foreground)
        rgba = rgba[y.min():y.max() + 1, x.min():x.max() + 1]
    alpha = rgba[:, :, 3:] / 255.0
    rgb = (127 * (1 - alpha) + rgba[:, :, :3] * alpha).astype(np.uint8)
    bgr = Image.fromarray(rgb[:, :, ::-1])
    width, height = bgr.size
    side = max(width, height)
    left, top = (side - width) // 2, (side - height) // 2
    square = ImageOps.expand(bgr, (left, top, side - width - left, side - height - top), fill="white")
    rgb = square.resize((1536, 1536), Image.Resampling.BILINEAR)
    normalized_size = np.stack([
        np.asarray(Image.fromarray(channel).resize((size, size), Image.Resampling.BICUBIC))
        for channel in np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1)
    ], axis=-1)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return (normalized_size / 255 - mean) / std


def _rope(x, cos, sin):
    left, right = mx.split(x, 2, axis=-1)
    return x * cos + mx.concatenate((-right, left), axis=-1) * sin


class Embeddings(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg["hidden_size"]
        registers = cfg.get("num_register_tokens", 4)
        patch = cfg["patch_size"]
        self.cls_token = mx.zeros((1, 1, width))
        self.register_tokens = mx.zeros((1, registers, width))
        self.patch_embeddings = nn.Conv2d(cfg.get("num_channels", 3), width, patch, stride=patch)

    def __call__(self, pixels):
        patches = self.patch_embeddings(pixels).flatten(1, 2)
        prefix = mx.concatenate((self.cls_token, self.register_tokens), axis=1)
        return mx.concatenate((mx.broadcast_to(prefix, (len(patches), *prefix.shape[1:])), patches), axis=1)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg["hidden_size"]
        self._heads = cfg["num_attention_heads"]
        self._dim = width // self._heads
        self.qkv = nn.Linear(width, width * 3)
        self.o_proj = nn.Linear(width, width, bias=cfg.get("proj_bias", True))

    def __call__(self, x, cos, sin):
        width = x.shape[-1]
        q, k, v = mx.split(self.qkv(x), 3, axis=-1)
        q, k, v = (item.reshape(*x.shape[:2], self._heads, self._dim).transpose(0, 2, 1, 3) for item in (q, k, v))
        x = _attention(_rope(q, cos, sin), _rope(k, cos, sin), v)
        return self.o_proj(x.reshape(*x.shape[:2], width))


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width, intermediate = cfg["hidden_size"], cfg["intermediate_size"]
        bias = cfg.get("mlp_bias", True)
        self.up_proj = nn.Linear(width, intermediate, bias=bias)
        self.down_proj = nn.Linear(intermediate, width, bias=bias)
        self._gated = cfg.get("use_gated_mlp", False)
        if self._gated:
            self.gate_proj = nn.Linear(width, intermediate, bias=bias)
        self._activation = {"gelu": nn.gelu, "silu": nn.silu}[cfg["hidden_act"]]

    def __call__(self, x):
        up = self.up_proj(x)
        x = self._activation(self.gate_proj(x)) * up if self._gated else self._activation(up)
        return self.down_proj(x)


class LayerScale(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.lambda1 = mx.ones(width)

    def __call__(self, x):
        return x * self.lambda1


class Layer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width, eps = cfg["hidden_size"], cfg["layer_norm_eps"]
        self.norm1 = nn.LayerNorm(width, eps=eps)
        self.norm2 = nn.LayerNorm(width, eps=eps)
        self.attention = Attention(cfg)
        self.mlp = FeedForward(cfg)
        self.layer_scale1 = LayerScale(width)
        self.layer_scale2 = LayerScale(width)

    def __call__(self, x, cos, sin):
        x = x + self.layer_scale1(self.attention(self.norm1(x), cos, sin))
        return x + self.layer_scale2(self.mlp(self.norm2(x)))


class DINOv3(nn.Module):
    def __init__(self, config, capture_layers=_CAPTURE_LAYERS):
        super().__init__()
        self._config = config
        self._capture = capture_layers
        self.embeddings = Embeddings(config)
        width = config["hidden_size"]
        self.layer = [Layer(config) for _ in range(config["num_hidden_layers"])]
        self.norm = nn.LayerNorm(width, eps=config["layer_norm_eps"])
        if self._capture[-1] > len(self.layer):
            raise ValueError("The DINOv3 model is shallower than the required feature layers.")

    def __call__(self, pixels):
        cfg = self._config
        x = self.embeddings(pixels)
        height, width = (axis // cfg["patch_size"] for axis in pixels.shape[1:3])
        dim = cfg["hidden_size"] // cfg["num_attention_heads"]
        y, x_coord = np.meshgrid((np.arange(height) + 0.5) * 2 / height - 1,
                                 (np.arange(width) + 0.5) * 2 / width - 1, indexing="ij")
        coords = np.stack((y, x_coord), axis=-1).reshape(-1, 2).astype(np.float32)
        freq = cfg.get("rope_theta", 100.0) ** (-np.arange(0, 1, 4 / dim, dtype=np.float32))
        angles = (2 * np.pi * coords[..., None] * freq).reshape(height * width, -1)
        phase = np.pad(np.tile(angles, (1, 2)), ((x.shape[1] - height * width, 0), (0, 0)))
        cos, sin = (mx.array(fn(phase)).astype(x.dtype) for fn in (np.cos, np.sin))
        output = []
        for index, layer in enumerate(self.layer, start=1):
            x = layer(x, cos, sin)
            mx.eval(x)
            if index in self._capture:
                output.append(self.norm(x))
            if index == self._capture[-1]:
                break
        return mx.concatenate(output, axis=-1)

    @classmethod
    def from_pretrained(cls, model, dtype, *, bits=0, local_only=False, subfolder="", revision=None):
        prefix = subfolder.rstrip("/") + "/" if subfolder else ""
        config_path = resolve(model, prefix + "config.json", local_only=local_only, revision=revision)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config.get("model_type") != "dinov3_vit":
            raise ValueError("The image encoder must be a Transformers DINOv3 ViT checkpoint.")
        encoder = cls(config)
        checkpoint = resolve(model, prefix + "model.safetensors", local_only=local_only, revision=revision)
        source = Weights(checkpoint, "embeddings.cls_token")
        prefix = "" if "layer.0.norm1.weight" in source.source else "model."
        weights = []
        for name, parameter in tree_flatten(encoder.parameters()):
            key = prefix + name if name.startswith("layer.") else name
            if ".qkv." in key:
                parent, field = key.split(".qkv.")
                tensors = []
                for part in ("q", "k", "v"):
                    part_key = f"{parent}.{part}_proj.{field}"
                    if field == "bias" and part_key not in source.source:
                        tensors.append(mx.zeros(config["hidden_size"], dtype=dtype))
                    else:
                        tensors.append(source.get(part_key).astype(dtype))
                value = mx.concatenate(tensors)
            else:
                value = source.get(key).astype(dtype)
            if name == "embeddings.patch_embeddings.weight":
                value = value.transpose(0, 2, 3, 1)
            if value.shape != parameter.shape:
                raise ValueError(f"DINOv3 tensor {key} has shape {value.shape}, expected {parameter.shape}.")
            mx.eval(value)
            weights.append((name, value))
        encoder.load_weights(weights, strict=True)
        del source
        encoder.eval()
        return quantize(encoder, bits)
