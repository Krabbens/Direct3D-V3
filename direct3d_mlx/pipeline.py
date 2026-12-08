"""Run pretrained Direct3D-V3 stages on Apple Silicon."""

import json

import mlx.core as mx
import numpy as np
import trimesh
from huggingface_hub.errors import EntryNotFoundError

from .checkpoints import load_pretrained, quantize, resolve
from .dino import DINOv3, image_pixels
from .geometry import coarse_patches, extract_mesh, load_mesh
from .model import Config, SparseDiT
from .multiview import MultiViewInput
from .sampling import sample

RESOLUTIONS = (512, 1024, 1536)
DEFAULT_MODEL = "wushuang98/Direct3D-V3"


def _number(value, stage, default):
    if isinstance(value, dict):
        return value.get(stage, default)
    return default if value is None else value


class Direct3DV3MLXPipeline:
    """Refine an aligned coarse mesh and a foreground image using published weights."""

    def __init__(self, repo=DEFAULT_MODEL, *, dtype=mx.bfloat16, bits=0, tile=256,
                 revision=None, local_only=False, image_encoder=None):
        self.repo, self.dtype, self.bits, self.tile = repo, dtype, bits, tile
        self.revision, self.local_only = revision, local_only
        try:
            root = self._config("config.json")
        except (FileNotFoundError, EntryNotFoundError):
            root = {}
        self.index = self._config(root.get("model_index", "model_index.json"))
        self.image_encoder = image_encoder or self.index.get("image_encoder")
        if self.image_encoder is None and "image_encoder_config" in self.index:
            config = self._config(self.index["image_encoder_config"])
            self.image_encoder = config["image_encoder"]["model_name_or_path"]

    @classmethod
    def from_pretrained(cls, repo=DEFAULT_MODEL, **kwargs):
        return cls(repo, **kwargs)

    def _file(self, filename):
        return resolve(self.repo, filename, revision=self.revision, local_only=self.local_only)

    def _config(self, filename):
        return json.loads(self._file(filename).read_text(encoding="utf-8"))

    def __call__(self, image=None, coarse_mesh=None, *, views=None, resolution=512, single_stage=False,
                 checkpoint=None, context=None, num_inference_steps=None, guidance_scale=None,
                 max_tokens=16384, seed=2026, mc_threshold=None, on_sampling_step=None):
        """Generate a mesh. Calibrated views preserve the input world coordinate system."""
        if resolution not in RESOLUTIONS:
            raise ValueError(f"Choose a resolution from {RESOLUTIONS}.")
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("The token limit must be a positive integer.")
        if checkpoint is not None:
            single_stage = True
        stages = (resolution,) if single_stage else tuple(r for r in RESOLUTIONS if r <= resolution)
        if context is not None and len(stages) > 1:
            raise ValueError("Precomputed context requires single-stage inference.")
        if views is not None:
            if image is not None or context is not None:
                raise ValueError("Calibrated views supply their own reference image.")
            if not isinstance(views, MultiViewInput):
                views = MultiViewInput.from_manifest(views)
            image = views.reference_image
        if coarse_mesh is None:
            if views is None:
                raise ValueError("Provide a coarse mesh or calibrated views with reconstruction bounds.")
            mesh = views.visual_hull()
        else:
            mesh = coarse_mesh if isinstance(coarse_mesh, trimesh.Trimesh) else load_mesh(coarse_mesh)
        if views is not None:
            reference_to_world = np.eye(4)
            reference_to_world[:3, :3] = views.reference_rotation
            mesh = mesh.copy()
            mesh.apply_transform(reference_to_world.T)
        folders = {stage: self.index[f"shape_transformers_{stage}"] for stage in stages}
        configs = {stage: self._config(f"{folder}/config.json") for stage, folder in folders.items()}
        for stage, spec in configs.items():
            if spec["resolution"] != stage:
                raise ValueError(f"Checkpoint configuration expected resolution {stage}.")
        contexts = {}
        if context is None:
            if image is None or self.image_encoder is None:
                raise ValueError("Provide a foreground RGBA image and a DINOv3 checkpoint, or cached image features.")
            encoder_repo, encoder_options = str(self.image_encoder), {}
            if encoder_repo.startswith("./"):
                subfolder = encoder_repo[2:]
                encoder_repo = self.repo
                encoder_options = {"subfolder": subfolder, "revision": self.revision}
            encoder = DINOv3.from_pretrained(
                encoder_repo, self.dtype, bits=self.bits, local_only=self.local_only, **encoder_options
            )
            for stage, spec in configs.items():
                pixels = mx.array(image_pixels(image, spec["image_size"])[None]).astype(self.dtype)
                contexts[stage] = encoder(pixels)
                mx.eval(contexts[stage])
            del encoder
            mx.clear_cache()
        else:
            features = mx.array(context).astype(self.dtype)
            contexts[resolution] = features[None] if features.ndim == 2 else features

        for stage, spec in configs.items():
            config = Config(**spec["denoiser"])
            if views is None:
                xyz = coarse_patches(mesh, stage, config.patch_size, max_tokens)
            else:
                xyz, center, scale = coarse_patches(
                    mesh, stage, config.patch_size, max_tokens, return_transform=True
                )
            weights = checkpoint or self._file(f"{folders[stage]}/model.safetensors")
            model = quantize(load_pretrained(SparseDiT(config, self.tile), weights, self.dtype), self.bits)
            options = spec["sampling"].copy()
            options["steps"] = _number(num_inference_steps, stage, options["steps"])
            options["guidance_scale"] = _number(guidance_scale, stage, options["guidance_scale"])

            def progress(i, total):
                if on_sampling_step is not None:
                    on_sampling_step(stage, i, total)

            progress(0, options["steps"])
            field = sample(model, xyz, contexts.pop(stage), seed=seed, progress=progress, **options)
            del model
            mx.clear_cache()
            level = spec["mc_threshold"] if mc_threshold is None else mc_threshold
            sdf = np.asarray(field.astype(mx.float32))
            if views is not None:
                sdf = views.constrain_field(sdf, xyz, stage, config.patch_size, center, scale, level)
            mesh = extract_mesh(sdf, xyz, stage, config.patch_size, threshold=level)
            if views is not None:
                mesh.apply_scale(1 / scale)
                mesh.apply_translation(center)
        if views is not None:
            mesh.apply_transform(reference_to_world)
        return mesh
