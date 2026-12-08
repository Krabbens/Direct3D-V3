"""Export a Direct3D-V3 mesh with Metal-backed MLX inference."""

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np

from .data import local_image, rgb_context
from .geometry import coarse_patches, extract_mesh, load_mesh
from .model import Config, SparseDiT
from .multiview import MultiViewInput
from .pipeline import DEFAULT_MODEL, RESOLUTIONS, Direct3DV3MLXPipeline
from .sampling import sample
from .train import configure_metal, read_checkpoint


def _local_run(args, dtype):
    weights, _, metadata = read_checkpoint(args.trained)
    config = Config(**metadata["config"])
    resolution = metadata["resolution"]
    if args.resolution is not None and args.resolution != resolution:
        raise ValueError(f"This checkpoint was trained at {resolution}³.")
    model = SparseDiT(config, args.tile)
    model.load_weights([(key, value.astype(dtype)) for key, value in weights], strict=True)
    mx.eval(model.parameters())
    mesh = load_mesh(args.coarse_mesh)
    xyz = coarse_patches(mesh, resolution, config.patch_size, args.max_tokens)
    # The local trainer includes neighboring patches so the zero level set can span patch seams.
    offsets = np.indices((3, 3, 3), dtype=np.int32).reshape(3, -1).T - 1
    expanded = (xyz[:, None, :] + offsets).reshape(-1, 3)
    valid = ((expanded >= 0) & (expanded < resolution // config.patch_size)).all(axis=1)
    xyz = np.unique(expanded[valid], axis=0)
    if len(xyz) > args.max_tokens:
        raise ValueError(f"The local mesh halo needs {len(xyz)} patches. Increase --max-tokens.")
    context = mx.array(rgb_context(local_image(args.image)[None])).astype(dtype)
    sdf = sample(
        model, xyz, context, steps=args.steps if args.steps is not None else 15, seed=args.seed,
        guidance_scale=args.cfg if args.cfg is not None else 2.0,
        progress=lambda i, total: print(f"{resolution}³: {i}/{total}", flush=True),
    )
    level = 0.0 if args.mc_threshold is None else args.mc_threshold
    return extract_mesh(np.asarray(sdf.astype(mx.float32)), xyz, resolution, config.patch_size, threshold=level)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    image = parser.add_mutually_exclusive_group(required=True)
    image.add_argument("--image", type=Path, help="Foreground RGBA image for the pretrained checkpoint.")
    image.add_argument("--context", type=Path, help="Single-stage DINOv3 context as an NPY array.")
    image.add_argument("--views", type=Path, help="JSON manifest of calibrated views and silhouette masks.")
    parser.add_argument("--coarse-mesh", type=Path, help="Aligned OBJ, GLB or PLY. Optional with --views.")
    parser.add_argument("--hull-only", action="store_true", help="Export the visual hull without running diffusion.")
    parser.add_argument("--output", type=Path, default=Path("output/mlx.glb"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", type=Path, help="Published or compatible PyTorch stage weights.")
    source.add_argument("--trained", type=Path, help="Checkpoint produced by direct3d_mlx.train.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision")
    parser.add_argument("--image-encoder", help="DINOv3 model ID or local checkpoint directory.")
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--single-stage", action="store_true")
    parser.add_argument("--resolution", type=int)
    parser.add_argument("--precision", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--bits", type=int, choices=(0, 4, 8), default=0)
    parser.add_argument("--tile", type=int, default=256)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--mc-threshold", type=float)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--cfg", type=float)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.max_tokens <= 0 or args.tile <= 0:
        parser.error("--max-tokens and --tile must be positive.")
    if not args.views and not args.coarse_mesh:
        parser.error("Provide --coarse-mesh or calibrated --views.")
    if args.hull_only and (not args.views or args.coarse_mesh or args.checkpoint or args.trained):
        parser.error("--hull-only requires --views with reconstruction bounds.")
    if args.trained and (args.context or args.bits):
        parser.error("Use --image and unquantized weights with a locally trained checkpoint.")
    if args.trained and args.views:
        parser.error("Calibrated --views use the published geometry checkpoint.")
    if not args.trained and args.resolution is not None and args.resolution not in RESOLUTIONS:
        parser.error(f"Choose a published stage from {RESOLUTIONS}.")
    views = MultiViewInput.from_manifest(args.views) if args.views else None
    if views is not None and args.coarse_mesh is None and views.bounds is None:
        parser.error("Set bounds in the views manifest to create a mesh without --coarse-mesh.")
    if args.hull_only:
        mesh = views.visual_hull()
        args.output.parent.mkdir(exist_ok=True, parents=True)
        mesh.export(args.output)
        print(f"{args.output} | {len(mesh.faces):,} triangles | visual hull")
        return
    info = configure_metal()
    print(f"{info['device_name']} | {args.precision}", flush=True)
    dtype = mx.bfloat16 if args.precision == "bf16" else mx.float16
    if args.trained:
        mesh = _local_run(args, dtype)
    else:
        pipeline = Direct3DV3MLXPipeline.from_pretrained(
            args.model, dtype=dtype, bits=args.bits, revision=args.revision, local_only=args.local_only,
            image_encoder=args.image_encoder, tile=args.tile,
        )
        features = np.load(args.context, allow_pickle=False) if args.context else None
        mesh = pipeline(
            args.image, args.coarse_mesh, resolution=args.resolution or 512,
            views=views,
            single_stage=args.single_stage or args.context is not None, checkpoint=args.checkpoint,
            context=features, num_inference_steps=args.steps, guidance_scale=args.cfg, max_tokens=args.max_tokens,
            mc_threshold=args.mc_threshold, seed=args.seed,
            on_sampling_step=lambda r, i, total: print(f"{r}³: {i}/{total}", flush=True),
        )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    mesh.export(args.output)
    print(f"{args.output} | {len(mesh.faces):,} triangles | peak MLX {mx.get_peak_memory() / 1024**3:.2f} GiB")


if __name__ == "__main__":
    main()
