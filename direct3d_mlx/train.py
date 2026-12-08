"""Train the native voxel denoiser from a bounded stream of real 3D meshes."""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from .data import CONTEXT_DIM, CREDIT, REPO, REVISION, TRUNCATION, GSOStream, read_catalog, rgb_context, split_catalog
from .model import Config, Layout, SparseDiT

MIB = 1024**2


def configure_metal():
    if not mx.metal.is_available():
        raise RuntimeError("The MLX backend requires an Apple Silicon GPU.")
    mx.set_default_device(mx.gpu)
    info = mx.device_info()
    mx.set_memory_limit(info["max_recommended_working_set_size"])
    mx.set_cache_limit(min(1024 * MIB, info["memory_size"] // 16))
    return info


def _seams(coords, size):
    index = np.full((size + 1,) * 3, -1, dtype=np.int32)
    index[tuple(coords.T)] = np.arange(len(coords), dtype=np.int32)
    for axis, offset in enumerate(np.eye(3, dtype=np.int32), start=1):
        next_patch = index[tuple((coords + offset).T)]
        valid = np.flatnonzero(next_patch >= 0).astype(np.int32)
        yield axis, mx.array(valid), mx.array(next_patch[valid])


def _imr(pred, seams, allowed):
    total, edges = mx.array(0.0), 0
    for axis, left, right in seams:
        local = mx.diff(pred, axis=axis)
        across = mx.take(pred[left], -1, axis=axis) - mx.take(pred[right], 0, axis=axis)
        total += mx.sum(mx.square(mx.maximum(mx.abs(local) - allowed, 0)))
        total += mx.sum(mx.square(mx.maximum(mx.abs(across) - allowed, 0)))
        edges += local.size + across.size
    return total / max(edges, 1)


def _inputs(sample, config, resolution, seed, training):
    key_t, key_noise, key_drop = mx.random.split(mx.random.key(seed), num=3)
    t = mx.random.uniform(low=0.0, high=0.95, shape=(1,), key=key_t)
    clean = mx.array(sample.sdf).astype(mx.float32)
    noisy = t * clean + (1 - t) * mx.random.normal(clean.shape, key=key_noise)
    image = seed % len(sample.images)
    context = mx.array(rgb_context(sample.images[image:image + 1]))
    if training:
        context = context * (mx.random.uniform(key=key_drop) >= 0.1)
    coords = np.column_stack((np.zeros(len(sample.coords), dtype=np.int32), sample.coords))
    layout = Layout(coords, config)
    seams = tuple(_seams(sample.coords, resolution // config.patch_size))
    return clean, noisy, t, context, layout, seams


def save_checkpoint(path, parameters, optimizer, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dict(tree_flatten({"model": parameters, "optimizer": optimizer.state}))
    with NamedTemporaryFile(dir=path.parent, suffix=".safetensors", delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        mx.save_safetensors(str(temp_path), data, {"direct3d_mlx": json.dumps(metadata, sort_keys=True)})
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def read_checkpoint(path):
    weights, info = mx.load(str(path), return_metadata=True)
    metadata = json.loads(info["direct3d_mlx"])
    if metadata.get("version") != 1:
        raise ValueError(f"Unrecognized MLX checkpoint version in {path}.")
    model = [(key.removeprefix("model."), value) for key, value in weights.items() if key.startswith("model.")]
    state = [(key.removeprefix("optimizer."), value) for key, value in weights.items() if key.startswith("optimizer.")]
    return model, tree_unflatten(state), metadata


def _row_at(rows, index, seed):
    epoch, offset = divmod(index, len(rows))
    return rows[np.random.default_rng(seed + epoch).permutation(len(rows))[offset]]


def train(args):
    info = configure_metal()
    if args.resolution < 16 or args.resolution > 128 or args.resolution % 4:
        raise ValueError("Choose a local training resolution from 16 to 128, divisible by four.")
    if min(args.steps, args.save_every, args.tile) < 1 or args.cache_mib < 0:
        raise ValueError("Steps, save interval and tile must be positive, and cache size nonnegative.")
    if args.seed < 0 or args.seed + args.steps >= 2**31:
        raise ValueError("The seed and total step count must fit in a nonnegative signed 32-bit integer.")
    if not np.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Learning rate must be finite and positive.")

    dtype = mx.bfloat16 if args.precision == "bf16" else mx.float32
    config = Config(hidden_size=args.width, depth=args.depth, context_dim=CONTEXT_DIM,
                    window_size=max(2, args.resolution // 8), shift_window=max(1, args.resolution // 16))
    if config.depth < 1 or config.hidden_size < 32:
        raise ValueError("Use a positive depth and width of at least 32.")
    mx.random.seed(args.seed)
    model = SparseDiT(config, args.tile)
    model.train()
    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=0.01)
    metadata = {
        "version": 1,
        "config": asdict(config),
        "resolution": args.resolution,
        "precision": args.precision,
        "data": {"repo": REPO, "revision": REVISION, "credit": CREDIT},
        "objects": args.objects,
        "val_objects": args.val_objects,
        "seed": args.seed,
        "lr": args.lr,
    }
    start = 0
    if args.resume:
        weights, state, saved = read_checkpoint(args.checkpoint)
        start = saved.pop("step")
        if metadata != saved:
            raise ValueError("The resumed run needs the same model, data, precision, seed and learning rate.")
        model.load_weights(weights, strict=True)
        optimizer.state = state
    parameters = model.trainable_parameters()
    mx.eval(parameters, optimizer.state)

    loader = GSOStream(args.resolution, config.patch_size, args.cache_dir, args.cache_mib * MIB)
    train_rows, val_rows = split_catalog(read_catalog(), args.objects, args.val_objects, args.seed)
    print(f"{info['device_name']} | {args.precision} | {args.resolution}³ | "
          f"{len(train_rows)} train / {len(val_rows)} validation | cache {args.cache_mib} MiB", flush=True)

    def loss(weights, inputs):
        clean, noisy, t, context, layout, seams = inputs
        model.update(tree_map(lambda x: x.astype(dtype), weights))
        pred = model(noisy, layout, t, context.astype(dtype), clamp=False).astype(mx.float32)
        velocity_error = (pred - clean) / mx.maximum(1 - t, 0.1)
        flow = mx.mean(mx.square(velocity_error))
        limit = 1 / ((args.resolution - 1) * TRUNCATION)
        return flow + 1e-5 * _imr(pred.reshape(-1, *([config.patch_size] * 3)), seams, limit)

    value_and_grad = mx.value_and_grad(loss)
    print(f"Starting at step {start}", flush=True)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="gso") as worker:
        next_sample = worker.submit(loader.load, _row_at(train_rows, start, args.seed)) if start < args.steps else None
        for index in range(start, args.steps):
            begin = time.perf_counter()
            sample = next_sample.result()
            next_sample = (
                worker.submit(loader.load, _row_at(train_rows, index + 1, args.seed))
                if index + 1 < args.steps else None
            )
            inputs = _inputs(sample, config, args.resolution, args.seed + index, training=True)
            result, grads = value_and_grad(parameters, inputs)
            grads, norm = optim.clip_grad_norm(grads, 1.0)
            mx.eval(result, norm)
            if not np.isfinite(float(result)) or not np.isfinite(float(norm)):
                raise FloatingPointError(f"Nonfinite loss or gradient at step {index + 1}.")
            parameters = optimizer.apply_gradients(grads, parameters)
            mx.eval(parameters, optimizer.state)
            step = index + 1
            if step == 1 or step % 10 == 0 or step == args.steps:
                print(f"step {step:>5} | loss {float(result):.5f} | {len(sample.coords)} patches | "
                      f"{time.perf_counter() - begin:.2f} s", flush=True)
            if step % args.save_every == 0 or step == args.steps:
                save_checkpoint(args.checkpoint, parameters, optimizer, {**metadata, "step": step})

    validation = []
    for i, row in enumerate(val_rows):
        sample = loader.load(row)
        value = loss(parameters, _inputs(sample, config, args.resolution, args.seed + 20_000 + i, training=False))
        validation.append(float(value))
    print(f"validation loss {np.mean(validation):.5f} | downloaded {loader.downloaded_objects} objects "
          f"({loader.downloaded_bytes / MIB:.2f} MiB) | peak MLX {mx.get_peak_memory() / MIB:.0f} MiB", flush=True)
    print(f"Checkpoint: {args.checkpoint} (step {max(start, args.steps)})")
    return parameters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--objects", type=int, default=64)
    parser.add_argument("--val-objects", type=int, default=4)
    parser.add_argument("--resolution", type=int, default=64)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--tile", type=int, default=128)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/mlx-cache"))
    parser.add_argument("--cache-mib", type=int, default=64, help="Maximum processed mesh cache (0 disables it).")
    parser.add_argument("--checkpoint", type=Path, default=Path("output/mlx-local.safetensors"))
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.checkpoint.exists() and not args.resume:
        parser.error("The checkpoint already exists. Use --resume or choose a new --checkpoint.")
    if args.resume and not args.checkpoint.is_file():
        parser.error("--resume requires an existing --checkpoint.")
    train(args)


if __name__ == "__main__":
    main()
