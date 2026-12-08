"""Measure the published-size voxel block on the local Apple Silicon GPU."""

import argparse
import statistics
import time
from dataclasses import replace

import mlx.core as mx
import numpy as np
from mlx.utils import tree_map

from .model import Config, Layout, PixelBlock
from .train import MIB, configure_metal


def measure(block, voxels, tokens, layout, tile, repeat):
    array = block(voxels, tokens, layout, tile)
    mx.eval(array)
    mx.clear_cache()
    mx.reset_peak_memory()
    takes = []
    for _ in range(repeat):
        start = time.perf_counter()
        array = block(voxels, tokens, layout, tile)
        mx.eval(array)
        takes.append(time.perf_counter() - start)
    milliseconds = 1000 * statistics.median(takes)
    print(f"{str(voxels.dtype):<15} tile {tile:>3} | {milliseconds:8.1f} ms | "
          f"{mx.get_peak_memory() / MIB:7.1f} MiB peak", flush=True)
    return array


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patches", type=int, default=2048)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--tiles", type=int, nargs="+", default=[64, 128, 256, 512])
    args = parser.parse_args()
    if args.patches < 1 or args.repeat < 1 or min(args.tiles) < 1:
        parser.error("Patch count, repetitions and tiles must be positive.")
    info = configure_metal()
    mx.random.seed(42)
    config = replace(Config(), hidden_size=1536, num_heads=16, patch_size=8, window_size=32, shift_window=16)
    points = np.indices((64,) * 3, dtype=np.int32).reshape(3, -1).T
    radial = np.linalg.norm(points - 31.5, axis=1)
    points = points[(24 < radial) & (radial < 28)]
    if args.patches > len(points):
        parser.error(f"Choose at most {len(points)} patches.")
    indices = np.random.default_rng(42).choice(len(points), args.patches, replace=False)
    coords = np.column_stack((np.zeros(args.patches, dtype=np.int32), points[indices]))
    layout = Layout(coords, config)
    block = PixelBlock(config).eval()
    weight = block.parameters()
    voxels = mx.random.normal((args.patches, 512, 8))
    tokens = mx.random.normal((args.patches, 1536))
    mx.eval(weight, voxels, tokens)
    print(f"{info['device_name']} | {info['architecture']} | {args.patches} patches | one voxel block", flush=True)
    baseline = np.array(measure(block, voxels, tokens, layout, 128, args.repeat), copy=True)
    block.update(tree_map(lambda x: x.astype(mx.bfloat16), weight))
    reduced_voxels, reduced_tokens = (item.astype(mx.bfloat16) for item in (voxels, tokens))
    mx.eval(block.parameters(), reduced_voxels, reduced_tokens)
    del weight, voxels, tokens
    reference = None
    for tile in args.tiles:
        output = measure(block, reduced_voxels, reduced_tokens, layout, tile, args.repeat)
        if reference is None:
            reference = output
        elif not bool(mx.allclose(output, reference, rtol=0.01, atol=0.03)):
            raise ValueError(f"Decoder results diverged at tile size {tile}.")
    error = np.mean(np.abs(np.asarray(reference.astype(mx.float32)) - baseline))
    print(f"Mean absolute BF16 error versus FP32: {error:.5f}")


if __name__ == "__main__":
    main()
