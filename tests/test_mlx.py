"""Regression tests for Metal patch sampling, sparse attention and checkpoint IO."""

import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
import trimesh
from mlx.utils import tree_flatten, tree_map

from direct3d_mlx.geometry import extract_mesh, normalize_mesh, surface_patches
from direct3d_mlx.model import Config, SparseDiT, Windows
from direct3d_mlx.train import read_checkpoint, save_checkpoint


@unittest.skipUnless(mx.metal.is_available(), "Requires Apple Silicon Metal")
class MacBackendTests(unittest.TestCase):
    def test_padded_attention_does_not_mix_windows_or_batches(self):
        coords = np.array([
            [0, 0, 0, 0], [0, 4, 0, 1], [1, 0, 0, 0], [1, 1, 0, 0],
            [0, 2, 0, 0], [0, 1, 0, 0], [1, 2, 0, 0], [1, 3, 0, 0],
            [0, 5, 0, 0], [0, 6, 0, 0], [0, 7, 0, 0],
        ], dtype=np.int32)
        rng = np.random.default_rng(42)
        q, k, v = rng.standard_normal((3, len(coords), 2, 16)).astype(np.float32)
        partition = coords.copy()
        partition[:, 1:] //= 4
        expected = np.empty_like(q)
        for group in np.unique(partition, axis=0):
            ids = np.flatnonzero(np.all(partition == group, axis=1))
            qi, ki, vi = (a[ids].transpose(1, 0, 2) for a in (q, k, v))
            scores = qi @ ki.transpose(0, 2, 1) / 4
            probabilities = np.exp(scores - scores.max(axis=-1, keepdims=True))
            expected[ids] = ((probabilities / probabilities.sum(axis=-1, keepdims=True)) @ vi).transpose(1, 0, 2)
        actual = Windows(coords, 4, 0)(mx.array(q), mx.array(k), mx.array(v))
        # Metal SDPA and the NumPy reference use different intermediate rounding.
        np.testing.assert_allclose(np.asarray(actual), expected, atol=4e-3)

    def test_patch_voxelization_matches_fine_grid(self):
        mesh = trimesh.creation.icosphere(subdivisions=1)
        vertices = normalize_mesh(mesh)
        fine = surface_patches(vertices, mesh.faces, 24, 1)
        coarse = surface_patches(vertices, mesh.faces, 24, 4)
        np.testing.assert_array_equal(coarse, np.unique(fine // 4, axis=0))

    def test_marching_cubes_welds_patch_seams(self):
        res, patch = 24, 4
        xyz = np.indices((res // patch,) * 3, dtype=np.int32).reshape(3, -1).T
        local = np.indices((patch,) * 3, dtype=np.int32).reshape(3, -1).T
        positions = (xyz[:, None, :] * patch + local) / (res - 1) - 0.5
        field = np.linalg.norm(positions, axis=-1) - 0.3
        mesh = extract_mesh(field, xyz, res, patch, chunk=11)
        self.assertTrue(mesh.is_watertight)
        self.assertAlmostEqual(mesh.volume, 4 * np.pi * 0.3**3 / 3, delta=0.005)

    def test_resume_restores_weights_and_optimizer(self):
        config = Config(hidden_size=32, depth=1, num_decoder_blocks=1, patch_size=2)
        model = SparseDiT(config)
        weights = model.parameters()
        optimizer = optim.AdamW(1e-4)
        optimizer.init(weights)
        weights = optimizer.apply_gradients(tree_map(mx.ones_like, weights), weights)
        mx.eval(weights, optimizer.state)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "resume.safetensors"
            save_checkpoint(path, weights, optimizer, {"version": 1, "step": 1})
            reloaded, state, meta = read_checkpoint(path)
        self.assertEqual(meta["step"], 1)
        self.assertEqual(int(state["step"]), 1)
        expected = dict(tree_flatten(weights))
        for name, value in reloaded:
            np.testing.assert_array_equal(np.asarray(value), np.asarray(expected[name]))


if __name__ == "__main__":
    unittest.main()
