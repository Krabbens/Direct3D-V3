"""Camera projection, silhouette intersection and sparse TSDF constraint regression tests."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from direct3d_mlx.multiview import MultiViewInput, _camera_pose


def ellipsoid_mask(eye, center, radii, size, fov):
    pose = _camera_pose({"eye": eye}, center)
    v, u = np.indices((size, size), dtype=np.float64)
    focal = size / (2 * np.tan(np.deg2rad(fov) / 2))
    directions = np.stack(((u - (size - 1) / 2) / focal,
                           ((size - 1) / 2 - v) / focal, -np.ones_like(u)), axis=-1)
    directions = (directions @ pose[:3, :3].T) / radii
    origin = (eye - center) / radii
    a = (directions**2).sum(axis=-1)
    b = 2 * (directions @ origin)
    c = (origin**2).sum() - 1
    foreground = (b**2 - 4 * a * c >= 0) & (b < 0)
    return Image.fromarray(foreground.astype(np.uint8) * 255)


class MultiViewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.center = np.array([0.11, -0.07, 0.19])
        radii = np.array([.31, .23, .42])
        entries = []
        for i, ray in enumerate(([1.7,.3,0], [0,.5,1.7], [-1.6,.24,0], [0,.4,-1.7], [0,1.5,.9])):
            eye = self.center + ray
            mask = ellipsoid_mask(eye, self.center, radii, 128, 48)
            image = Image.new("RGB", mask.size, (35, 83, 108))
            name = f"view-{i}.png"
            camera = {"eye": eye.tolist(), "fov_y_degrees": 48}
            if i == 0:
                camera = {"camera_to_world": _camera_pose(camera, self.center).tolist(),
                          "intrinsics": [128 / (2 * np.tan(np.deg2rad(24)))] * 2 + [63.5, 63.5]}
                image.putalpha(mask)
            elif i == 1:
                image = Image.composite(image, Image.new("RGB", mask.size, "white"), mask)
                camera["white_background"] = True
            else:
                camera["mask"] = f"mask-{i}.png"
                mask.save(self.directory / camera["mask"])
            image.save(self.directory / name)
            entries.append({"image": name, **camera})
        self.spec = {
            "views": entries, "target": self.center.tolist(), "reference": 1,
            "bounds": [(self.center - .55).tolist(), (self.center + .55).tolist()],
            "hull_resolution": 72, "margin_px": 0.5,
        }

    def open(self):
        path = self.directory / "views.json"
        path.write_text(json.dumps(self.spec))
        return MultiViewInput.from_manifest(path)

    def test_mask_intersection_reconstructs_a_watertight_world_space_mesh(self):
        views = self.open()
        self.assertEqual(views.reference_image.mode, "RGBA")
        mesh = views.visual_hull()
        self.assertTrue(mesh.is_watertight)
        np.testing.assert_allclose(mesh.bounds.mean(axis=0), self.center, atol=.035)
        np.testing.assert_allclose(mesh.extents, [.62, .46, .84], atol=.12)

    def test_a_secondary_view_removes_a_surface_hidden_from_reference(self):
        views = self.open()
        # This point is behind the ellipsoid along the reference camera's optical axis.
        ray = views.views[views.reference_index].pose[:3, 2]
        world = self.center - ray * .65
        self.assertLess(float(views.views[views.reference_index].signed_distance(world[None], 0)[0]), 0)
        self.assertGreater(float(views.distance(world[None])[0]), 0)
        rotation = views.reference_rotation
        # The same voxel coordinate maps to two different world points under distinct mesh placements.
        for point, expected_inside in ((self.center, True), (world, False)):
            # Local voxel (1, 1, 1) at resolution 3 is at normalized coordinate (0, 0, 0).
            constrained = views.constrain_field(
                np.array([[-.4]], dtype=np.float32), np.array([[1, 1, 1]]),
                3, 1, point @ rotation, .8, .1,
            )
            self.assertEqual(bool(constrained[0, 0] < .1), expected_inside)

    def test_rejects_views_from_one_camera_position(self):
        self.spec["views"] = [dict(self.spec["views"][0]) for _ in range(2)]
        with self.assertRaisesRegex(ValueError, "different positions"):
            self.open()


if __name__ == "__main__":
    unittest.main()
