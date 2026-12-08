"""Reconstruct a visual hull and constrain sparse TSDF samples with calibrated silhouettes."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage
from skimage.measure import marching_cubes

_SDF_TRUNCATION = 1 / 64
_GRID_BATCH = 131072


def _vector(value, size, name):
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (size,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain {size} finite values.")
    return vector


def _camera_pose(config, target):
    if "camera_to_world" in config:
        pose = np.asarray(config["camera_to_world"], dtype=np.float64)
        if pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.allclose(pose[3], [0, 0, 0, 1]):
            raise ValueError("camera_to_world must be a finite 4×4 affine transform.")
        rotation = pose[:3, :3]
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or np.linalg.det(rotation) <= 0:
            raise ValueError("camera_to_world must use a right-handed, orthonormal rotation.")
        return pose

    eye = _vector(config["eye"], 3, "eye")
    target = _vector(config.get("target", target), 3, "target")
    up = _vector(config.get("up", (0, 1, 0)), 3, "up")
    back = eye - target
    length = np.linalg.norm(back)
    if length <= 1e-12:
        raise ValueError("eye and target must differ.")
    back /= length
    right = np.cross(up, back)
    length = np.linalg.norm(right)
    if length <= 1e-12:
        raise ValueError("Camera up vector must not be parallel to the viewing direction.")
    right /= length
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((right, np.cross(back, right), back))
    pose[:3, 3] = eye
    return pose


def _intrinsics(config, size):
    width, height = size
    if "intrinsics" in config:
        values = _vector(config["intrinsics"], 4, "intrinsics (fx, fy, cx, cy)")
        if np.any(values[:2] <= 0):
            raise ValueError("Camera focal lengths must be positive.")
        return tuple(values)

    fov = float(config["fov_y_degrees"])
    if not 0 < fov < 180:
        raise ValueError("fov_y_degrees must be between 0 and 180.")
    focal = height / (2 * np.tan(np.deg2rad(fov) / 2))
    return focal, focal, (width - 1) / 2, (height - 1) / 2


def _open_image(path, mode):
    with Image.open(path) as source:
        return source.convert(mode)


def _foreground_alpha(image, original_mode, config, parent):
    if "mask" in config:
        alpha = _open_image(parent / config["mask"], "L")
        if alpha.size != image.size:
            raise ValueError("A view's mask must have the same size as its image.")
        return alpha

    if config.get("white_background", False):
        white = (np.asarray(image)[..., :3] >= 245).all(axis=-1)
        seed = np.zeros_like(white)
        seed[[0, -1], :] = True
        seed[:, [0, -1]] = True
        background = ndimage.binary_propagation(seed & white, mask=white)
        if not background.any():
            raise ValueError("White background detection found no border-connected white pixels.")
        return Image.fromarray((~background).astype(np.uint8) * 255)

    if "A" in original_mode or image.getchannel("A").getextrema()[0] < 255:
        return image.getchannel("A")
    raise ValueError("A view requires RGBA transparency, a grayscale mask, or white_background: true.")


@dataclass(frozen=True)
class CalibratedView:
    pose: np.ndarray
    intrinsics: tuple
    distance: np.ndarray

    def signed_distance(self, points, margin_px):
        """Project into the mask and express its signed pixel distance in world units."""
        camera = (points - self.pose[:3, 3]) @ self.pose[:3, :3]
        depth = -camera[:, 2]
        positive_depth = np.maximum(depth, 1e-8)
        fx, fy, cx, cy = self.intrinsics
        u = camera[:, 0] * fx / positive_depth + cx
        v = -camera[:, 1] * fy / positive_depth + cy
        pixels = ndimage.map_coordinates(self.distance, (v, u), order=1, mode="nearest", prefilter=False)
        height, width = self.distance.shape
        edge = np.maximum.reduce((-u - .5, u - width + .5, -v - .5, v - height + .5))
        signed = (np.maximum(pixels - margin_px, edge) * positive_depth / np.sqrt(fx * fy))
        return np.where(depth > 0, signed, 1e-8 - depth).astype(np.float32)


@dataclass(frozen=True)
class MultiViewInput:
    views: tuple[CalibratedView, ...]
    reference_index: int
    reference_image: Image.Image
    bounds: np.ndarray | None
    hull_resolution: int = 128
    margin_px: float = 1.0

    @classmethod
    def from_manifest(cls, path):
        path = Path(path)
        spec = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(spec, dict) or not isinstance(spec.get("views"), list):
            raise ValueError("The manifest must contain a views list.")
        entries = spec["views"]
        reference = spec.get("reference", 0)
        if len(entries) < 2:
            raise ValueError("Multi-view geometry requires at least two calibrated views.")
        if type(reference) is not int or not 0 <= reference < len(entries):
            raise ValueError("reference must be a valid zero-based index into views.")
        resolution = spec.get("hull_resolution", 128)
        if type(resolution) is not int or not 16 <= resolution <= 384:
            raise ValueError("hull_resolution must be an integer from 16 to 384.")
        margin = float(spec.get("margin_px", 1.0))
        if not np.isfinite(margin) or margin < 0:
            raise ValueError("margin_px must be finite and nonnegative.")
        bounds = None
        if "bounds" in spec:
            bounds = np.asarray(spec["bounds"], dtype=np.float64)
            if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]):
                raise ValueError("bounds must give two finite XYZ corners with min < max on all axes.")

        views = []
        reference_image = None
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise ValueError(f"View {index} must be a camera object.")
            try:
                with Image.open(path.parent / entry["image"]) as source:
                    original_mode = source.mode
                    image = source.convert("RGBA")
                alpha = _foreground_alpha(image, original_mode, entry, path.parent)
                foreground = np.asarray(alpha) >= 128
                if not foreground.any() or foreground.all():
                    raise ValueError("The silhouette needs both foreground and background pixels.")
                if foreground[0].any() or foreground[-1].any() or foreground[:, 0].any() or foreground[:, -1].any():
                    raise ValueError("The silhouette touches the image edge. Include the whole object and some background.")
                distance = ndimage.distance_transform_edt(~foreground)
                distance -= ndimage.distance_transform_edt(foreground)
                distance -= np.sign(distance) * .5
                views.append(CalibratedView(
                    _camera_pose(entry, spec.get("target", (0, 0, 0))),
                    _intrinsics(entry, image.size),
                    distance.astype(np.float32),
                ))
            except (KeyError, OSError, TypeError, ValueError) as error:
                raise ValueError(f"View {index}: {error}") from error
            if index == reference:
                image.putalpha(alpha)
                reference_image = image

        eyes = np.array([view.pose[:3, 3] for view in views])
        if np.max(np.linalg.norm(eyes - eyes[0], axis=1)) <= 1e-8:
            raise ValueError("The cameras must observe the object from different positions.")
        return cls(tuple(views), reference, reference_image, bounds, resolution, margin)

    @property
    def reference_rotation(self):
        return self.views[self.reference_index].pose[:3, :3]

    def distance(self, points):
        distance = self.views[0].signed_distance(points, self.margin_px)
        for view in self.views[1:]:
            np.maximum(distance, view.signed_distance(points, self.margin_px), out=distance)
        return distance

    def visual_hull(self):
        if self.bounds is None:
            raise ValueError("Set bounds in the manifest to create a mesh from silhouettes.")
        lo, hi = self.bounds
        step = (hi - lo).max() / (self.hull_resolution - 1)
        dimensions = np.ceil((hi - lo) / step).astype(int) + 3
        axes = [np.linspace(a - step, b + step, n) for a, b, n in zip(lo, hi, dimensions)]
        field = np.empty(int(np.prod(dimensions)), dtype=np.float32)
        for start in range(0, len(field), _GRID_BATCH):
            stop = min(start + _GRID_BATCH, len(field))
            indices = np.unravel_index(np.arange(start, stop), dimensions)
            points = np.column_stack([axis[index] for axis, index in zip(axes, indices)])
            box_distance = np.maximum(lo - points, points - hi).max(axis=1)
            field[start:stop] = np.maximum(self.distance(points), box_distance)
        if field.min() >= 0:
            raise ValueError("Silhouettes have no common volume inside bounds. Check the camera poses and masks.")
        spacing = tuple(axis[1] - axis[0] for axis in axes)
        vertices, faces, _, _ = marching_cubes(
            field.reshape(dimensions), level=0, spacing=spacing, gradient_direction="ascent",
            allow_degenerate=False,
        )
        vertices += np.array([axis[0] for axis in axes])
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        mesh.fix_normals(multibody=True)
        return mesh

    def constrain_field(self, sdf, coords, resolution, patch_size, center, scale, threshold):
        """Intersect the sampled surface with the silhouettes, in calibrated world coordinates."""
        result = np.array(sdf, dtype=np.float32, copy=True).reshape(len(coords), -1)
        offsets = np.indices((patch_size,) * 3, dtype=np.int32).reshape(3, -1).T
        batch = max(1, _GRID_BATCH // len(offsets))
        for start in range(0, len(coords), batch):
            stop = min(start + batch, len(coords))
            voxel = coords[start:stop, None, :] * patch_size + offsets
            aligned = (voxel.reshape(-1, 3) / (resolution - 1) - .5) / scale + center
            world = aligned @ self.reference_rotation.T
            hull = self.distance(world).reshape(stop - start, -1) * (scale / _SDF_TRUNCATION)
            np.maximum(result[start:stop], threshold + hull, out=result[start:stop])
        return result
