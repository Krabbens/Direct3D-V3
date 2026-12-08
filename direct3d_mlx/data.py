"""Stream mesh geometry from Google Scanned Objects and build sparse TSDF pairs."""

import fcntl
import hashlib
import io
import os
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
import trimesh
from PIL import Image

from .geometry import normalize_mesh, surface_patches

REPO = "hugging-3d/gso-objects"
REVISION = "ee2e4626a191aaea219749b67ff50b07878a9ff3"
CREDIT = '"Google Scanned Objects", Copyright 2020 Google LLC, CC BY 4.0.'
IMAGE_SIZE = 32
CONTEXT_DIM = 4 * 4 * 3 + 2
TRUNCATION = 1 / 64
_CACHE_VERSION = 1
_MAX_OBJECT_BYTES = 2 * 1024**2


@dataclass(frozen=True)
class Sample:
    coords: np.ndarray
    sdf: np.ndarray
    images: np.ndarray


def _read_remote(path, limit):
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{path}"
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as response:
                data = response.read(limit + 1)
            if len(data) > limit:
                raise ValueError(f"{path} exceeds the {limit:,}-byte download limit.")
            return data
        except (URLError, TimeoutError) as error:
            if isinstance(error, HTTPError) and error.code not in (429, 500, 502, 503, 504):
                raise
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def read_catalog():
    import pyarrow.parquet as pq

    data = _read_remote("catalog.parquet", 2 * 1024**2)
    return pq.read_table(
        io.BytesIO(data), columns=["object_id", "group", "obj_bytes", "obj_sha256", "flatness"]
    ).to_pylist()


def split_catalog(rows, objects, val_objects, seed):
    if min(objects, val_objects) < 1:
        raise ValueError("Both training and validation require at least one object.")
    candidates = [
        row for row in rows
        if 0 < row["obj_bytes"] <= _MAX_OBJECT_BYTES and (row["flatness"] or 0) >= 0.13
    ]
    rng = np.random.default_rng(seed)
    selected, groups, hashes = [], set(), set()
    for i in rng.permutation(len(candidates)):
        row = candidates[i]
        group = row["group"] or row["object_id"]
        digest = row["obj_sha256"]
        if group in groups or digest in hashes:
            continue
        selected.append(row)
        groups.add(group)
        hashes.add(digest)
        if len(selected) == objects + val_objects:
            return selected[:objects], selected[objects:]
    raise ValueError(f"The catalog contains only {len(selected)} eligible object groups.")


def rgb_context(images):
    """Return local model image patches, including normalized 2D coordinates."""
    pixels = np.asarray(images, dtype=np.float32) / 127.5 - 1
    count, size, _, channels = pixels.shape
    grid, edge = size // 4, 4
    pixels = pixels.reshape(count, grid, edge, grid, edge, channels)
    patches = pixels.transpose(0, 1, 3, 2, 4, 5).reshape(count, grid**2, -1)
    xy = np.moveaxis(np.indices((grid, grid), dtype=np.float32), 0, -1).reshape(1, grid**2, 2)
    xy = (xy + 0.5) * 2 / grid - 1
    return np.concatenate((patches, np.broadcast_to(xy, (count, grid**2, 2))), axis=-1)


def local_image(image):
    if not isinstance(image, Image.Image):
        with Image.open(image) as source:
            image = source.copy()
    if image.mode == "RGBA":
        image = Image.alpha_composite(Image.new("RGBA", image.size, (127, 127, 127, 255)), image)
    return np.asarray(image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC))


def _clay_images(vertices, faces):
    import point_cloud_utils as pcu

    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    row, col = (np.indices((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32).reshape(2, -1) + 0.5) / IMAGE_SIZE
    row, col = row - 0.5, col - 0.5
    output = []
    for azimuth in (0.25, 2.25, 4.35):
        toward = np.array([np.sin(azimuth), 0.4, np.cos(azimuth)], dtype=np.float32)
        toward /= np.linalg.norm(toward)
        right = np.cross(np.array([0, 1, 0], dtype=np.float32), toward)
        right /= np.linalg.norm(right)
        up = np.cross(toward, right)
        origins = toward * 2 + 1.15 * (col[:, None] * right - row[:, None] * up)
        directions = np.broadcast_to(-toward, origins.shape).copy()
        hit, _, _ = pcu.ray_mesh_intersection(vertices, faces, origins, directions)
        mask = hit >= 0
        light = (toward + 0.5 * up + 0.3 * right) / np.sqrt(1 + 0.5**2 + 0.3**2)
        image = np.full(IMAGE_SIZE**2, 127, dtype=np.uint8)
        image[mask] = 155 + 95 * np.maximum(0, normals[hit[mask]] @ light)
        output.append(np.repeat(image.reshape(IMAGE_SIZE, IMAGE_SIZE, 1), 3, axis=2))
    return np.stack(output)


def prepare_mesh(mesh, resolution, patch_size):
    import point_cloud_utils as pcu

    vertices = normalize_mesh(mesh).astype(np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    if not mesh.is_watertight:
        vertices, faces = pcu.make_mesh_watertight(vertices, faces, resolution=12000, seed=2170)
    # Positive volume makes normals and winding signs consistent across sources.
    solid = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    solid.fix_normals(multibody=True)
    faces = np.asarray(solid.faces, dtype=np.int32)
    vertices = np.asarray(solid.vertices, dtype=np.float32)
    coords = surface_patches(vertices, faces, resolution, patch_size)
    # Keep one neighbor on each side so marching cubes sees samples across seams.
    size = resolution // patch_size
    offsets = np.indices((3, 3, 3), dtype=np.int32).reshape(3, -1).T - 1
    neighborhood = (coords[:, None, :] + offsets).reshape(-1, 3)
    coords = np.unique(neighborhood[((neighborhood >= 0) & (neighborhood < size)).all(axis=1)], axis=0)
    if not len(coords):
        raise ValueError("Preprocessing produced no surface patches.")
    offsets = np.indices((patch_size,) * 3, dtype=np.float32).reshape(3, -1).T
    chunks = []
    for start in range(0, len(coords), 1024):
        points = coords[start:start + 1024, None, :].astype(np.float32) * patch_size + offsets
        points = points.reshape(-1, 3) / (resolution - 1) - 0.5
        sdf, _, _ = pcu.signed_distance_to_mesh(points, vertices, faces)
        chunks.append(np.clip(sdf.reshape(-1, len(offsets)) / TRUNCATION, -1, 1).astype(np.float16))
    sdf = np.concatenate(chunks)
    if not (np.isfinite(sdf).all() and sdf.min() < 0 < sdf.max()):
        raise ValueError("Preprocessing needs a finite field with both interior and exterior points.")
    return Sample(coords, sdf, _clay_images(vertices, faces))


class SampleCache:
    """Optional disk LRU. Raw OBJ files are never written to disk by the loader."""

    def __init__(self, path, byte_limit):
        self.path = Path(path)
        self.byte_limit = byte_limit
        if byte_limit:
            self.path.mkdir(exist_ok=True, parents=True)
            with (self.path / ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                for path in self.path.glob("gso-*.part"):
                    path.unlink()
                self._evict(0)

    def _evict(self, required):
        entries = []
        for path in self.path.glob("gso-*.npz"):
            info = path.stat()
            entries.append((info.st_mtime, info.st_size, path))
        total = sum(entry[1] for entry in entries)
        for _, length, path in sorted(entries):
            if total + required <= self.byte_limit:
                break
            path.unlink()
            total -= length

    def get(self, name):
        if not self.byte_limit:
            return None
        with (self.path / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = self.path / name
            if not path.is_file():
                return None
            try:
                with np.load(path, allow_pickle=False) as archive:
                    sample = Sample(archive["coords"], archive["sdf"], archive["images"])
            except (OSError, ValueError, KeyError):
                path.unlink()
                return None
            os.utime(path, None)
            return sample

    def put(self, name, sample):
        if not self.byte_limit:
            return
        buffer = io.BytesIO()
        np.savez_compressed(buffer, coords=sample.coords, sdf=sample.sdf, images=sample.images)
        size = buffer.getbuffer().nbytes
        if size > self.byte_limit:
            return
        with (self.path / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            target = self.path / name
            target.unlink(missing_ok=True)
            self._evict(size)
            with NamedTemporaryFile(dir=self.path, prefix="gso-", suffix=".part") as tmp:
                tmp.write(buffer.getbuffer())
                tmp.flush()
                # Link the completed file under the cache name before closing it.
                os.link(tmp.name, target)


class GSOStream:
    def __init__(self, resolution, patch_size, cache_dir, cache_bytes):
        self.resolution = resolution
        self.patch_size = patch_size
        self.cache = SampleCache(cache_dir, cache_bytes)
        self.downloaded_bytes = 0
        self.downloaded_objects = 0

    def load(self, row):
        filename = f"gso-{_CACHE_VERSION}-{REVISION[:8]}-{self.resolution}-{self.patch_size}-{row['obj_sha256']}.npz"
        cached = self.cache.get(filename)
        if cached is not None:
            return cached
        object_id = quote(row["object_id"], safe="")
        raw = _read_remote(f"objects/{object_id}/model.obj", _MAX_OBJECT_BYTES)
        if hashlib.sha256(raw).hexdigest() != row["obj_sha256"]:
            raise ValueError(f"Geometry checksum mismatch for {row['object_id']}.")
        self.downloaded_bytes += len(raw)
        self.downloaded_objects += 1
        mesh = trimesh.load_scene(io.BytesIO(raw), file_type="obj", skip_materials=True).to_geometry()
        if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
            raise ValueError(f"No triangles in {row['object_id']}.")
        sample = prepare_mesh(mesh, self.resolution, self.patch_size)
        self.cache.put(filename, sample)
        return sample
