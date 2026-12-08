"""Sparse surface voxelization and marching cubes for the Mac backend."""

import base64

import mlx.core as mx
import numpy as np
import trimesh
from skimage.measure._marching_cubes_lewiner_luts import CASESCLASSIC


# Test each triangle against the union of fine voxels in a patch, expanded by
# one fine voxel on the negative sides to match the CUDA path's positive dilation.
_VOXELIZE = mx.fast.metal_kernel(
    "direct3d_surface_patches",
    ["vertices", "faces", "size", "patch"],
    ["occupied"],
    header="""
    bool separated(float3 axis, float3 a, float3 b, float3 c, float half_size) {
        float pa = dot(axis, a), pb = dot(axis, b), pc = dot(axis, c);
        float extent = half_size * dot(abs(axis), float3(1));
        return min(pa, min(pb, pc)) > extent || max(pa, max(pb, pc)) < -extent;
    }
    """,
    source="""
    uint triangle = thread_position_in_grid.x;
    if (triangle >= faces_shape[0]) return;
    uint3 f = uint3(faces[3 * triangle], faces[3 * triangle + 1], faces[3 * triangle + 2]);
    float3 a = float3(vertices[3 * f.x], vertices[3 * f.x + 1], vertices[3 * f.x + 2]);
    float3 b = float3(vertices[3 * f.y], vertices[3 * f.y + 1], vertices[3 * f.y + 2]);
    float3 c = float3(vertices[3 * f.z], vertices[3 * f.z + 1], vertices[3 * f.z + 2]);
    float p = float(patch[0]);
    int n = size[0];
    int3 low = max(int3(0), int3(floor(min(a, min(b, c)) / p)) - 1);
    int3 high = min(int3(n - 1), int3(floor((max(a, max(b, c)) + 1.0f) / p)));
    float3 e0 = b - a, e1 = c - b, e2 = a - c;
    float3 normal = cross(e0, e1);
    float3 edges[3] = {e0, e1, e2};
    const float h = (p + 1.0f) * 0.5f;
    for (int x = low.x; x <= high.x; ++x) {
      for (int y = low.y; y <= high.y; ++y) {
        for (int z = low.z; z <= high.z; ++z) {
          float3 center = float3(x, y, z) * p + (p - 1.0f) * 0.5f;
          float3 av = a - center, bv = b - center, cv = c - center;
          if (any(min(av, min(bv, cv)) > h) || any(max(av, max(bv, cv)) < -h)
              || separated(normal, av, bv, cv, h)) continue;
          bool miss = false;
          for (int j = 0; j < 3 && !miss; ++j) {
            float3 e = edges[j];
            miss = separated(float3(0, -e.z, e.y), av, bv, cv, h)
                || separated(float3(e.z, 0, -e.x), av, bv, cv, h)
                || separated(float3(-e.y, e.x, 0), av, bv, cv, h);
          }
          if (!miss) atomic_store_explicit(occupied + (x * n + y) * n + z, 1, memory_order_relaxed);
        }
      }
    }
    """,
    atomic_outputs=True,
)


def load_mesh(path):
    mesh = trimesh.load_scene(path, process=False).to_geometry()
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
        raise ValueError(f"{path} contains no triangle mesh.")
    return mesh


def _mesh_normalization(mesh):
    bounds = mesh.bounds
    extent = (bounds[1] - bounds[0]).max()
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError("The mesh must have a finite, nonzero extent.")
    return bounds.mean(axis=0), 0.95 / extent


def normalize_mesh(mesh):
    center, scale = _mesh_normalization(mesh)
    return (mesh.vertices - center) * scale


def surface_patches(vertices, faces, resolution, patch_size):
    """Return the XYZ patch indices of an already normalized mesh."""
    if resolution < 2 or patch_size < 1 or resolution % patch_size:
        raise ValueError("The resolution must be a positive multiple of the patch size.")
    vertices = mx.array((vertices + 0.5) * (resolution - 1), dtype=mx.float32)
    faces = mx.array(faces, dtype=mx.int32)
    if not len(faces):
        raise ValueError("The mesh has no triangles.")
    size = resolution // patch_size
    (mask,) = _VOXELIZE(
        inputs=[vertices, faces, mx.array([size]), mx.array([patch_size])],
        grid=(len(faces), 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(size, size, size)],
        output_dtypes=[mx.int32],
        init_value=0,
    )
    return np.argwhere(np.asarray(mask)).astype(np.int32)


def coarse_patches(mesh, resolution, patch_size, max_tokens, *, return_transform=False):
    """Optionally return the center and scale mapping mesh positions to the voxel grid."""
    center, normalization = _mesh_normalization(mesh)
    vertices = (mesh.vertices - center) * normalization
    scale = 1.0
    while scale >= 1 / resolution:
        coords = surface_patches(vertices * scale, mesh.faces, resolution, patch_size)
        if not len(coords):
            raise ValueError("The coarse mesh produced no surface patches.")
        if len(coords) <= max_tokens:
            return (coords, center, normalization * scale) if return_transform else coords
        # Surface token count grows roughly with area. Recheck after each resize.
        scale *= min(0.99, max(0.5, (max_tokens / len(coords)) ** 0.5))
    raise ValueError(f"The coarse geometry cannot fit the limit of {max_tokens} patches.")


_CORNERS = np.array(
    [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0)],
    dtype=np.int32,
)
_EDGES = np.array([(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)])
_CASES = np.frombuffer(base64.b64decode(CASESCLASSIC[1]), dtype=np.int8).reshape(CASESCLASSIC[0])


def extract_mesh(sdf, coords, resolution, patch_size, threshold=0.0, chunk=128):
    """March only cells with all eight observed samples, including patch seams."""
    size = resolution // patch_size
    coords = np.asarray(coords, dtype=np.int32)
    samples = np.asarray(sdf, dtype=np.float32).reshape(len(coords), -1) - threshold
    if not len(coords):
        raise ValueError("The sparse SDF is empty.")
    patches = np.full((size + 1,) * 3, -1, dtype=np.int32)
    patches[tuple(coords.T)] = np.arange(len(coords), dtype=np.int32)

    local = np.indices((patch_size,) * 3, dtype=np.int32).reshape(3, -1).T
    corners = local[:, None, :] + _CORNERS
    corner_patches = corners // patch_size
    corner_indices = corners % patch_size @ np.array([patch_size**2, patch_size, 1], dtype=np.int32)
    stride = np.array([resolution**2, resolution, 1], dtype=np.int64)
    endpoints, fractions = [], []
    for start in range(0, len(coords), chunk):
        origin = coords[start:start + chunk, None, None, :]
        corner_coords = origin + corner_patches
        owners = patches[tuple(np.moveaxis(corner_coords, -1, 0))]
        values = samples[np.maximum(owners, 0), corner_indices]
        cases = np.packbits(values < 0, axis=-1, bitorder="little")[..., 0]
        valid = (cases != 0) & (cases != 255) & (owners >= 0).all(axis=-1)
        if not valid.any():
            continue
        batch, cells = np.nonzero(valid)
        rows = _CASES[cases[batch, cells]]
        cube, slots = np.nonzero(rows >= 0)
        edge = _EDGES[rows[cube, slots]]
        cell_vertices = origin[batch, 0, 0] * patch_size + local[cells]
        keys = cell_vertices[cube, None, :] + _CORNERS[edge]
        keys = keys @ stride
        edge_sdf = values[batch[cube, None], cells[cube, None], edge]
        t = edge_sdf[:, 0] / (edge_sdf[:, 0] - edge_sdf[:, 1])
        reverse = keys[:, 0] > keys[:, 1]
        delta = np.abs(keys[:, 0] - keys[:, 1])
        axis = 2 - (delta >= resolution).astype(np.int32) - (delta >= resolution**2)
        endpoints.append(3 * keys.min(axis=1) + axis)
        fractions.append(np.where(reverse, 1 - t, t))

    if not endpoints:
        raise ValueError("No surface crosses the marching cubes threshold.")
    edges, first, faces = np.unique(np.concatenate(endpoints), return_index=True, return_inverse=True)
    start = edges // 3
    xyz = np.stack((start // resolution**2, start // resolution % resolution, start % resolution), axis=1)
    direction = np.eye(3, dtype=np.int32)[edges % 3]
    vertices = xyz + direction * np.concatenate(fractions)[first, None]
    mesh = trimesh.Trimesh(vertices=vertices / (resolution - 1) - 0.5, faces=faces.reshape(-1, 3), process=False)
    mesh.fix_normals()
    return mesh
