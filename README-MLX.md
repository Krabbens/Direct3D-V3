# Direct3D-V3 on Apple Silicon

The MLX backend refines an aligned coarse mesh using the published Direct3D-V3 geometry stages. The training command fits a smaller image-conditioned SparseDiT on native TSDF voxels. Both commands run on Metal through MLX.

## Install

Tested with Python 3.12, MLX 0.32.5 and macOS 26.4.1 on an Apple M5 Pro with 24 GiB unified memory.

```bash
uv venv --python 3.12
uv pip install -r requirements-mlx.txt
```

Install the additional mesh preprocessing and data catalog dependencies for training.

```bash
uv pip install -r requirements-mlx-train.txt
```

## Refine aligned geometry with published weights

Prepare an RGBA foreground render and an aligned OBJ, GLB or PLY. The optional VecShape generation and Qwen image editing from the upstream demo are outside this backend. The default DINOv3 encoder requires access approval from Meta on Hugging Face. Sign in with an account that has access, or pass an approved local checkpoint with `--image-encoder`. [DINOv3 model and access](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m)

```bash
hf auth login
.venv/bin/python -m direct3d_mlx.infer \
  --image foreground.png --coarse-mesh coarse.glb \
  --resolution 512 --output output/refined.glb
```

Each published geometry stage downloads about 4.99 GB of weights on first use. The CLI runs the stages in order up to the requested resolution and holds one geometry stage in memory at a time. Add `--single-stage` to run a single native-resolution stage. Use `--checkpoint` for a local stage safetensors file. [Published geometry checkpoints](https://huggingface.co/wushuang98/Direct3D-V3)

Use `--context features.npy` in place of `--image` to supply precomputed DINOv3 features for a single stage. The expected array has shape `[tokens, 5120]` or `[1, tokens, 5120]` and concatenates the normalized outputs of blocks 4, 8, 16 and 32. The stage must match the encoder input resolution used to compute the features.

The defaults are BF16, a decoder tile size of 256 and a limit of 16,384 surface patches per stage. Smaller tiles reduce decoder working memory. Reducing the patch limit also reduces the spatial detail budget because the pipeline rescales the coarse geometry to fit. `--bits 8` and `--bits 4` opt into MLX weight quantization for supported large linear layers.

## Create or refine geometry from multiple views

Use calibrated views of the same object. Supply RGBA images, separate grayscale masks with white foreground, or set `"white_background": true` for a clean white background. Keep the whole silhouette and some background inside each image. Camera positions, reconstruction bounds, and an existing mesh must share a coordinate system.

```json
{
  "reference": 0,
  "target": [0, 0, 0],
  "bounds": [[-0.65, -0.5, -0.65], [0.65, 0.5, 0.65]],
  "hull_resolution": 128,
  "margin_px": 2,
  "views": [
    {"image": "front.png", "eye": [0, 0.25, 2.4], "fov_y_degrees": 35},
    {"image": "side.jpg", "mask": "side-mask.png", "eye": [2.4, 0.25, 0], "fov_y_degrees": 35},
    {"image": "rear.png", "eye": [0, 0.25, -2.4], "fov_y_degrees": 35}
  ]
}
```

Paths are relative to the manifest. Each view takes `eye` and optionally its own `target` and `up` (which defaults to Y-up). You can also supply a row-major OpenGL `camera_to_world` matrix. Its columns point right, up and backward, and the camera looks along local −Z. For a calibrated or cropped image, replace `fov_y_degrees` with `"intrinsics": [fx, fy, cx, cy]` in pixels.

```bash
# Inspect the intersection of the silhouettes without loading weights.
.venv/bin/python -m direct3d_mlx.infer --views capture/views.json \
  --hull-only --output output/visual-hull.glb

# Start from the visual hull and refine through the 1024³ stage.
.venv/bin/python -m direct3d_mlx.infer --views capture/views.json \
  --resolution 1024 --output output/multiview.glb

# Refine a mesh already aligned with the cameras.
.venv/bin/python -m direct3d_mlx.infer --views capture/views.json \
  --coarse-mesh coarse.glb --resolution 1024 --output output/refined.glb
```

The supplied views intersect to form a coarse visual hull when no mesh is provided. The published DiT uses the selected `reference` image to predict surface details. The other views constrain the zero level set at each exported stage by removing geometry outside their silhouettes. `margin_px` expands the silhouettes to tolerate small registration errors. Output coordinates remain in the calibrated world frame, so you can use the exported mesh as the next pass's coarse input and select a different `reference`. Wider camera coverage constrains the visible outline more tightly. Surface recesses hidden in all silhouettes depend on the input geometry and the learned prior.

## Train from streamed meshes

```bash
.venv/bin/python -m direct3d_mlx.train \
  --steps 1000 --resolution 48 --width 128 --depth 3 \
  --objects 16 --val-objects 2 --cache-mib 8 \
  --checkpoint output/mlx-m5-local.safetensors
```

Use the same arguments with `--resume` and a higher `--steps` to continue a run. The checkpoint stores the model, AdamW state and dataset selection parameters. Sampling, ordering and validation are reproducible for a fixed seed and dataset revision.

The trainer reads a small pinned catalog, downloads one OBJ at a time into memory, makes the surface watertight, and calculates truncated signed distances on sparse patches. It renders three clay views per object and prefetches at most one sample while the current one trains. It uses FP32 master weights and optimizer state with BF16 forward and backward computation. The loss is X0 flow matching with a TSDF neighbor penalty. This local recipe uses compact RGB features and omits the paper's differentiable normal-rendering and camera losses.

The default disk cache holds up to 64 MiB of compressed TSDF and image samples. `--cache-mib 0` keeps new samples in memory only, so subsequent epochs download the objects again. Raw meshes are checked against the pinned catalog and are held in memory during preprocessing. Training and validation use separate object groups.

The source is **Google Scanned Objects**, Copyright 2020 Google LLC, licensed under CC BY 4.0. BLIP-3D publishes gated O-Voxel latent data. The TSDF trainer requires source triangles to compute distances. [Google Scanned Objects catalog and attribution](https://huggingface.co/datasets/hugging-3d/gso-objects) · [BLIP-3D data description](https://github.com/SalesforceAIResearch/BLIP-3D#released-training-data)

Generate a low-resolution preview with the trained checkpoint and an aligned image and coarse mesh.

```bash
.venv/bin/python -m direct3d_mlx.infer \
  --trained output/mlx-m5-local.safetensors \
  --image sample.png --coarse-mesh coarse.glb --output output/local-preview.glb
```

## Benchmark and checks

The DiT uses fused linear projections, grouped regular and shifted windows with Metal scaled dot-product attention, cached image key/value projections during sampling, and tiled voxel modulation. The Metal voxelizer works in patch space to avoid allocating a dense fine-grid volume. Sparse marching cubes processes bounded patches on the CPU and welds vertices across patch boundaries.

```bash
.venv/bin/python -m direct3d_mlx.benchmark --patches 2048 --repeat 7
.venv/bin/python -m unittest discover -s tests -p test_mlx.py -v
```

With 2,048 patches on the M5 Pro, the benchmark measured a median of 24.9 ms and 384 MiB peak MLX allocation in BF16 with 256-patch tiles. The FP32 run with 128-patch tiles measured 41.7 ms and 558 MiB. The benchmark uses a published-size decoder block with initialized weights. Full inference time also depends on the sparse windows, the DINOv3 encoder, and the number of sampling steps.

The local streaming pilot ran 1,000 optimizer steps at 48³ using 16 training meshes and two held-out meshes. MLX peak allocation was 265 MiB. The processed sample cache occupied approximately 0.5 MiB. The 15-step preview exported as GLB.
