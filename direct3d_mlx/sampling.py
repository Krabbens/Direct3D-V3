"""The X0 prediction schedule used by the published Direct3D-V3 stages."""

import mlx.core as mx
import numpy as np

from .model import Layout


def sample(model, xyz, context, *, steps, guidance_scale, cfg_interval=(0.1, 0.9),
           clamp_range=(-1.0, 1.0), seed=2026, progress=None):
    if type(steps) is not int or steps < 1:
        raise ValueError("Sampling requires a positive number of steps.")
    if not np.isfinite(guidance_scale) or guidance_scale < 0:
        raise ValueError("Guidance must be finite and nonnegative.")
    if not clamp_range[0] <= clamp_range[1]:
        raise ValueError("The clamp minimum must be at most the maximum.")
    if context.ndim != 3 or context.shape[0] != 1 or context.shape[1] < 1:
        raise ValueError("Expected image context shaped [1, tokens, channels].")

    model.eval()
    cfg = model._config
    if context.shape[-1] != cfg.context_dim:
        raise ValueError(f"Expected {cfg.context_dim} image context channels, got {context.shape[-1]}.")
    coords = np.column_stack((np.zeros(len(xyz), dtype=np.int32), xyz))
    layout = Layout(coords, cfg)
    keys = mx.random.split(mx.random.key(seed), num=steps)
    shape = (len(xyz), cfg.patch_size**3 * cfg.in_channels)
    x = mx.random.normal(shape, key=keys[0])
    low, high = cfg_interval
    active = [guidance_scale > 1 and (low == 0 or i / steps > low) and i / steps < high for i in range(steps)]
    projected = model.project_context(context)
    null_context = mx.zeros_like(context) if any(active) else None
    null_projected = model.project_context(null_context) if null_context is not None else []
    mx.eval(projected, null_projected)
    for i, guide in enumerate(active):
        t = mx.array([i / steps])
        output = model(x, layout, t, context, projected=projected)
        if guide:
            uncond = model(x, layout, t, null_context, projected=null_projected)
            output = uncond + guidance_scale * (output - uncond)
        output = mx.clip(output, *clamp_range)
        if i + 1 < steps:
            next_t = (i + 1) / steps
            noise = mx.random.normal(shape, dtype=output.dtype, key=keys[i + 1])
            x = output * next_t + (1 - next_t) * noise
        else:
            x = output
        mx.eval(x)
        if progress is not None:
            progress(i + 1, steps)
    return x
