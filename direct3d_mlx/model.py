"""Direct3D-V3 SparseDiT, with fused projections and Metal SDPA."""

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np


@dataclass(frozen=True)
class Config:
    in_channels: int = 1
    hidden_size: int = 192
    context_dim: int = 48
    depth: int = 5
    num_heads: int = 4
    patch_size: int = 4
    decoder_hidden_size: int = 8
    num_decoder_blocks: int = 2
    window_size: int = 8
    shift_window: int = 4
    time_factor: float = 1000
    qk_norm: bool = True
    qkv_bias: bool = False
    cam_channels: int = 0


def layer_norm(width, affine=True):
    return nn.LayerNorm(width, eps=1e-6, affine=affine)


def qk_norm(width, enabled):
    return nn.RMSNorm(width, eps=1e-6) if enabled else nn.Identity()


def _attention(q, k, v, mask=None):
    # MLX chooses the GPU kernel for these [batch, head, token, channel] tensors.
    result = mx.fast.scaled_dot_product_attention(
        q, k, v, scale=q.shape[-1] ** -0.5, mask=mask
    )
    return result.transpose(0, 2, 1, 3)


class Windows:
    """Reusable batches of similarly sized spatial windows with padding masks."""

    def __init__(self, coords, size, shift):
        regions = coords.copy()
        regions[:, 1:] = (regions[:, 1:] + shift) // size
        order = np.lexsort(regions.T[::-1])
        ordered = regions[order]
        cuts = np.flatnonzero(np.any(ordered[1:] != ordered[:-1], axis=1)) + 1
        windows = np.split(order.astype(np.int32), cuts)
        buckets = {}
        for window in windows:
            buckets.setdefault((len(window) - 1).bit_length(), []).append(window)
        self.groups = []
        output_order = []
        for bucket, group in buckets.items():
            batch_size = max(1, 16384 // (1 << bucket))
            for start in range(0, len(group), batch_size):
                batch = group[start:start + batch_size]
                lengths = np.asarray([len(window) for window in batch])
                width = int(lengths.max())
                indices = np.zeros((len(batch), width), dtype=np.int32)
                for row, window in enumerate(batch):
                    indices[row, :len(window)] = window
                valid = np.arange(width)[None, :] < lengths[:, None]
                mask = None
                if not valid.all():
                    mask = mx.array(valid[:, None, None, :])
                    keep = mx.array(np.flatnonzero(valid).astype(np.int32))
                else:
                    keep = None
                self.groups.append((mx.array(indices), mask, keep))
                output_order.append(np.concatenate(batch))
        combined = np.concatenate(output_order)
        if not np.array_equal(combined, np.arange(len(coords))):
            self.inverse = mx.array(np.argsort(combined).astype(np.int32))
        else:
            self.inverse = None

    def __call__(self, q, k, v):
        pieces = []
        for indices, mask, keep in self.groups:
            result = _attention(
                q[indices].transpose(0, 2, 1, 3),
                k[indices].transpose(0, 2, 1, 3),
                v[indices].transpose(0, 2, 1, 3),
                mask,
            ).reshape(-1, q.shape[1], q.shape[2])
            pieces.append(result if keep is None else result[keep])
        result = mx.concatenate(pieces) if len(pieces) > 1 else pieces[0]
        return result if self.inverse is None else result[self.inverse]


class Layout:
    """Position encodings and window index maps shared by every DiT block and step."""

    def __init__(self, coords, config):
        coords = np.asarray(coords, dtype=np.int32)
        if coords.ndim != 2 or coords.shape[1] != 4 or len(coords) == 0:
            raise ValueError("Expected nonempty [N, 4] coordinates (batch, x, y, z).")
        batches, counts = np.unique(coords[:, 0], return_counts=True)
        if not np.array_equal(batches, np.arange(len(counts))) or np.any(np.diff(coords[:, 0]) < 0):
            raise ValueError("Coordinates must use contiguous batches ordered from zero.")
        bounds = np.r_[0, counts.cumsum()]
        self.slices = [slice(a, b) for a, b in zip(bounds[:-1], bounds[1:])]
        self.batch = mx.array(coords[:, 0])
        self.windows = (
            Windows(coords, config.window_size, 0),
            Windows(coords, config.window_size, config.shift_window),
        )
        pairs = config.hidden_size // config.num_heads // 2
        n = pairs // 3
        freq = 10000.0 ** (-np.arange(n, dtype=np.float32) / max(n, 1))
        phase = (coords[:, 1:, None] * freq).reshape(len(coords), 3 * n)
        phase = np.pad(phase, ((0, 0), (0, pairs - 3 * n))).astype(np.float32)
        self.cos = mx.array(np.cos(phase)[:, None, :])
        self.sin = mx.array(np.sin(phase)[:, None, :])


@mx.compile
def _rotate(x, cos, sin):
    even = x[..., ::2].astype(mx.float32)
    odd = x[..., 1::2].astype(mx.float32)
    rotated = mx.stack((even * cos - odd * sin, odd * cos + even * sin), axis=-1)
    return rotated.reshape(x.shape).astype(x.dtype)


@mx.compile
def _modulate(values, scale, shift):
    return values * (1 + scale) + shift


@mx.compile
def _gated_residual(base, update, gate):
    return base + gate * update


class SelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self._heads = config.num_heads
        self._dim = width // self._heads
        self.qkv = nn.Linear(width, width * 3, bias=config.qkv_bias)
        self.q_norm = qk_norm(self._dim, config.qk_norm)
        self.k_norm = qk_norm(self._dim, config.qk_norm)
        self.out_proj = nn.Linear(width, width)

    def __call__(self, x, layout):
        q, k, v = mx.split(self.qkv(x).reshape(len(x), 3, self._heads, self._dim), 3, axis=1)
        q = self.q_norm(_rotate(q[:, 0], layout.cos, layout.sin))
        k = self.k_norm(_rotate(k[:, 0], layout.cos, layout.sin))
        v = v[:, 0]
        half = self._heads // 2
        regular = layout.windows[0](q[:, :half], k[:, :half], v[:, :half])
        shifted = layout.windows[1](q[:, half:], k[:, half:], v[:, half:])
        return self.out_proj(mx.concatenate((regular, shifted), axis=1).reshape(x.shape))


class CrossAttention(nn.Module):
    def __init__(self, config, context_dim):
        super().__init__()
        width = config.hidden_size
        self._heads = config.num_heads
        self._dim = width // self._heads
        self.to_q = nn.Linear(width, width, bias=config.qkv_bias)
        self.kv = nn.Linear(context_dim, width * 2, bias=config.qkv_bias)
        self.q_norm = qk_norm(self._dim, config.qk_norm)
        self.k_norm = qk_norm(self._dim, config.qk_norm)
        self.out_proj = nn.Linear(width, width)

    def project_context(self, context):
        k, v = mx.split(self.kv(context), 2, axis=-1)
        shape = (*context.shape[:-1], self._heads, self._dim)
        return self.k_norm(k.reshape(shape)), v.reshape(shape)

    def __call__(self, x, slices, context, context_slices=None):
        k, v = context
        q = self.q_norm(self.to_q(x).reshape(len(x), self._heads, self._dim))
        segments = []
        for row, segment in enumerate(slices):
            source = row if context_slices is None else context_slices[row]
            result = _attention(
                q[segment].transpose(1, 0, 2)[None],
                k[source].transpose(1, 0, 2)[None],
                v[source].transpose(1, 0, 2)[None],
            )
            segments.append(result.reshape(-1, x.shape[-1]))
        return self.out_proj(mx.concatenate(segments) if len(segments) > 1 else segments[0])


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(width, 4 * width)
        self.fc2 = nn.Linear(4 * width, width)

    def __call__(self, x):
        return self.fc2(nn.gelu(self.fc1(x)))


class TimestepEmbedder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self._width = width
        self.mlp = [nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)]

    def __call__(self, t, dtype):
        half = self._width // 2
        frequency = mx.exp(mx.arange(half, dtype=mx.float32) * (-np.log(10000.0) / half))
        phase = t.astype(mx.float32)[:, None] * frequency
        x = mx.concatenate((mx.sin(phase), mx.cos(phase)), axis=-1)
        x = mx.pad(x, ((0, 0), (0, self._width % 2))).astype(dtype)
        return self.mlp[2](self.mlp[1](self.mlp[0](x)))


class Block(nn.Module):
    def __init__(self, config, skip):
        super().__init__()
        width = config.hidden_size
        self.norm1 = layer_norm(width)
        self.norm2 = layer_norm(width)
        self.norm3 = layer_norm(width)
        self.attn1 = SelfAttention(config)
        self.attn2 = CrossAttention(config, config.context_dim)
        if skip:
            self.skip_linear = nn.Linear(2 * width, width)
            self.skip_norm = layer_norm(width)
        self.mlp = MLP(width)
        self.adaLN_modulation = [nn.SiLU(), nn.Linear(width, 6 * width)]

    def __call__(self, x, time, layout, context, skip=None):
        if skip is not None:
            x = self.skip_norm(self.skip_linear(mx.concatenate((skip, x), axis=-1)))
        params = self.adaLN_modulation[1](self.adaLN_modulation[0](time))
        shift, scale, gate, ff_shift, ff_scale, ff_gate = mx.split(params, 6, axis=-1)
        # One conditioning row broadcasts with no token-sized copy in the inference case.
        batch = layout.batch if len(layout.slices) > 1 else slice(None)
        normalized = _modulate(self.norm1(x), scale[batch], shift[batch])
        x = _gated_residual(x, self.attn1(normalized, layout), gate[batch])
        x = x + self.attn2(self.norm2(x), layout.slices, context)
        normalized = _modulate(self.norm3(x), ff_scale[batch], ff_shift[batch])
        return _gated_residual(x, self.mlp(normalized), ff_gate[batch])


class FinalLayer(nn.Module):
    def __init__(self, width, out, affine=False):
        super().__init__()
        self.norm_final = layer_norm(width, affine)
        self.linear = nn.Linear(width, out)

    def __call__(self, x):
        return self.linear(self.norm_final(x))


class PixelBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.decoder_hidden_size
        latent = config.hidden_size
        self._patches = config.patch_size**3
        self._width = width
        self.norm1 = layer_norm(width)
        self.norm2 = layer_norm(width)
        self.compact_proj = nn.Linear(self._patches * width, latent)
        self.compact_unproj = nn.Linear(latent, self._patches * width)
        self.attn1 = SelfAttention(config)
        self.mlp = MLP(width)
        # Split the upstream modulation by use, so tiling computes each coefficient once.
        self.mod_in = nn.Linear(latent, self._patches * 2 * width)
        self.mod_out = nn.Linear(latent, self._patches * 4 * width)

    def __call__(self, x, z, layout, tile):
        compact = []
        activated = nn.silu(z)
        for start in range(0, len(x), tile):
            part = slice(start, start + tile)
            shift, scale = mx.split(self.mod_in(activated[part]).reshape(-1, self._patches, 2 * self._width), 2, -1)
            normalized = _modulate(self.norm1(x[part]), scale, shift)
            item = self.compact_proj(normalized.flatten(1))
            if not self.training:
                mx.eval(item)
            compact.append(item)
        attended = self.attn1(mx.concatenate(compact), layout)
        output = []
        for start in range(0, len(x), tile):
            part = slice(start, start + tile)
            gate, shift, scale, mlp_gate = mx.split(
                self.mod_out(activated[part]).reshape(-1, self._patches, 4 * self._width), 4, -1
            )
            update = self.compact_unproj(attended[part]).reshape(x[part].shape)
            residual = _gated_residual(x[part], update, gate)
            normalized = _modulate(self.norm2(residual), scale, shift)
            item = _gated_residual(residual, self.mlp(normalized), mlp_gate)
            if not self.training:
                mx.eval(item)
            output.append(item)
        return mx.concatenate(output)


class Decoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_proj = nn.Linear(config.in_channels, config.decoder_hidden_size)
        self.res_blocks = [PixelBlock(config) for _ in range(config.num_decoder_blocks)]
        self.final_layer = FinalLayer(config.decoder_hidden_size, config.in_channels)

    def __call__(self, x, z, layout, tile):
        x = self.input_proj(x)
        for block in self.res_blocks:
            x = block(x, z, layout, tile)
        return self.final_layer(x)


class CamDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.cam_linear = nn.Linear(width, width)
        self.norm1 = layer_norm(width)
        self.attn1 = CrossAttention(config, width)
        self.norm2 = layer_norm(width)
        self.attn2 = CrossAttention(config, config.context_dim)
        self.norm3 = layer_norm(width)
        self.out_linear = FinalLayer(width, config.cam_channels, affine=True)

    def __call__(self, token, geometry, context, layout):
        slices = [slice(i, i + 1) for i in range(len(layout.slices))]
        cam = self.cam_linear(mx.broadcast_to(token, (len(slices), token.shape[-1])))
        cam = cam + self.attn1(self.norm1(cam), slices, self.attn1.project_context(geometry), layout.slices)
        cam = cam + self.attn2(self.norm2(cam), slices, self.attn2.project_context(context))
        return self.out_linear(self.norm3(cam))


class SparseDiT(nn.Module):
    def __init__(self, config, tile=128):
        super().__init__()
        width, heads = config.hidden_size, config.num_heads
        if heads % 2 or width % heads or (width // heads) % 8 or width // heads > 128:
            raise ValueError("SparseDiT requires even heads and a head size divisible by 8, up to 128.")
        if tile < 1:
            raise ValueError("The decoder tile must be positive.")
        self._config = config
        self._tile = tile
        self.x_embedder = nn.Linear(config.in_channels * config.patch_size**3, width)
        self.t_embedder = TimestepEmbedder(width)
        self.blocks = [Block(config, i > config.depth // 2) for i in range(config.depth)]
        self.decoder = Decoder(config)
        if config.cam_channels:
            self.cam_token = mx.random.normal((1, width))
            self.cam_decoder = CamDecoder(config)

    def project_context(self, context):
        return [block.attn2.project_context(context) for block in self.blocks]

    def __call__(self, x, layout, t, context, *, projected=None, return_camera=False, clamp=True):
        cfg = self._config
        x = x.astype(context.dtype)
        # Match the released checkpoint's input timestep precision.
        time = self.t_embedder(t.astype(x.dtype) * cfg.time_factor, x.dtype)
        z = self.x_embedder(x)
        skips = []
        for index, block in enumerate(self.blocks):
            skip = skips.pop() if index > cfg.depth // 2 else None
            kv = projected[index] if projected is not None else block.attn2.project_context(context)
            z = block(z, time, layout, kv, skip)
            if index < cfg.depth // 2:
                skips.append(z)
            if not self.training:
                mx.eval(z)
        output = self.decoder(x.reshape(-1, cfg.patch_size**3, cfg.in_channels), z, layout, self._tile)
        output = output.reshape(x.shape)
        if clamp:
            output = mx.clip(output, -1.0, 1.0)
        if return_camera:
            if not cfg.cam_channels:
                raise ValueError("Camera prediction requires a camera head.")
            return output, self.cam_decoder(self.cam_token, z, context, layout)
        return output
