"""Solve packed four-column spatial LDSC normal equations on the GPU."""

from functools import partial

import jax
import jax.numpy as jnp

try:
    from jax import enable_x64
except ImportError:  # Older JAX releases
    from jax.experimental import enable_x64


def _spatial_coefficient(terms):
    """Cholesky solve, returning only the spatial coefficient for every system.

    The 14 rows are the upper triangle of X'WX in row order, then X'Wy.
    Mirror the CPU solve; avoid materializing thousands of tiny 4 x 4 arrays.
    A non-positive pivot yields a non-finite fit for the usual batch validation.
    """
    v = [terms[:, :, k, :] for k in range(14)]
    l00 = jnp.sqrt(v[0])
    l10, l20, l30 = v[1] / l00, v[2] / l00, v[3] / l00
    l11 = jnp.sqrt(v[4] - l10 * l10)
    l21 = (v[5] - l20 * l10) / l11
    l31 = (v[6] - l30 * l10) / l11
    l22 = jnp.sqrt(v[7] - l20 * l20 - l21 * l21)
    l32 = (v[8] - l30 * l20 - l31 * l21) / l22
    l33 = jnp.sqrt(v[9] - l30 * l30 - l31 * l31 - l32 * l32)

    y0 = v[10] / l00
    y1 = (v[11] - l10 * y0) / l11
    y2 = (v[12] - l20 * y0 - l21 * y1) / l22
    y3 = (v[13] - l30 * y0 - l31 * y1 - l32 * y2) / l33

    x3 = y3 / l33
    x2 = (y2 - l32 * x3) / l22
    x1 = (y1 - l21 * x2 - l31 * x3) / l11
    return (y0 - l10 * x1 - l20 * x2 - l30 * x3) / l00


@partial(jax.jit, static_argnums=(0,))
def _finish_moments(n_blocks, partials, nbar):
    # Keep the large tile reduction in FP32. The full and leave-one-block-out
    # fits are almost equal, so solve and subtract in FP64 for the small systems.
    blocks = partials.sum(axis=2).astype(jnp.float64)
    total = blocks.sum(axis=1, keepdims=True)
    full = _spatial_coefficient(total)[:, 0]
    deleted = _spatial_coefficient(total - blocks)
    mean_deleted = deleted.mean(axis=1)
    beta = n_blocks * full - (n_blocks - 1) * mean_deleted
    ss = jnp.sum((deleted - mean_deleted[:, None]) ** 2, axis=1)
    se = jnp.sqrt(ss * ((n_blocks - 1) / n_blocks))
    return jnp.stack((beta / nbar[:, None], se / nbar[:, None]), axis=1).astype(jnp.float32)


def finish_moments(n_blocks, partials, nbar):
    """Solve packed blocks with locally scoped FP64 and return the usual FP32 batch."""
    with enable_x64():
        return _finish_moments(n_blocks, partials, nbar)
