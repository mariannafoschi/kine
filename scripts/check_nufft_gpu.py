"""Check that JAX and the NUFFT forward and backward passes run on GPU."""
import jax
import jax.numpy as jnp
from jax_finufft import nufft2


gpu = jax.devices('gpu')[0]
with jax.default_device(gpu):
    image = jnp.ones((8, 8), dtype=jnp.float32)
    u = jnp.array([0.0, 0.2, -0.4], dtype=jnp.float32)
    v = jnp.array([0.0, -0.3, 0.5], dtype=jnp.float32)

    def predict(image):
        return nufft2(image.astype(jnp.complex64), v, u, eps=1e-6)

    vis = jax.jit(predict)(image)
    gradient = jax.jit(jax.grad(lambda x: jnp.sum(jnp.abs(predict(x))**2)))(image)
    jax.block_until_ready((vis, gradient))

# At (u, v) = (0, 0), the NUFFT should return the total image brightness
if not bool(jnp.isclose(vis[0], image.sum(), rtol=1e-5, atol=1e-5)):
    raise SystemExit('NUFFT check failed: visibility at (0, 0) does not match the image sum.')
if vis.device.platform != 'gpu' or gradient.device.platform != 'gpu':
    raise SystemExit('NUFFT did not execute on the GPU.')
if not bool(jnp.isfinite(vis).all() & jnp.isfinite(gradient).all()):
    raise SystemExit('NUFFT returned nonfinite values or gradients.')
print('JAX:', jax.__version__)
print('GPU:', gpu)
print('NUFFT result device:', vis.device)
print('NUFFT forward and gradient checks passed.')
