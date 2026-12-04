# Copyright (C) 2026 Marianna Foschi, Antonio Fuentes, Brandon Zhao

# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.

# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Neural fields, learnable parameters, and related models."""

from typing import Any
from collections.abc import Callable
from functools import partial

import numpy as np

from flax import linen as nn
import jax
from jax import Array
from jax import numpy as jnp
from jax.typing import ArrayLike


def checkpoint_apply_fn(apply_fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap the network's apply function with selective checkpointing.

    Call the original apply function through ``jax.checkpoint``.
    """
    def apply(variables, grid, train, mutable=False):
        def forward(variables, grid):
            return apply_fn(variables, grid, train=train, mutable=mutable)
        return jax.checkpoint(
            forward,
            # Keep matmul outputs for the backward pass and recompute other intermediates
            policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable
        )(variables, grid)
    return apply


def sharpgelu(x: ArrayLike, s: float = 3.0) -> Array:
    """Custom GELU activation function.

    Computes a `sharper` variant of the (approximate)
    Gaussian Error Linear Unit (GELU) activation function:

    .. math::

        \\text{sharpGELU}(x) = \\frac{1}{2}\left(1 + \\tanh\\left(\sqrt{
        \\frac{2}{\\pi}}\\left(sx + 0.044715\, x^3\\right)\\right)\\right)

    Args:
        x: Input array.
        s: Sharpness factor.
    
    Returns:
        Output array.
    """
    sqrt_2_over_pi = np.sqrt(2 / np.pi).astype(x.dtype)
    cdf = 0.5 * (1.0 + jnp.tanh(sqrt_2_over_pi * (s*x + 0.044715 * x**3)))
    return x * cdf

def posenc(x: ArrayLike, degs: tuple[int]) -> Array:
    """Positional encoding.

    Concatenate `x` with a positional encoding of `x` with degree `deg`.

    .. math::

        x \\rightarrow \\left[x,\\sin(x),\\cos(x),\\sin(2x),\\cos(2x),\\ldots,
        \\sin(2^\\text{deg}x),\\cos(2^\\text{deg}x)\\right]


    Instead of computing :math:`[\\sin(x), \\cos(x)]`, the function uses the 
    trigonometric identity :math:`\\cos(x) = \\sin(x + \\pi/2)` and does one 
    vectorized call to :math:`\\sin([x, x+\\pi/2])`.

    Args:
        x: Variable to be encoded. Input x should be in
            :math:`[-\\pi, \\pi]`.
        degs: The degree of the encoding.

    Returns:
        Encoded variables.
    """
    def safe_sin(x):
        return jnp.sin(x % (100 * jnp.pi))
    out = [x]
    for j, _ in enumerate(degs):
        if degs[j] == 0:
            continue
        scales = jnp.array([2**i for i in range(degs[j])])
        xb = jnp.reshape((x[..., None, j] * scales), list(x.shape[:-1]) + [-1])
        sins = safe_sin(jnp.concatenate([xb, xb + 0.5 * jnp.pi], axis=-1))
        out.append(sins)
    return jnp.concatenate(out, axis=-1)

class _HiddenLayer(nn.Module):
    """One hidden layer of the neural fields: dense, batch norm, activation.

    The dense and batch norm layers are created by the parent network and
    only applied here, so that their parameters keep the parent's names
    (``Dense_i``, ``BatchNorm_i``) and the same initialization. Wrapping this
    module in ``nn.remat`` recomputes the layer's activations in the backward
    pass instead of storing them, which reduces the training memory.

    Args:
        dense: Dense layer.
        bnorm: Batch normalization layer, or None.
        activ: Activation function.
    """

    dense: nn.Module
    bnorm: nn.Module | None
    activ: Callable[..., Any]

    def __call__(self, x: ArrayLike) -> Array:
        x = self.dense(x)
        if self.bnorm is not None:
            x = self.bnorm(x)
        return self.activ(x)

class NeuralField(nn.Module):
    """Neural network modeling a total intensity or full polarimetric video.
    
    Predicts full polarization emission at space-time coordinates (x, y, t).
    Input coordinates are transformed through poisitional encoding
    and fed to an MLP. The architecture includes batch normalization and skip 
    connections.
    
    Args:
        posenc_deg: Degrees of positional encoding
        outdim: Output layer dimension
        depth: Number of hidden layers
        width: Number of neurons in each hidden layer
        activ: Activation function for hidden layers
        outactiv: Output activation function
        outshift: Output activation function shift
        do_bnorm: If true, do batch normalization
        skipat: Skip connection layer
        scaling_i: Sigmoid scaling for Stokes I ([0, 1] -> [0, scaling_i])
        scaling_ml: Sigmoid scaling for ml ([0, 1] -> [0, scaling_ml])
        remat: If true, recompute the hidden layers in the backward pass
            instead of storing their activations. Reduces the training
            memory at the cost of extra computation.
    """

    posenc_deg: tuple[int] = (0, 0, 0)
    outdim: int = 1
    depth: int = 6
    width: int = 256
    activ: Callable[..., Any] = nn.gelu
    outactiv: Callable[..., Any] = nn.softplus
    outshift: int = 10
    do_bnorm: bool = True
    skipat: int = 0
    scaling_i: float = 1.0
    scaling_ml: float = 1.0
    remat: bool = False

    @nn.compact
    def __call__(self, x: ArrayLike, train: bool) -> Array:
        """Applies the Neural Field to the input grid of coordinates.

        Args:
            x: Grid of space-time coordinates.
            train: If true, compute batch norm statistics using runnin average.

        Returns:
            Predicted full pol. emission at coordinates (x, y, t).
        """
        # Layer creation functions
        dense_layer = partial(
            nn.Dense,
            kernel_init=nn.initializers.he_uniform()
        )
        bnorm_layer = partial(nn.BatchNorm, use_running_average=not train)
        # Positional Encoding
        x = posenc(x, self.posenc_deg)
        # Init skip connection
        skip = 0
        # Multi Layer Perceptron
        hidden_layer = nn.remat(_HiddenLayer) if self.remat else _HiddenLayer
        for i in range(self.depth+1):
            x = hidden_layer(
                dense_layer(self.width),
                bnorm_layer() if self.do_bnorm else None,
                self.activ
            )(x)
            # Save output for skip connection
            if i == self.skipat:
                skip += x
        # Add skip connection and final output layer
        x += skip
        x = dense_layer(self.outdim)(x)
        # Rescale outputs with final activations, where
        # x[...,0] = Stokes I
        # x[...,1] = linear pol. fraction ml
        # x[...,2] = cos(2xi)
        # x[...,3] = sin(2xi)
        # x[...,4] = circular pol. fraction mc
        x = x.at[..., 0].set(
            self.outactiv(x[..., 0] - self.outshift) * self.scaling_i
        )
        if self.outdim >= 4:
            x = x.at[..., 1].set(
                nn.sigmoid(x[..., 1] - self.outshift) * self.scaling_ml
            )
            x = x.at[..., 2].set((nn.sigmoid(x[..., 2]) - 0.5) * 2)
            x = x.at[..., 3].set((nn.sigmoid(x[..., 3]) - 0.5) * 2)
        if self.outdim == 5:
            x = x.at[..., 4].set(
                (nn.sigmoid(x[..., 4] - self.outshift) - 0.5) * 2
            )
        return x

class NeuralFieldSpectral(nn.Module):
    """Neural network modeling a multi-frequency total intensity video.

    Spectral emission model for multi-frequency multi-epoch imaging, used as
    an alternative to a free 4D :class:`NeuralField` that takes the frequency
    as a fourth input coordinate. This network takes the space-time
    coordinates (x, y, t) only, and predicts at each of them the parameters
    of a power-law spectrum with an optional curvature term:

    .. math::

        I(x, y, t, \\nu) = I_0(x, y, t)\\,\\exp\\left[
            \\alpha(x, y, t)\\,\\log(\\nu/\\nu_\\mathrm{ref})
            + \\beta(x, y, t)\\,\\log^2(\\nu/\\nu_\\mathrm{ref})\\right]

    Coupling the frequencies through this model imposes a stronger prior than a
    free 4D field when only a few simultaneous bands are available, and gives
    the spectral index :math:`\\alpha` as a direct output. The spectral
    parameters are predicted by a zero-initialized output layer, so the
    spectrum starts flat (:math:`\\alpha = \\beta = 0`).
    For spectral imaging of a single epoch, the network takes the space
    coordinates (x, y) only and predicts one image of spectral parameters.

    Args:
        posenc_deg: Degrees of positional encoding for (t, x, y), or (x, y).
        outdim: Number of spectral parameters, 2 for a power law
            (I0, alpha) or 3 to add the curvature beta.
        depth: Number of hidden layers.
        width: Number of neurons in each hidden layer.
        activ: Activation function for hidden layers.
        outactiv: Output activation function for Stokes I0.
        outshift: Output activation function shift.
        do_bnorm: If true, do batch normalization.
        skipat: Skip connection layer.
        scaling_i: Sigmoid scaling for Stokes I0 ([0, 1] -> [0, scaling_i]).
        alpha_range: Bound of the spectral index,
            alpha in [-alpha_range, alpha_range].
        beta_range: Bound of the curvature, beta in [-beta_range, beta_range].
        remat: If true, recompute the hidden layers in the backward pass
            instead of storing their activations. Reduces the training
            memory at the cost of extra computation.
    """

    posenc_deg: tuple[int] = (0, 0, 0)
    outdim: int = 2
    depth: int = 6
    width: int = 256
    activ: Callable[..., Any] = nn.gelu
    outactiv: Callable[..., Any] = nn.softplus
    outshift: int = 10
    do_bnorm: bool = True
    skipat: int = 0
    scaling_i: float = 1.0
    alpha_range: float = 3.0
    beta_range: float = 3.0
    remat: bool = False

    @nn.compact
    def __call__(self, x: ArrayLike, train: bool) -> Array:
        """Applies the Neural Field to the input grid of coordinates.

        Args:
            x: Grid of space-time coordinates (t, x, y).
            train: If true, compute batch norm statistics using running average.

        Returns:
            Spectral parameters at coordinates (x, y, t).
        """
        # Layer creation functions
        dense_layer = partial(
            nn.Dense,
            kernel_init=nn.initializers.he_uniform()
        )
        bnorm_layer = partial(nn.BatchNorm, use_running_average=not train)
        # Positional Encoding
        x = posenc(x, self.posenc_deg)
        # Init skip connection
        skip = 0
        # Multi Layer Perceptron, optionally recomputing the hidden layers in
        # the backward pass to save memory
        hidden_layer = nn.remat(_HiddenLayer) if self.remat else _HiddenLayer
        for i in range(self.depth+1):
            x = hidden_layer(
                dense_layer(self.width),
                bnorm_layer() if self.do_bnorm else None,
                self.activ
            )(x)
            # Save output for skip connection
            if i == self.skipat:
                skip += x
        # Add skip connection and final output layers, the spectral one
        # zero-initialized so that the spectrum starts flat
        x += skip
        i0 = dense_layer(1)(x)
        spec = nn.Dense(self.outdim - 1, kernel_init=nn.initializers.zeros)(x)
        # Rescale outputs with final activations, where
        # out[...,0] = Stokes I0 at the reference frequency
        # out[...,1] = spectral index alpha, within [-alpha_range, alpha_range]
        # out[...,2] = curvature beta, within [-beta_range, beta_range]
        i0 = self.outactiv(i0 - self.outshift) * self.scaling_i
        bounds = jnp.array([self.alpha_range, self.beta_range][:self.outdim-1])
        spec = (nn.sigmoid(spec) - 0.5) * 2 * bounds
        return jnp.concatenate([i0, spec], axis=-1)

    @staticmethod
    def expand(netout: ArrayLike, lognu: ArrayLike) -> Array:
        """Taylor expand the video in terms of log frequencies using the 
        spectral index and the spectral curvature.

        Args:
            netout: Network output at each epoch, of shape (nt, npix, outdim),
                or (npix, outdim) for a single epoch.
            lognu: Log-frequency offsets log(nu/nu_ref) of shape (nf,), from
                :func:`kine.utils.get_lognu`.

        Returns:
            Stokes I video of shape (nt*nf, npix, 1), with the frames in
            epoch-major order (frame k is epoch k // nf and band k % nf).
        """
        if netout.ndim == 2:                             # single epoch
            netout = netout[None]
        lognu = lognu[None, :, None]                     # (1, nf, 1)
        expo = netout[:, None, :, 1] * lognu             # (nt, nf, npix)
        if netout.shape[-1] == 3:
            expo = expo + netout[:, None, :, 2] * lognu**2
        video = netout[:, None, :, 0] * jnp.exp(expo)    # (nt, nf, npix)
        return video.reshape(-1, netout.shape[1], 1)

class NeuralFieldPol(nn.Module):
    """Neural network modeling a linear polarization video.
    
    Predicts linear polarization emission at space-time coordinates (x, y, t).
    Input coordinates are transformed through poisitional encoding
    and fed to an MLP. The architecture includes batch normalization and skip 
    connections.
    
    Args:
        posenc_deg: Degrees of positional encoding
        outdim: Output layer dimension
        depth: Number of hidden layers
        width: Number of neurons in each hidden layer
        activ: Activation function for hidden layers
        outactiv: Output activation function
        outshift: Output activation function shift
        do_bnorm: If true, do batch normalization
        skipat: Skip connection layer
        scaling_ml: Sigmoid scaling for ml ([0, 1] -> [0, scaling_ml])
        remat: If true, recompute the hidden layers in the backward pass
            instead of storing their activations. Reduces the training
            memory at the cost of extra computation.
    """

    posenc_deg: tuple[int] = (0, 0, 0)
    outdim: int = 3
    depth: int = 6
    width: int = 256
    activ: Callable[..., Any] = nn.gelu
    outactiv: Callable[..., Any] = nn.sigmoid
    outshift: int = 10
    do_bnorm: bool = True
    skipat: int = 0
    scaling_ml: float = 1.0
    remat: bool = False

    @nn.compact
    def __call__(self, x: ArrayLike, train: bool) -> Array:
        """Applies the Neural Field to the input grid of coordinates.

        Args:
            x: Grid of space-time coordinates.
            train: If true, compute batch norm statistics using runnin average.

        Returns:
            Predicted lin. pol. emission at coordinates (x, y, t).
        """
        # Layer creation functions
        dense_layer = partial(
            nn.Dense,
            kernel_init=nn.initializers.he_uniform()
        )
        bnorm_layer = partial(nn.BatchNorm, use_running_average=not train)
        # Positional Encoding
        x = posenc(x, self.posenc_deg)
        # Init skip connection
        skip = 0
        # Multi Layer Perceptron, optionally recomputing the hidden layers in
        # the backward pass to save memory
        hidden_layer = nn.remat(_HiddenLayer) if self.remat else _HiddenLayer
        for i in range(self.depth+1):
            x = hidden_layer(
                dense_layer(self.width),
                bnorm_layer() if self.do_bnorm else None,
                self.activ
            )(x)
            # Save output for skip connection
            if i == self.skipat:
                skip += x
        # Add skip connection and final output layer
        x += skip
        x = dense_layer(self.outdim)(x)
        # Rescale outputs with final activations, where
        # x[...,0] = linear pol. fraction ml
        # x[...,1] = cos(2xi)
        # x[...,2] = sin(2xi)
        x = x.at[..., 0].set(
            nn.sigmoid(x[..., 0] - self.outshift) * self.scaling_ml
        )
        x = x.at[..., 1].set((nn.sigmoid(x[..., 1]) - 0.5) * 2)
        x = x.at[..., 2].set((nn.sigmoid(x[..., 2]) - 0.5) * 2)
        return x

class AmplitudeGains(nn.Module):
    """Multi-dimensional tunable parameter modeling amplitude gains.
    
    Args:
        lower: Gains values lower limit.
        upper: Gains values upper limit.
        nsites: Number of telescopes.
        nframes: Number of frames over which gains are computed.
    """

    lower: ArrayLike
    upper: ArrayLike
    nsites: int = 8
    nframes: int = 99

    def clipping_ag(self, x: ArrayLike, site: str) -> Array:
        """Clip amplitude gains within specified range.
        
        Args:
            x: Input array.
            site: Telescope codename.

        Returns:
            Clipped (or Sigmoided) input array.
        """
        lower = self.lower[site]
        upper = self.upper[site]
        # return lower + (upper - lower * jax.nn.sigmoid(x)
        return jnp.clip(x, lower, upper)

    @nn.compact
    def __call__(
        self,
        baselines: ArrayLike,
        frames: ArrayLike
    ) -> tuple[Array]:
        """Compute amplitude gains
        
        Args:
            baselines: Baselines indices for each time segment.
            frames: Sequence of frame numbers.
        
        Returns:
            Amplitude gains for sites i and j forming a baseline b_ij.
        """
        # Initialize gains to 1
        gains = self.param(
            'gains',
            lambda *_: jnp.ones((self.nsites, self.nframes))
        )
        # Select telescopes indices and corresponding gains
        i = baselines[frames, :, 0]
        j = baselines[frames, :, 1]
        gi = self.clipping_ag(gains[i, frames.reshape(-1, 1)], i)
        gj = self.clipping_ag(gains[j, frames.reshape(-1, 1)], j)
        return gi, gj

class PhaseGains(nn.Module):
    """Multi-dimensional tunable parameter modeling phase gains.
    
    Args:
        nsites: Number of telescopes.
        nframes: Number of frames over which gains are computed.
    """

    nsites: int = 8
    nframes: int = 99

    def clipping_pg(self, x: ArrayLike) -> Array:
        """Clip phase gains to the [-pi,pi] interval.
                
        Args:
            x: Input array of phase gains.

        Returns:
            Clipped array of phase gains.
        """
        x = (x + jnp.pi) % (2 * jnp.pi) - jnp.pi
        return jnp.clip(x, -jnp.pi, jnp.pi)

    @nn.compact
    def __call__(self, baselines: ArrayLike, frames: ArrayLike) -> tuple[Array]:
        """Compute phase gains
        
        Args:
            baselines: Baselines indices for each time segment.
            frames: Sequence of frame numbers.
        
        Returns:
            Phase gains for sites i and j forming a baseline b_ij.
        """
        # Initialize gains to 0
        gains = self.param(
            'gains',
            lambda *_: jnp.zeros((self.nsites, self.nframes))
        )
        # Select telescopes indices and corresponding gains
        i = baselines[frames, :, 0]
        j = baselines[frames, :, 1]
        gi = self.clipping_pg(gains[i, frames.reshape(-1, 1)])
        gj = self.clipping_pg(gains[j, frames.reshape(-1, 1)])
        return gi, gj

class _ComplexGains(nn.Module):
    """Multi-dimensional tunable parameter modeling complex gains.

    Fitting for amplitude + phase gains separately seems to work better.
    
    Args:
        lower: Gain lower value allowed.
        upper: Gain upper value allowed.
        nsites: Number of telescopes.
        nframes: Number of frames over which gains are computed.
    """

    lower: ArrayLike
    upper: ArrayLike
    nsites: int = 8
    nframes: int = 99

    def clipping_ag(self, x, site):
        """Clip amplitude gains within specified range"""
        lower  = self.lower[site]
        upper  = self.upper[site]
        # return lower + (upper - lower) * jax.nn.sigmoid(x / 1)
        return jnp.clip(x, lower, upper)

    def clipping_pg(self, x):
        """Clip phase gains within [-pi, pi]"""
        # return jnp.clip(x, -np.pi, np.pi)
        return jnp.mod(x, 2*np.pi) - np.pi

    @nn.compact
    def __call__(self, vis, baselines, frames):
        """Apply complex gain corrections to visibilities"""
        # Initialize gains to 1
        gains = self.param(
            'gains',
            lambda *_: jnp.ones((self.nsites, self.nframes),
                                dtype=jnp.complex64)
        )
        # Select telescopes indices and corresponding gains
        i = baselines[frames, :, 0]
        j = baselines[frames, :, 1]
        mod_gi = self.clipping_ag(jnp.abs(gains[i, frames.reshape(-1, 1)]), i)
        mod_gj = self.clipping_ag(jnp.abs(gains[j, frames.reshape(-1, 1)]), j)
        arg_gi = self.clipping_pg(jnp.angle(gains[i, frames.reshape(-1, 1)]))
        arg_gj = self.clipping_pg(jnp.angle(gains[j, frames.reshape(-1, 1)]))
        gi = mod_gi * jnp.exp(1j * arg_gi)
        gj = mod_gj * jnp.exp(1j * arg_gj)
        # Apply gains and return modified amplitudes
        return gi * jnp.conj(gj) * vis

class _StaticFluxDensity(nn.Module):
    """Single tunable parameter modeling the static flux density.

    It doesn't seem to work currently, but probably worth keeping it around.

    Args:
        init_value: Static flux density ([0, 1]) initial guess.
    """

    init_value: float = 0.5

    def setup(self):
        """Convert initial value to logit space."""
        init_logit = jnp.log(self.init_value) - jnp.log(1.0 - self.init_value)
        self.logit = self.param(
            "static_flux_density",
            lambda key, shape: jnp.array(init_logit),
            ()
        )

    def __call__(self):
        """Apply a Sigmoid to keep it within [0, 1]."""
        return nn.sigmoid(self.logit)
