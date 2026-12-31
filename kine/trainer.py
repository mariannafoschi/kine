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

"""Trainer object. A compilation of useful methods for training."""

from typing import Any
from collections import OrderedDict

import numpy as np
from flax.training import train_state
import jax
from jax import Array
from jax import numpy as jnp
try:
    from jax_finufft import nufft2
except ImportError:
    print('Warning: NUFFT not installed \n')

from . import utils as ut
from . import model as mo
from .fourier import NUFFT


NPIX: int = 0
"""Number of pixels per image side, as seen by the NUFFT loss terms.

The value has to be visible to :func:`jax.jit`-compiled code as a
compile-time constant, so it is kept as a module-level global rather than
passed as an argument. Set it from the main script (``kine.trainer.NPIX =
npix``) before the first training step; see the example scripts.
"""


class Trainer(train_state.TrainState):
    """Compilation of useful functions for training.

    Adds batch normalization to flax.training.train_state.TrainState.
    In addition, all functions related to training, like loss functions,
    are included here as static methods for consistency.

    Attributes:
        batch_stats: Batch normalization statistics.
    """

    batch_stats: Any | None = None

    @classmethod
    def create(
            cls, *, apply_fn, params, tx,
            selective_checkpointing: bool = False, **kwargs
    ):
        """Create a training state with optional selective checkpointing."""
        if selective_checkpointing:
            apply_fn = mo.checkpoint_apply_fn(apply_fn)
        return super().create(apply_fn=apply_fn, params=params, tx=tx, **kwargs)

    @staticmethod
    @jax.jit
    def train_step(kwargs: OrderedDict) -> list[Array]:
        """Training step.

        Args:
            kwargs: Training states and other variables required
                for loss computations. Input as an OrderedDict since
                @jax.jit can change the order in which kwargs are passed.

        Returns:
            Total loss, loss dictionary, sampled video, and training states
        """
        # Unpack states
        keys = list(kwargs.keys())
        states = [kwargs.pop(key) for key in keys if 'state' in key]
        params = [s.params for s in states]
        batch_stats = [s.batch_stats
                       for s in states if s.batch_stats is not None]
        apply_fn = [s.apply_fn for s in states]
        argnums = tuple(range(len(states)))
        args = params + batch_stats + apply_fn
        # Get and apply gradients
        (loss, (updates, ldict, video)), grads = jax.value_and_grad(
            Trainer._loss_fn_red, argnums=argnums, has_aux=True
        )(*args, **kwargs)
        states = [state.apply_gradients(grads=grad)
                  for state, grad in zip(states, grads)]
        # Update batch stats if available
        updatables = [s for s in states if s.batch_stats is not None]
        nonupdatables = [s for s in states if s.batch_stats is None]
        states = [s.replace(batch_stats=u['batch_stats'])
                  for s, u in zip(updatables, updates)] \
               + nonupdatables
        return loss, ldict, *video, *states

    @staticmethod
    def _loss_fn_red(*args, **kwargs):
        """Run the selected loss and reduce its batch normalization updates.

        This is the function handed to :func:`jax.value_and_grad` by
        :meth:`train_step`. It calls :meth:`_which_loss_fn` and averages each
        returned collection of batch-norm statistics over its leading
        (batch) axis.

        Args:
            *args: Network parameters, batch normalization statistics and
                apply functions, in the order assembled by
                :meth:`train_step`.
            **kwargs: Training data and options; the keys present decide
                which loss is used, see :meth:`_which_loss_fn`.

        Returns:
            The total loss and an auxiliary tuple holding the reduced
            batch-norm updates, the per-term loss dictionary and the
            network outputs.
        """
        loss, (*updates, ldict, video) = Trainer._which_loss_fn(
            *args, **kwargs
        )
        updates = [jax.tree_util.tree_map(lambda x: jnp.mean(x, axis=0), updates[i])
                    for i in range(len(updates))]
        return loss, (updates, ldict, video)

    @staticmethod
    def _which_loss_fn(*args, **kwargs):
        """Select the loss function based on the input arguments.

        The loss is chosen from the keys that are present in `kwargs`
        rather than from an explicit argument, so that the choice is a
        compile-time constant under :func:`jax.jit`. Keys are tested in the
        order below, so an earlier one wins:

        ``init_arr``
            :meth:`_loss_fn_init` -- initialize a 2D or 3D network.
        ``init_vid_ml``
            :meth:`_loss_fn_init_pol` -- initialize the polarimetric
            channels only.
        ``uvpoints``
            :meth:`_loss_fn_nfft` -- dynamic imaging through the NUFFT.
        ``init_vid_i``
            :meth:`_loss_fn_pol` -- polarimetric imaging with Stokes I held
            fixed.
        ``grid``
            :meth:`_loss_fn` -- static or dynamic imaging.
        ``s_grid``
            :meth:`_loss_fn_div_gains` when ``min_lcurve`` is also given
            (the flux split is already assigned), otherwise
            :meth:`_loss_fn_div_gains_fluxreg`.

        Args:
            *args: Network parameters, batch normalization statistics and
                apply functions.
            **kwargs: Training data and options.

        Returns:
            Whatever the selected loss function returns. ``None`` if no key
            matches.
        """

        # === Initialization losses ===========================================

        # Initialize network (both 2D and 3D)
        if 'init_arr' in kwargs:
            return Trainer._loss_fn_init(*args, **kwargs)
        # Initialize network (polarimetric channels only, I is ignored)
        if 'init_vid_ml' in kwargs:
            return Trainer._loss_fn_init_pol(*args, **kwargs)

        # === Training losses =================================================

        # --- NFFT Training losses --------------------------------------------

        if 'uvpoints' in kwargs:
            # Dynamic imaging
            return Trainer._loss_fn_nfft(*args, **kwargs)

        # --- Direct FT Training losses ---------------------------------------

        # Dynamic imaging, with stokes I fixed 
        if 'init_vid_i' in kwargs:
            return Trainer._loss_fn_pol(*args, **kwargs)

        # Basic Static or Dynamic imaging
        if 'grid' in kwargs:
            return Trainer._loss_fn(*args, **kwargs)
            
        # Dynamic imaging (static + dynamic decomposition)
        if 's_grid' in kwargs:
            # Flux ratio already assigned + gain fitting
            if 'min_lcurve' in kwargs:
                return Trainer._loss_fn_div_gains(*args, **kwargs)
            # Flux ratio to be learned + gain fitting
            return Trainer._loss_fn_div_gains_fluxreg(*args, **kwargs)

# Initialization loss functions ------------------------------------------------

    @staticmethod
    def _loss_fn_init(*args, **kwargs):
        """Loss function for initializing a general 2D or 3D network.

        Fits the network output directly to a target array, without going
        through any data product. The number of polarization channels is
        taken from the width of the network output: 1 gives Stokes I only,
        4 gives ``(I, ml, xi)`` and 5 adds ``mc``.

        Args:
            *args: ``(params, batch_stats, apply_fn)`` of the network.
            **kwargs: Must contain ``grid`` (the coordinates to evaluate)
                and ``init_arr`` (the target array).

        Returns:
            The summed mean squared error over the polarization channels,
            and an auxiliary tuple ``(updates, None, (netout,))``.
        """
        # Unpack state
        params, batch_stats, apply_fn = args
        # Unpack kwargs
        grid = kwargs.get('grid')
        init_arr = kwargs.get('init_arr')
        # Get video and batch stats
        netout, updates = apply_fn(
            {'params': params, 'batch_stats': batch_stats},
            grid, train=True, mutable=['batch_stats']
            )
        # Separate polarimetric channels
        polchan = ['I']
        if netout.shape[-1] == 4:
            polchan = ['I', 'Ml', 'X']
        if netout.shape[-1] == 5:
            polchan = ['I', 'Ml', 'X', 'Mc']
        netoutpol = {
            pol: netout[..., 0] if pol == 'I'
            else netout[..., 1] if pol == 'Ml'
            else jnp.arctan2(netout[..., 3], netout[..., 2]) * 0.5 if pol == 'X'
            else netout[..., 4]
            for pol in polchan
            }
        initpol = {pol: init_arr[..., i] for i, pol in enumerate(polchan)}
        # Initialize loss
        loss = []
        # Loss function for data products
        for pol in polchan:
            chi2 = jnp.mean(jnp.square(netoutpol[pol]
                 - initpol[pol].reshape(netoutpol[pol].shape))
                 )
            loss.append(chi2)
        return jnp.sum(jnp.array(loss)), (updates, None, (netout,))
        
    @staticmethod
    def _loss_fn_init_pol(*args, **kwargs):
        """Loss function for initializing the polarimetric channels only.

        Same as :meth:`_loss_fn_init` but for ``ml`` and ``xi`` alone,
        which is what is needed when Stokes I is given and held fixed.

        Args:
            *args: ``(params, batch_stats, apply_fn)`` of the network.
            **kwargs: Must contain ``grid``, ``init_vid_ml`` and
                ``init_vid_x`` (the target linear polarization fraction and
                EVPA).

        Returns:
            The summed mean squared error over ``ml`` and ``xi``, and an
            auxiliary tuple ``(updates, None, (video,))``.
        """
        # Unpack states
        params, batch_stats, apply_fn = args
        # Unpack kwargs
        grid = kwargs.get('grid')
        init_vid_ml = kwargs.get('init_vid_ml')
        init_vid_x = kwargs.get('init_vid_x')
        # Get video and batch stats
        video, updates = apply_fn(
            {'params': params, 'batch_stats': batch_stats},
            grid, train=True, mutable=['batch_stats']
            )
        # Separate polarimetric channels
        polchan = ['Ml', 'X']
        videopol = {
            pol: video[..., 0] if pol == 'Ml'
            else jnp.arctan2(video[..., 2], video[..., 1]) * 0.5
            for _, pol in enumerate(polchan)
            }
        initpol = {
            pol: init_vid_ml if pol == 'Ml'
            else init_vid_x
            for _, pol in enumerate(polchan)
            }
        # Initialize loss dictionary
        loss = []
        # Loss function for data products
        for pol in polchan:
            chi2 = jnp.mean(jnp.square(videopol[pol]
                 - initpol[pol].reshape(videopol[pol].shape[0], -1))
                 )
            loss.append(chi2)
        return jnp.sum(jnp.array(loss)), (updates, None, (video,))

# Training loss functions ------------------------------------------------------

    @staticmethod
    def _loss_fn_nfft(*args, **kwargs):
        """Loss function for training a dynamic network through the NUFFT.

        Evaluates the network on `grid`, transforms each frame with a
        :func:`jax.vmap`-parallelized NUFFT, and accumulates one
        :math:`\\chi^2` per requested data product plus the light-curve
        regularizer. Requires :data:`NPIX` to be set.

        For spectral or spectral-multiepoch imaging with spectral index
        modeling, pass ``lognu``: the network output is then taken as the
        spectral parameters at each epoch and expanded into one frame per 
        (epoch, freq).
        Frames without data can be excluded from the light-curve loss with 
        ``mask`` (their data products are excluded through ``padmask``).

        Args:
            *args: ``(params, batch_stats, apply_fn)`` of the network.
            **kwargs: ``data``, ``grid``, ``lcurve``, ``uvpoints``,
                ``pulsefac``, ``uvind``, ``triangles`` and ``quadrangles``,
                optionally ``lognu`` and ``mask``.

        Returns:
            The total loss and an auxiliary tuple ``(updates, ldict,
            (video,))``, where ``ldict`` holds the individual loss terms.
        """

        # TODO: Add support for polarimetric channels

        # Unpack states
        params, batch_stats, apply_fn = args
        # Unpack kwargs
        data = kwargs.get('data')
        grid = kwargs.get('grid')
        lcurve = kwargs.get('lcurve')
        mask = kwargs.get('mask')
        lognu = kwargs.get('lognu')
        uvpoints = kwargs.get('uvpoints')
        pulses = kwargs.get('pulsefac')
        uvind = kwargs.get('uvind')
        triangles = kwargs.get('triangles')
        quadrangles = kwargs.get('quadrangles')
        # Get video and batch stats
        video, updates = apply_fn(
            {'params': params, 'batch_stats': batch_stats},
            grid, train=True, mutable=['batch_stats']
            )
        # Spectral emission model: one frame per (epoch, frequency)
        if lognu is not None:
            video = mo.NeuralFieldSpectral.expand(video, lognu)
        # Separate polarimetric channels
        videopol = {'I': ut.to_complex(video[...,0])}
        # Initialize loss dictionary
        ldict = {}
        # Data product loss functions
        for dtype in data:
            chi2 = Trainer._loss_chi(
                videopol['I'],
                data[dtype],
                dtype[:-1],
                uv=uvpoints,
                pulses=pulses,
                uvind=uvind,
                tria=triangles,
                quad=quadrangles,
            )
            ldict[dtype] = chi2
        # Regularizer loss functions
        chi2 = Trainer._loss_lcurve(
            lcurve,
            videopol['I'],
            mask=mask
            )
        ldict['lcurve'] = chi2
        # Total loss
        loss = jnp.sum(jnp.array(list(ldict.values())))
        return loss, (updates, ldict, (video,))

    @staticmethod
    def _loss_fn(*args, **kwargs):
        """Loss function for training a general 2D or 3D network.

        The polarization channels are reconstructed from the network output
        as :math:`Q = I\\,m_l\\cos(2\\xi)`,
        :math:`U = I\\,m_l\\sin(2\\xi)` and :math:`V = I\\,m_c`, then one
        :math:`\\chi^2` is accumulated per requested data product. The
        light-curve regularizer is added when ``lcurve`` is not ``None``.

        Args:
            *args: ``(params, batch_stats, apply_fn)`` of the network.
            **kwargs: ``data``, ``grid`` and ``lcurve``.

        Returns:
            The total loss and an auxiliary tuple ``(updates, ldict,
            (netout,))``.
        """
        # Unpack state
        params, batch_stats, apply_fn = args
        # Unpack kwargs
        data = kwargs.get('data')
        grid = kwargs.get('grid')
        lcurve = kwargs.get('lcurve')
        lognu = kwargs.get('lognu')
        mask = kwargs.get('mask')
        # Get network output and batch stats
        netout, updates = apply_fn(
            {'params': params, 'batch_stats': batch_stats},
            grid, train=True, mutable=['batch_stats']
        )
        # Convert spectral parameters to one brightness image per frequency
        if lognu is not None:
            netout = mo.NeuralFieldSpectral.expand(netout, lognu)
        # Separate polarimetric channels
        polchan = ['I']
        if netout.shape[-1] == 4:
            polchan = ['I', 'Q', 'U']
        if netout.shape[-1] == 5:
            polchan = ['I', 'Q', 'U', 'V']
        netoutpol = {
            pol: ut.to_complex(netout[..., 0]) if pol == 'I'
            else ut.to_complex(
                netout[..., 0] * netout[..., 1] * netout[..., 2]
            ) if pol == 'Q'
            else ut.to_complex(
                netout[..., 0] * netout[..., 1] * netout[..., 3]
            ) if pol == 'U'
            else ut.to_complex(
                netout[..., 0] * netout[..., 4]
            )
            for pol in polchan
        }
        # Initialize loss dictionary
        ldict = {}
        # Data product loss functions
        for dtype in data:
            pol = dtype[-1]
            chi2 = Trainer._loss_chi(
                netoutpol[pol],
                data[dtype],
                dtype[:-1]
            )
            ldict[dtype] = chi2
        # Regularizer loss functions
        if lcurve is not None:
            chi2 = Trainer._loss_lcurve(
                lcurve,
                netoutpol['I'],
                mask=mask
            )
            ldict['lcurve'] = chi2
        # Total loss
        loss = jnp.sum(jnp.array(list(ldict.values())))
        return loss, (updates, ldict, (netout,))
    
    @staticmethod
    def _loss_fn_pol(*args, **kwargs):
        """Loss function for polarimetric imaging with Stokes I held fixed.

        Fits ``ml`` and ``xi`` against the polarimetric data products while
        Stokes I is given by ``init_vid_i``. Adds
        :meth:`_loss_ml_overlap` so that linear polarization stays where
        there is total intensity.

        Args:
            *args: ``(params, batch_stats, apply_fn)`` of the network.
            **kwargs: ``data``, ``grid`` and ``init_vid_i`` (the fixed
                Stokes I video).

        Returns:
            The total loss and an auxiliary tuple ``(updates, ldict,
            (video,))``.
        """
        # Unpack states
        params, batch_stats, apply_fn = args
        # Unpack kwargs
        data = kwargs.get('data')
        grid = kwargs.get('grid')
        init_vid_i = kwargs.get('init_vid_i')
        init_vid_i = init_vid_i.reshape(init_vid_i.shape[0], -1)
        # Get video and batch stats
        video, updates = apply_fn(
            {'params': params, 'batch_stats': batch_stats},
            grid, train=True, mutable=['batch_stats']
            )
        # Initialize loss dictionary
        ldict = {}
        # Make ml live near stokes I
        chi2 = Trainer._loss_ml_overlap(
            video[..., 0],
            init_vid_i,
            tau = 0.01
            )
        ldict['overlap'] = chi2
        # Separate polarimetric channels
        videopol = {
            'I': ut.to_complex(init_vid_i),
            'Q': ut.to_complex(init_vid_i * video[..., 0] * video[..., 1]),
            'U': ut.to_complex(init_vid_i * video[..., 0] * video[..., 2])
            }
        # Data product loss functions
        for dtype in data:
            pol = dtype[-1]
            chi2 = Trainer._loss_chi(
                videopol[pol],
                data[dtype],
                dtype[:-1],
                )
            ldict[dtype] = chi2
        # Total loss
        loss = jnp.sum(jnp.array(list(ldict.values())))
        return loss, (updates, ldict, (video,))

    @staticmethod
    def _loss_fn_div_gains(*args, **kwargs):
        """Loss function for the static + dynamic decomposition, with gains.

        Trains two networks at once -- a time-independent (static) and a
        time-variable (dynamic) component -- together with the amplitude and
        phase gain modules. The flux split between the two components is
        taken as given through ``min_lcurve``. See
        :meth:`_loss_fn_div_gains_fluxreg` for the variant that learns the
        split instead.

        Args:
            *args: Parameters, batch normalization statistics and apply
                functions of the static network, the dynamic network and
                the two gain modules.
            **kwargs: ``data``, ``s_grid``, ``d_grid``, ``lcurve``,
                ``min_lcurve``, ``bl_indx`` and the regularizer weights
                (``w_border`` and friends).

        Returns:
            The total loss and an auxiliary tuple ``(s_updates, d_updates,
            ldict, (static, dynamic, video))``.
        """
        # Unpack states
        s_params, d_params, ag_params, pg_params, \
        s_batch_stats, d_batch_stats, s_apply_fn, \
        d_apply_fn, ag_apply_fn, pg_apply_fn = args
        # Unpack kwargs
        data = kwargs.get('data')
        s_grid = kwargs.get('s_grid')
        d_grid = kwargs.get('d_grid')
        lcurve = kwargs.get('lcurve')
        min_lcurve = kwargs.get('min_lcurve')
        bl_indx = kwargs.get('bl_indx')
        w_border = kwargs.get('w_border', 1e3)
        w_flux = kwargs.get('w_flux', 1e3)
        # Get static and dynamic videos and batch stats
        static, s_updates  = s_apply_fn(
            {'params': s_params, 'batch_stats': s_batch_stats},
            s_grid, train=True, mutable=['batch_stats']
            )
        dynamic, d_updates = d_apply_fn(
            {'params': d_params, 'batch_stats': d_batch_stats},
            d_grid, train=True, mutable=['batch_stats']
            )
        # Initialize loss dictionary
        ldict = {}
        # Border regularization
        loss_bd = w_border * Trainer._loss_border(static[..., 0])
        loss_bd += w_border * Trainer._loss_border(dynamic[..., 0])
        ldict['border'] = loss_bd
        # Flux regularization
        # Enforce a total flux of 1 in both parts
        loss_flux_sta = w_flux * Trainer._loss_static_flux(static[..., 0])
        loss_flux_dyn = w_flux * Trainer._loss_dynamic_flux(dynamic[..., 0])
        ldict['s_flux'] = loss_flux_sta
        ldict['d_flux'] = loss_flux_dyn
        # Now rescale accordingly and add the static and dynamic outputs
        modlcurve = lcurve - min_lcurve
        modlcurve = modlcurve.reshape(-1, 1, 1)
        static *= min_lcurve
        dynamic *= modlcurve
        video = static + dynamic
        # Separate polarimetric channels
        videopol = {'I': ut.to_complex(video[...,0])}
        # Apply gain corrections
        gain_corr_data = Trainer._loss_gains(
            data,
            ag_apply_fn,
            ag_params,
            pg_apply_fn,
            pg_params,
            bl_indx
            )
        # Data product loss functions
        for dtype in data:
            chi2 = Trainer._loss_chi(
                videopol['I'],
                data[dtype],
                dtype[:-1],
                gain_corr_data=gain_corr_data
                )
            ldict[dtype] = chi2
        # Total loss
        loss = jnp.sum(jnp.array(list(ldict.values())))
        return loss, (s_updates, d_updates, ldict, (static, dynamic, video))
    
    @staticmethod
    def _loss_fn_div_gains_fluxreg(*args, **kwargs):
        """Static + dynamic decomposition with a regularized flux split.

        As :meth:`_loss_fn_div_gains`, but the static flux density is not
        given: it is pushed towards its value by the ``min_dyn``
        regularizer, which minimizes the persistent flux left in the
        dynamic component, so that time-constant emission accumulates in
        the static network.

        Args:
            *args: Parameters, batch normalization statistics and apply
                functions of the static network, the dynamic network and
                the two gain modules.
            **kwargs: ``data``, ``s_grid``, ``d_grid``, ``bl_indx`` and the
                regularizer weights.

        Returns:
            The total loss and an auxiliary tuple ``(s_updates, d_updates,
            ldict, (static, dynamic, video))``.
        """
        # Unpack states
        s_params, d_params, ag_params, pg_params, \
            s_batch_stats, d_batch_stats, s_apply_fn, \
                d_apply_fn, ag_apply_fn, pg_apply_fn = args
        # Unpack kwargs
        data = kwargs.get('data')
        s_grid = kwargs.get('s_grid')
        d_grid = kwargs.get('d_grid')
        bl_indx = kwargs.get('bl_indx')
        w_border = kwargs.get('w_border', 1e3)
        w_flux = kwargs.get('w_flux', 5)
        # Get static and dynamic videos and batch stats
        static, s_updates  = s_apply_fn(
            {'params': s_params, 'batch_stats': s_batch_stats},
            s_grid, train=True, mutable=['batch_stats']
            )
        dynamic, d_updates = d_apply_fn(
            {'params': d_params, 'batch_stats': d_batch_stats},
            d_grid, train=True, mutable=['batch_stats']
            )
        # Initialize loss dictionary
        ldict = {}
        # Border regularization
        loss_bd = w_border * Trainer._loss_border(static[..., 0])
        loss_bd += w_border * Trainer._loss_border(dynamic[..., 0])
        ldict['border'] = loss_bd
        # Flux regularization
        # Minimize persistent flux in dynamic component
        loss_min_dyn = w_flux * Trainer._loss_min_dynamics(dynamic[..., 0])
        ldict['min_dyn'] = loss_min_dyn
        # Add the static and dynamic outputs
        video = static + dynamic
        # Separate polarimetric channels
        videopol = {'I': ut.to_complex(video[...,0])}
        # Apply gain corrections
        gain_corr_data = Trainer._loss_gains(
            data,
            ag_apply_fn,
            ag_params,
            pg_apply_fn,
            pg_params,
            bl_indx
            )
        # Data product loss functions
        for dtype in data:
            chi2 = Trainer._loss_chi(
                videopol['I'],
                data[dtype],
                dtype[:-1],
                gain_corr_data=gain_corr_data
                )
            ldict[dtype] = chi2
        # Total loss
        loss = jnp.sum(jnp.array(list(ldict.values())))
        return loss, (s_updates, d_updates, ldict, (static, dynamic, video))

    @staticmethod
    def _loss_fn_div_gains_fluxpar(*args, **kwargs):
        """Static + dynamic decomposition with a learnable flux ratio.

        As :meth:`_loss_fn_div_gains`, but the flux split is an explicit
        learnable parameter, carried by an extra
        ``kine.model._StaticFluxDensity`` module.

        Note:
            Not currently reachable: :meth:`_which_loss_fn` does not select
            this loss. It is kept for experiments with an explicitly fitted
            flux ratio.

        Args:
            *args: Parameters, batch normalization statistics and apply
                functions of the static network, the dynamic network, the
                flux density module and the two gain modules.
            **kwargs: ``data``, ``s_grid``, ``d_grid``, ``bl_indx`` and the
                regularizer weights.

        Returns:
            The total loss and an auxiliary tuple ``(s_updates, d_updates,
            ldict, (static, dynamic, video))``.
        """
        # Unpack states
        s_params, d_params, fd_params, ag_params, pg_params, \
            s_batch_stats, d_batch_stats, s_apply_fn, d_apply_fn, \
                fd_apply_fn, ag_apply_fn, pg_apply_fn = args
        # Unpack kwargs
        data = kwargs.get('data')
        s_grid = kwargs.get('s_grid')
        d_grid = kwargs.get('d_grid')
        lcurve = kwargs.get('lcurve')
        min_lcurve = kwargs.get('min_lcurve')
        bl_indx = kwargs.get('bl_indx')
        w_border = kwargs.get('w_border', 1e3)
        w_flux = kwargs.get('w_flux', 1e3)
        # Get static and dynamic videos and batch stats
        static, s_updates  = s_apply_fn(
            {'params': s_params, 'batch_stats': s_batch_stats},
            s_grid, train=True, mutable=['batch_stats']
            )
        dynamic, d_updates = d_apply_fn(
            {'params': d_params, 'batch_stats': d_batch_stats},
            d_grid, train=True, mutable=['batch_stats']
            )
        # Initialize loss dictionary
        ldict = {}
        # Border regularization
        loss_bd = w_border * Trainer._loss_border(static[..., 0])
        loss_bd += w_border * Trainer._loss_border(dynamic[..., 0])
        ldict['border'] = loss_bd
        # Flux regularization
        # Enforce a total flux of 1 in both parts
        loss_flux_sta = w_flux * Trainer._loss_static_flux(static[..., 0])
        loss_flux_dyn = w_flux * Trainer._loss_dynamic_flux(dynamic[..., 0])
        ldict['s_flux'] = loss_flux_sta
        ldict['d_flux'] = loss_flux_dyn
        # Find static flux density
        min_lcurve = fd_apply_fn({'params': fd_params})
        # Now rescale accordingly and add the static and dynamic outputs
        modlcurve = lcurve - min_lcurve
        modlcurve = modlcurve.reshape(-1, 1, 1)
        video = static * min_lcurve + dynamic * modlcurve
        # Separate polarimetric channels
        videopol = {'I': ut.to_complex(video[...,0])}
        # Apply gain corrections
        gain_corr_data = Trainer._loss_gains(
            data,
            ag_apply_fn,
            ag_params,
            pg_apply_fn,
            pg_params,
            bl_indx
            )
        # Data product loss functions
        for dtype in data:
            chi2 = Trainer._loss_chi(
                videopol['I'],
                data[dtype],
                dtype[:-1],
                gain_corr_data=gain_corr_data
                )
            ldict[dtype] = chi2
        # Total loss
        loss = jnp.sum(jnp.array(list(ldict.values())))
        return loss, \
            (s_updates, d_updates, ldict, (static, dynamic, video, min_lcurve))

# Gain and Chi selection loss functions ----------------------------------------

    @staticmethod
    def _loss_gains(
        data,
        ag_apply_fn,
        ag_params,
        pg_apply_fn,
        pg_params,
        bl_indx
    ):
        """Apply the fitted gains to the measured data.

        The gains are applied to the *data* rather than to the model, so
        that the comparison is made in the corrupted frame. Which
        correction is used follows from the data products being fitted:
        amplitude gains alone for ``ampI``/``logampI``, amplitude and phase
        gains for ``visI``.

        Args:
            data: Data products dictionary, as built by
                :meth:`~kine.obsdata.Obsdata.get_data`.
            ag_apply_fn: Apply function of the
                :class:`~kine.model.AmplitudeGains` module.
            ag_params: Parameters of the amplitude gain module.
            pg_apply_fn: Apply function of the
                :class:`~kine.model.PhaseGains` module.
            pg_params: Parameters of the phase gain module.
            bl_indx: Per-baseline site indices, from
                :meth:`~kine.obsdata.Obsdata.set_gains_vars`.

        Returns:
            The gain-corrected target amplitudes or complex visibilities,
            or ``None`` if no gain-correctable data product is present.
        """
        if any(x in data for x in ['ampI', 'logampI']):
            dtype = 'ampI' if 'ampI' in data else 'logampI'
            frames = jnp.arange(len(data[dtype]['target']), dtype=int)
            visamp = data[dtype]['target'].copy()
            agi, agj = ag_apply_fn({'params': ag_params}, bl_indx, frames)
            return agi * agj * visamp

        if 'visI' in data:
            compvis = data['visI']['target'].copy()
            frames = jnp.arange(len(data['visI']['target']), dtype=int)
            agi, agj = ag_apply_fn({'params': ag_params}, bl_indx, frames)
            pgi, pgj = pg_apply_fn({'params': pg_params}, bl_indx, frames)
            gi, gj = agi * jnp.exp(1j * pgi), agj * jnp.exp(1j * pgj)
            return gi * jnp.conj(gj) * compvis

    @staticmethod
    def _loss_chi(video, data, dtype, **kwargs):
        """Dispatch to the loss term matching a data product and imaging mode.

        Three variants exist per data product: ``_2d`` for static imaging
        (no ``padmask`` in `data`), ``_3d`` for dynamic imaging, and
        ``_3d_nfft`` for dynamic imaging through the NUFFT. In the NUFFT
        case the visibilities, closure phases and log closure amplitudes
        are computed here before being handed to the leaf term.

        Args:
            video: Complex image or video array evaluated by the network.
            data: Data product dictionary, holding at least ``target``,
                ``sigma`` and either ``A`` (the Fourier operator) or
                ``padmask``.
            dtype: Data product name without its trailing polarization
                letter, e.g. ``'vis'``, ``'amp'``, ``'logamp'``,
                ``'cphase'``, ``'logcamp'``, ``'bs'`` or ``'mbreve'``.
            **kwargs: ``gain_corr_data`` for the direct Fourier transform
                path, or ``uv``, ``pulses``, ``uvind``, ``tria`` and
                ``quad`` for the NUFFT path.

        Returns:
            The :math:`\\chi^2` of that data product.
        """
        # Use the NUFFT operator selected during data preparation
        if isinstance(data.get('A'), NUFFT):
            return Trainer._loss_chi_nufft(video, data, dtype,
                                         kwargs.get('gain_corr_data'))
        # Check if static (no padmask) or dynamic imaging
        if 'padmask' in data:
            # Check if using NUFFT
            if 'uv' in kwargs:
                # Unpack NUFTT variables
                uv = kwargs['uv']
                pulses = kwargs['pulses']
                uvind = kwargs['uvind']
                tria = kwargs['tria']
                quad = kwargs['quad']
                # Parallelize NUFFT with jax.vmap
                # (eps=1e-3 works just fine)
                def single_nufft(img, v, u, pulse):
                    return nufft2(img, v, u, eps=1e-3) * pulse
                multi_nufft = jax.vmap(single_nufft, in_axes=(0, 0, 0, 0))
                # Get visibilites from the NUFFT
                batch = jnp.arange(video.shape[0])[:, None]
                video = video.reshape(video.shape[0], NPIX, NPIX)
                vis = multi_nufft(video, uv['v'], uv['u'], pulses)
                # Select loss based on dtype
                if dtype == 'vis':
                    return Trainer._loss_vis_3d_nfft(vis[batch, uvind], data)
                if dtype == 'amp':
                    amp  = jnp.abs(vis[batch, uvind])
                    return Trainer._loss_amp_3d_nfft(amp, data)
                if dtype == 'logamp':
                    eps = 1e-12
                    logamp = jnp.abs(vis[batch, uvind])
                    logamp = jnp.log(logamp + eps)
                    return Trainer._loss_logamp_3d_nfft(logamp, data)
                if dtype == 'cphase':
                    expvis = vis[:, None, :, None]
                    exptria = tria[..., None]
                    whichvis = jnp.take_along_axis(
                        expvis,
                        exptria,
                        axis=2
                    ).squeeze(-1)
                    cphase = jnp.prod(whichvis, axis=2)
                    cphase = jnp.angle(cphase)
                    return Trainer._loss_cphase_3d_nfft(cphase, data)
                if dtype == 'logcamp':
                    eps = 1e-12
                    expvis = vis[:, None, :, None]
                    expquad = quad[..., None]
                    whichvis = jnp.take_along_axis(
                        expvis,
                        expquad,
                        axis=2
                    ).squeeze(-1)
                    whichvis = jnp.log(jnp.abs(whichvis) + eps)
                    logcamp = whichvis[..., 0] \
                            + whichvis[..., 1] \
                            - whichvis[..., 2] \
                            - whichvis[..., 3]
                    return Trainer._loss_logcamp_3d_nfft(logcamp, data)
            else:
                # Unpack gains
                gain_corr_data = kwargs.get('gain_corr_data', None)
                # Select loss based on dtype
                if dtype == 'vis':
                    return Trainer._loss_vis_3d(video, data, gain_corr_data)
                if dtype == 'amp':
                    return Trainer._loss_amp_3d(video, data, gain_corr_data)
                if dtype == 'logamp':
                    return Trainer._loss_logamp_3d(video, data, gain_corr_data)
                if dtype == 'cphase':
                    return Trainer._loss_cphase_3d(video, data)
                if dtype == 'logcamp':
                    return Trainer._loss_logcamp_3d(video, data)
                if dtype == 'bs':
                    return Trainer._loss_bs_3d(video, data)
                if dtype == 'mbreve':
                    return Trainer._loss_mbreve_3d(video, data)
        else:
            # Select loss based on dtype
            if dtype == 'vis':
                return Trainer._loss_vis_2d(video, data)
            if dtype == 'amp':
                return Trainer._loss_amp_2d(video, data)
            if dtype == 'logamp':
                return Trainer._loss_logamp_2d(video, data)
            if dtype == 'cphase':
                return Trainer._loss_cphase_2d(video, data)
            if dtype == 'logcamp':
                return Trainer._loss_logcamp_2d(video, data)
            if dtype == 'bs':
                return Trainer._loss_bs_2d(video, data)

    @staticmethod
    def _loss_chi_nufft(image, data, dtype, gain_corr_data=None):
        """Compute a static or multi-frame loss using NUFFT predictions.

        ``dtype`` excludes the polarization letter, e.g. ``vis`` from ``visI``.
        """
        vis = data['A'](image)
        # Add a frame axis so single images and videos use the same indexing
        if vis.ndim == 2:
            vis = vis[None, ...]
        padmask = data.get('padmask', jnp.ones_like(data['sigma']))
        # Use 1 for padded predictions to avoid undefined gradients in logs or phases
        # The mask still excludes these entries from the loss
        vis = jnp.where(padmask[:, None, :], vis, 1 + 0j)
        target = data['target']
        # Use gain-corrected visibility or amplitude targets, as in the DFT path
        if gain_corr_data is not None and dtype in ('vis', 'amp', 'logamp'):
            target = gain_corr_data
        values = {'target': target, 'sigma': data['sigma'], 'padmask': padmask}
        # Form the requested product from its baseline legs (one, three or four)
        if dtype == 'vis':
            return Trainer._loss_vis_3d_nfft(vis[:, 0, :], values)
        if dtype == 'amp':
            return Trainer._loss_amp_3d_nfft(jnp.abs(vis[:, 0, :]), values)
        if dtype == 'logamp':
            return Trainer._loss_logamp_3d_nfft(jnp.log(jnp.abs(vis[:, 0, :]) + 1e-12), values)
        if dtype == 'bs':
            return Trainer._loss_vis_3d_nfft(jnp.prod(vis, axis=1), values)
        if dtype == 'cphase':
            return Trainer._loss_cphase_3d_nfft(jnp.angle(jnp.prod(vis, axis=1)), values)
        if dtype == 'logcamp':
            logs = jnp.log(jnp.abs(vis))
            return Trainer._loss_logcamp_3d_nfft(
                logs[:, 0, :]+logs[:, 1, :]-logs[:, 2, :]-logs[:, 3, :], values)
        raise NotImplementedError(f"NUFFT data product {dtype!r} is not supported")

# Data product loss functions --------------------------------------------------

    @staticmethod
    def _loss_vis_2d(image, data):
        """Complex visibility :math:`\\chi^2` for a static image.

        Args:
            image: Complex image array.
            data: Data product dictionary with ``A``, ``target``, ``sigma``.

        Returns:
            Mean squared visibility residual, in units of ``sigma``,
            divided by two (one for each of the real and imaginary parts).
        """
        vis = jax.lax.batch_matmul(data['A'][0, ...], image).squeeze(axis=-1)
        return (
            jnp.mean(
                (jnp.abs(vis - data['target'])/data['sigma'])**2
            ) / 2
        )

    @staticmethod
    def _loss_vis_3d(video, data, gvis):
        """Complex visibility :math:`\\chi^2` for a video.

        Args:
            video: Complex video array.
            data: Data product dictionary with ``A``, ``target``, ``sigma``
                and ``padmask``.
            gvis: Gain-corrected target visibilities from
                :meth:`_loss_gains`, or ``None`` to compare against the
                uncorrected ``target``.

        Returns:
            Padding-masked mean squared visibility residual, divided by two.
        """
        gvis = data['target'] if gvis is None else gvis
        vis = jax.lax.batch_matmul(
            data['A'][:, 0, ...], video
        ).squeeze(axis=-1)
        return (
            jnp.sum(
                (jnp.abs(vis - gvis)/data['sigma'])**2 * data['padmask']
            ) / (2*data['padmask'].sum())
        )

    @staticmethod
    def _loss_vis_3d_nfft(vis, data):
        """Complex visibility :math:`\\chi^2` for a video, NUFFT path.

        Args:
            vis: Visibilities already sampled by the NUFFT.
            data: Data product dictionary with ``target``, ``sigma`` and
                ``padmask``.

        Returns:
            Padding-masked mean squared visibility residual, divided by two.
        """
        return (
            jnp.sum(
                (jnp.abs(vis - data['target'])/data['sigma'])**2
                * data['padmask']
            ) / (2*data['padmask'].sum())
        )

    @staticmethod
    def _loss_amp_2d(image, data):
        """Visibility amplitude :math:`\\chi^2` for a static image.

        Args:
            image: Complex image array.
            data: Data product dictionary with ``A``, ``target``, ``sigma``.

        Returns:
            Mean squared amplitude residual, in units of ``sigma``.
        """
        amp = jnp.abs(
            jax.lax.batch_matmul(data['A'][0, ...], image).squeeze(axis=-1)
        )
        return (
            jnp.mean(
                (jnp.abs(amp - data['target'])/data['sigma'])**2
            ) 
        )

    @staticmethod
    def _loss_amp_3d(video, data, gamp):
        """Visibility amplitude :math:`\\chi^2` for a video.

        Args:
            video: Complex video array.
            data: Data product dictionary with ``A``, ``target``, ``sigma``
                and ``padmask``.
            gamp: Gain-corrected target amplitudes from
                :meth:`_loss_gains`, or ``None`` to use ``target``.

        Returns:
            Padding-masked mean squared amplitude residual.
        """
        gamp = data['target'] if gamp is None else gamp
        amp = jnp.abs(
            jax.lax.batch_matmul(data['A'][:, 0, ...], video).squeeze(axis=-1)
        )
        return (
            jnp.sum(
                (jnp.abs(amp - gamp)/data['sigma'])**2 * data['padmask']
            ) / data['padmask'].sum()
        )

    @staticmethod
    def _loss_amp_3d_nfft(amp, data):
        """Visibility amplitude :math:`\\chi^2` for a video, NUFFT path.

        Args:
            amp: Amplitudes already sampled by the NUFFT.
            data: Data product dictionary with ``target``, ``sigma`` and
                ``padmask``.

        Returns:
            Padding-masked mean squared amplitude residual.
        """
        return (
            jnp.sum(
                (jnp.abs(amp - data['target'])/data['sigma'])**2
                * data['padmask']
            ) / data['padmask'].sum()
        )

    @staticmethod
    def _loss_logamp_2d(image, data):
        """Log visibility amplitude :math:`\\chi^2` for a static image.

        Args:
            image: Complex image array.
            data: Data product dictionary with ``A``, ``target``, ``sigma``.

        Returns:
            Mean squared log-amplitude residual.
        """
        eps = 1e-12
        sigma = data['sigma'] / data['target']
        target = jnp.log(data['target'] + eps)
        logamp = jnp.abs(
            jax.lax.batch_matmul(data['A'][0, ...], image).squeeze(axis=-1)
        )
        logamp = jnp.log(logamp + eps)
        return (
            jnp.mean(
                (jnp.abs(logamp - target)/sigma)**2
            )
        )

    @staticmethod
    def _loss_logamp_3d(video, data, gamp):
        """Log visibility amplitude :math:`\\chi^2` for a video.

        Args:
            video: Complex video array.
            data: Data product dictionary with ``A``, ``target``, ``sigma``
                and ``padmask``.
            gamp: Gain-corrected target amplitudes from
                :meth:`_loss_gains`, or ``None`` to use ``target``.

        Returns:
            Padding-masked mean squared log-amplitude residual.
        """
        gamp = data['target'] if gamp is None else gamp
        data['sigma'] = data['sigma'] / gamp
        gamp = jnp.log(gamp + 1e-12)
        logamp = jnp.abs(
            jax.lax.batch_matmul(data['A'][:, 0, ...], video).squeeze(axis=-1)
        )
        logamp = jnp.log(logamp + 1e-12)
        return (
            jnp.sum(
                (jnp.abs(logamp - gamp)/data['sigma'])**2 * data['padmask']
            ) / data['padmask'].sum()
        )

    @staticmethod
    def _loss_logamp_3d_nfft(logamp, data):
        """Log visibility amplitude :math:`\\chi^2` for a video, NUFFT path.

        Args:
            logamp: Log amplitudes already computed from the NUFFT output.
            data: Data product dictionary with ``target``, ``sigma`` and
                ``padmask``.

        Returns:
            Padding-masked mean squared log-amplitude residual.
        """
        data['sigma'] = data['sigma'] / data['target']
        data['target'] = jnp.log(data['target'] + 1e-12)
        return (
            jnp.sum(
                (jnp.abs(logamp - data['target'])/data['sigma'])**2
                * data['padmask']
            ) / data['padmask'].sum()
        )

    @staticmethod
    def _loss_logcamp_2d(image, data):
        """Log closure amplitude :math:`\\chi^2` for a static image.

        Args:
            image: Complex image array.
            data: Data product dictionary whose ``A`` holds the four
                Fourier operators of each quadrangle.

        Returns:
            Mean squared log closure amplitude residual.
        """
        vis1 = jax.lax.batch_matmul(data['A'][0, ...], image).squeeze(axis=-1)
        vis2 = jax.lax.batch_matmul(data['A'][1, ...], image).squeeze(axis=-1)
        vis3 = jax.lax.batch_matmul(data['A'][2, ...], image).squeeze(axis=-1)
        vis4 = jax.lax.batch_matmul(data['A'][3, ...], image).squeeze(axis=-1)
        logcamp = jnp.log(jnp.abs(vis1)) \
                + jnp.log(jnp.abs(vis2)) \
                - jnp.log(jnp.abs(vis3)) \
                - jnp.log(jnp.abs(vis4))
        return (
            jnp.mean(
                (jnp.abs(logcamp - data['target'])/data['sigma'])**2
            )
        )

    @staticmethod
    def _loss_logcamp_3d(video, data):
        """Log closure amplitude :math:`\\chi^2` for a video.

        Args:
            video: Complex video array.
            data: Data product dictionary whose ``A`` holds the four
                Fourier operators of each quadrangle, plus ``padmask``.

        Returns:
            Padding-masked mean squared log closure amplitude residual.
        """
        vis1 = jax.lax.batch_matmul(
            data['A'][:, 0, ...], video
        ).squeeze(axis=-1)
        vis2 = jax.lax.batch_matmul(
            data['A'][:, 1, ...], video
        ).squeeze(axis=-1)
        vis3 = jax.lax.batch_matmul(
            data['A'][:, 2, ...], video
        ).squeeze(axis=-1)
        vis4 = jax.lax.batch_matmul(
            data['A'][:, 3, ...], video
        ).squeeze(axis=-1)
        logcamp = jnp.log(jnp.abs(vis1)) \
                + jnp.log(jnp.abs(vis2)) \
                - jnp.log(jnp.abs(vis3)) \
                - jnp.log(jnp.abs(vis4))
        return (
            jnp.sum(
                (jnp.abs(logcamp - data['target'])/data['sigma'])**2
                * data['padmask']
            ) / data['padmask'].sum()
        )

    @staticmethod
    def _loss_logcamp_3d_nfft(logcamp, data):
        """Log closure amplitude :math:`\\chi^2` for a video, NUFFT path.

        Args:
            logcamp: Log closure amplitudes already formed from the NUFFT
                output.
            data: Data product dictionary with ``target``, ``sigma`` and
                ``padmask``.

        Returns:
            Padding-masked mean squared log closure amplitude residual.
        """
        return (
            jnp.sum(
                (jnp.abs(logcamp - data['target'])/data['sigma'])**2
                * data['padmask']
            ) / data['padmask'].sum()
        )

    @staticmethod
    def _loss_cphase_2d(image, data):
        """Closure phase :math:`\\chi^2` for a static image.

        Uses the angular form :math:`2(1 - \\cos\\Delta\\phi)/\\sigma^2`, which
        is well behaved across the :math:`\\pm\\pi` wrap. ``target`` and
        ``sigma`` are converted from degrees to radians in place.

        Args:
            image: Complex image array.
            data: Data product dictionary whose ``A`` holds the three
                Fourier operators of each triangle.

        Returns:
            Mean closure phase :math:`\\chi^2`.
        """
        data['target'] = jnp.deg2rad(data['target'])
        data['sigma'] = jnp.deg2rad(data['sigma'])
        vis1 = jax.lax.batch_matmul(data['A'][0, ...], image).squeeze(axis=-1)
        vis2 = jax.lax.batch_matmul(data['A'][1, ...], image).squeeze(axis=-1)
        vis3 = jax.lax.batch_matmul(data['A'][2, ...], image).squeeze(axis=-1)
        cphase = jnp.angle(vis1 * vis2 * vis3)
        return (
            2 * jnp.mean(
                ((1.0 - jnp.cos(cphase - data['target']))/data['sigma']**2)
            )
        )

    @staticmethod
    def _loss_cphase_3d(video, data):
        """Closure phase :math:`\\chi^2` for a video.

        Args:
            video: Complex video array.
            data: Data product dictionary whose ``A`` holds the three
                Fourier operators of each triangle, plus ``padmask``.

        Returns:
            Padding-masked closure phase :math:`\\chi^2`.
        """
        data['target'] = jnp.deg2rad(data['target'])
        data['sigma'] = jnp.deg2rad(data['sigma'])
        vis1 = jax.lax.batch_matmul(
            data['A'][:, 0, ...], video
        ).squeeze(axis=-1)
        vis2 = jax.lax.batch_matmul(
            data['A'][:, 1, ...], video
        ).squeeze(axis=-1)
        vis3 = jax.lax.batch_matmul(
            data['A'][:, 2, ...], video
        ).squeeze(axis=-1)
        cphase = jnp.angle(vis1 * vis2 * vis3)
        return (
            2 * jnp.sum(
                ((1.0 - jnp.cos(cphase - data['target']))/data['sigma']**2)
                * data['padmask']
            ) / data['padmask'].sum()
        )

    @staticmethod
    def _loss_cphase_3d_nfft(cphase, data):
        """Closure phase :math:`\\chi^2` for a video, NUFFT path.

        Args:
            cphase: Closure phases already formed from the NUFFT output.
            data: Data product dictionary with ``target``, ``sigma`` and
                ``padmask``.

        Returns:
            Padding-masked closure phase :math:`\\chi^2`.
        """
        data['target'] = jnp.deg2rad(data['target'])
        data['sigma'] = jnp.deg2rad(data['sigma'])
        return (
            2 * jnp.sum(
                ((1.0 - jnp.cos(cphase - data['target']))/data['sigma']**2)
                * data['padmask']
            ) / data['padmask'].sum()
        )

    @staticmethod
    def _loss_bs_2d(image, data):
        """Bispectrum :math:`\\chi^2` for a static image.

        Args:
            image: Complex image array.
            data: Data product dictionary whose ``A`` holds the three
                Fourier operators of each triangle.

        Returns:
            Mean squared bispectrum residual, divided by two.
        """
        vis1 = jax.lax.batch_matmul(data['A'][0, ...], image).squeeze(axis=-1)
        vis2 = jax.lax.batch_matmul(data['A'][1, ...], image).squeeze(axis=-1)
        vis3 = jax.lax.batch_matmul(data['A'][2, ...], image).squeeze(axis=-1)
        bs = vis1 * vis2 * vis3
        return (
            jnp.mean(
                (jnp.abs(bs - data['target'])/data['sigma'])**2
            ) / 2
        )

    @staticmethod
    def _loss_bs_3d(video, data):
        """Bispectrum :math:`\\chi^2` for a video.

        Args:
            video: Complex video array.
            data: Data product dictionary whose ``A`` holds the three
                Fourier operators of each triangle, plus ``padmask``.

        Returns:
            Padding-masked mean squared bispectrum residual, divided by two.
        """
        vis1 = jax.lax.batch_matmul(
            data['A'][:, 0, ...], video
        ).squeeze(axis=-1)
        vis2 = jax.lax.batch_matmul(
            data['A'][:, 1, ...], video
        ).squeeze(axis=-1)
        vis3 = jax.lax.batch_matmul(
            data['A'][:, 2, ...], video
        ).squeeze(axis=-1)
        bs = vis1 * vis2 * vis3
        return (
            jnp.sum(
                (jnp.abs(bs - data['target'])/data['sigma'])**2
                * data['padmask']
            ) / (2*data['padmask'].sum())
        )

    @staticmethod
    def _loss_mbreve_2d(image, data):
        """Complex polarization ratio :math:`\\breve{m}` :math:`\\chi^2`, static.

        :math:`\\breve{m} = (\\tilde{Q} + i\\tilde{U})/\\tilde{I}` is formed
        from the Stokes I, Q and U images.

        Args:
            image: Sequence of the Stokes I, Q and U image arrays.
            data: Data product dictionary with ``A``, ``target``, ``sigma``.

        Returns:
            Mean squared :math:`\\breve{m}` residual, divided by two.
        """
        visI = jax.lax.batch_matmul(
            data['A'][0, ...], image[0]
        ).squeeze(axis=-1)
        visQ = jax.lax.batch_matmul(
            data['A'][0, ...], image[1]
        ).squeeze(axis=-1)
        visU = jax.lax.batch_matmul(
            data['A'][0, ...], image[2]
        ).squeeze(axis=-1)
        mbreve = (visQ + 1j * visU) / visI
        return (
            jnp.mean(
                (jnp.abs(mbreve - data['target'])/data['sigma'])**2
            ) / 2
        )

    @staticmethod
    def _loss_mbreve_3d(video, data):
        """Complex polarization ratio :math:`\\breve{m}` :math:`\\chi^2`, dynamic.

        Args:
            video: Sequence of the Stokes I, Q and U video arrays.
            data: Data product dictionary with ``A``, ``target``, ``sigma``
                and ``padmask``.

        Returns:
            Padding-masked mean squared :math:`\\breve{m}` residual, divided
            by two.
        """
        visI = jax.lax.batch_matmul(
            data['A'][:, 0, ...], video[0]
        ).squeeze(axis=-1)
        visQ = jax.lax.batch_matmul(
            data['A'][:, 0, ...], video[1]
        ).squeeze(axis=-1)
        visU = jax.lax.batch_matmul(
            data['A'][:, 0, ...], video[2]
        ).squeeze(axis=-1)
        mbreve = (visQ + 1j * visU) / visI
        return (
            jnp.sum(
                (jnp.abs(mbreve - data['target'])/data['sigma'])**2
                * data['padmask']
            ) / (2*data['padmask'].sum())
        )

# Regularizer loss functions ---------------------------------------------------

    @staticmethod
    def _loss_lcurve(lcurve, frames, mask=None):
        """Light-curve regularizer for a single image or a stack of frames.

        Args:
            lcurve: Target total flux density per frame.
            frames: Image or video array whose frames are summed.
            mask: Optional per-frame mask. Masked-out frames (e.g. missing
                (epoch, frequency) combinations in multi-frequency
                multi-epoch imaging) are excluded from the loss.

        Returns:
            Summed squared departure of the reconstructed flux from
            `lcurve`.
        """
        lcurve = jnp.atleast_1d(lcurve)
        flux = jnp.sum(jnp.real(frames).reshape(lcurve.shape[0], -1), axis=1)
        res = (flux - lcurve)**2
        if mask is not None:
            res = res * mask
        return jnp.sum(res)

    @staticmethod
    def _loss_min_dynamics(dynamic):
        """Persistent-flux regularizer for the dynamic component.

        Penalizes emission that is present in every frame, so that
        time-constant structure moves into the static component instead.

        Args:
            dynamic: Dynamic component video array.

        Returns:
            Regularizer value.
        """
        return jnp.mean(
            jnp.sum(jnp.max(dynamic, axis=0))
        )

    @staticmethod
    def _loss_dynamic_flux(dynamic):
        """Total flux regularizer for the dynamic component.

        Args:
            dynamic: Dynamic component video array, one row per frame.

        Returns:
            Mean squared departure of each frame's total flux from unity.
        """
        return jnp.mean(
            (jnp.sum(dynamic, axis=1) - jnp.ones(dynamic.shape[0]))**2
        )

    @staticmethod
    def _loss_static_flux(static):
        """Total flux regularizer for the static component.

        Args:
            static: Static component image array.

        Returns:
            Squared departure of the total flux from unity.
        """
        return jnp.mean((jnp.sum(static) - 1.0)**2)

    @staticmethod
    def _loss_border(frame):
        """Field-of-view regularizer.

        Penalizes flux in a border of width ``NPIX // 20`` around each
        frame, keeping the source away from the edges of the field of
        view. Requires :data:`NPIX` to be set.

        Args:
            frame: Image or video array.

        Returns:
            Mean flux in the border region.
        """
        frame = jnp.real(frame).reshape(-1, NPIX, NPIX)
        pad = NPIX // 20
        return jnp.mean(
            frame[:, 0:pad, :].sum() + frame[:, -pad-1:-1, :].sum()
          + frame[:, :, 0:pad].sum() + frame[:, :, -pad-1:-1].sum()
        )

    @staticmethod
    def _loss_ml_overlap(larr, iarr, tau=0.1):
        """Overlap regularizer between linear polarization and Stokes I.

        Penalizes linear polarization where there is little total
        intensity, with an exponential weight of scale `tau`.

        Args:
            larr: Linear polarization fraction array.
            iarr: Stokes I array.
            tau: Total intensity scale below which polarization is
                suppressed.

        Returns:
            Regularizer value.
        """
        return jnp.mean(
            jnp.abs(larr) * jnp.exp(-jnp.abs(iarr) / tau)
        )


