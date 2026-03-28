"""Potential density anomaly (sigma) functions."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from ._constants import (
    gsw_sfac, offset,
    v000, v010, v020, v030, v040, v050, v060,
    v100, v110, v120, v130, v140, v150,
    v200, v210, v220, v230, v240,
    v300, v310, v320, v330,
    v400, v410, v420,
    v500, v510, v600,
)
from ._specvol import rho


def sigma0(SA: Array, CT: Array) -> Array:
    """Potential density anomaly with reference pressure of 0 dbar.

    Parameters
    ----------
    SA : Absolute Salinity [g/kg]
    CT : Conservative Temperature [°C]

    Returns
    -------
    sigma0 : potential density anomaly [kg/m³]
    """
    xs = jnp.sqrt(gsw_sfac * SA + offset)
    ys = CT * 0.025

    vp0 = (
        v000
        + xs * (v010 + xs * (v020 + xs * (v030 + xs * (v040 + xs * (v050 + v060 * xs)))))
        + ys * (
            v100 + xs * (v110 + xs * (v120 + xs * (v130 + xs * (v140 + v150 * xs))))
            + ys * (
                v200 + xs * (v210 + xs * (v220 + xs * (v230 + v240 * xs)))
                + ys * (
                    v300 + xs * (v310 + xs * (v320 + v330 * xs))
                    + ys * (v400 + xs * (v410 + v420 * xs) + ys * (v500 + v510 * xs + v600 * ys))
                )
            )
        )
    )
    return 1.0 / vp0 - 1000.0


def sigma1(SA: Array, CT: Array) -> Array:
    """Potential density anomaly with reference pressure of 1000 dbar."""
    return rho(SA, CT, 1000.0) - 1000.0


def sigma2(SA: Array, CT: Array) -> Array:
    """Potential density anomaly with reference pressure of 2000 dbar."""
    return rho(SA, CT, 2000.0) - 1000.0


def sigma3(SA: Array, CT: Array) -> Array:
    """Potential density anomaly with reference pressure of 3000 dbar."""
    return rho(SA, CT, 3000.0) - 1000.0


def sigma4(SA: Array, CT: Array) -> Array:
    """Potential density anomaly with reference pressure of 4000 dbar."""
    return rho(SA, CT, 4000.0) - 1000.0
