"""Stability and stratification functions (TEOS-10).

Transcribed from gsw_nsquared in
c_reference/gsw_oceanographic_toolbox.c (GSW-TEOS-10 V3.05).
"""

from __future__ import annotations

import jax.numpy as jnp

from ._constants import db2pa
from ._specvol import rho, alpha, beta
from ._pressure import grav


def Nsquared(SA, CT, p, lat):
    """Buoyancy (Brunt-Väisälä) frequency squared, N², and mid-pressures.

    Parameters
    ----------
    SA : array-like
        Absolute Salinity [g/kg], shape (..., n)
    CT : array-like
        Conservative Temperature [°C], shape (..., n)
    p : array-like
        Sea pressure [dbar], shape (..., n)
    lat : array-like
        Latitude [°N], shape broadcastable to SA

    Returns
    -------
    N2 : jax array
        Buoyancy frequency squared [rad²/s²], shape (..., n-1)
    p_mid : jax array
        Mid-point pressures [dbar], shape (..., n-1)

    Transcribed from gsw_nsquared (C line 6434).
    """
    SA = jnp.asarray(SA)
    CT = jnp.asarray(CT)
    p = jnp.asarray(p)
    lat = jnp.asarray(lat)

    sa_mid = 0.5 * (SA[:-1] + SA[1:])
    ct_mid = 0.5 * (CT[:-1] + CT[1:])
    p_mid = 0.5 * (p[:-1] + p[1:])

    # grav at the two bounding levels; average for grav_local
    # lat broadcasts over depth axis if needed
    if lat.ndim < p.ndim:
        lat = jnp.broadcast_to(lat, p.shape)
    grav_k = grav(lat[:-1], p[:-1])
    grav_k1 = grav(lat[1:], p[1:])
    grav_local = 0.5 * (grav_k + grav_k1)

    dSA = SA[1:] - SA[:-1]
    dCT = CT[1:] - CT[:-1]
    dp = p[1:] - p[:-1]

    rho_mid = rho(sa_mid, ct_mid, p_mid)
    alpha_mid = alpha(sa_mid, ct_mid, p_mid)
    beta_mid = beta(sa_mid, ct_mid, p_mid)

    n2 = (grav_local ** 2) * (rho_mid / (db2pa * dp)) * (
        beta_mid * dSA - alpha_mid * dCT
    )

    return n2, p_mid
