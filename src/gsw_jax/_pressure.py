"""Pressure, depth, and gravity functions."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from ._constants import deg2rad, gamma, db2pa, v005, v006
from ._enthalpy import dynamic_enthalpy
from ._specvol import _specvol_sso_0


def _enthalpy_sso_0(p: Array) -> Array:
    """Enthalpy at Standard Ocean Salinity and CT=0 as a function of p only."""
    z = p * 1e-4
    dyn_part = z * (
        9.726613854843870e-4
        + z * (
            -2.252956605630465e-5
            + z * (
                2.376909655387404e-6
                + z * (
                    -1.664294869986011e-7
                    + z * (-5.988108894465758e-9 + z * (-2.10787688100e-9 + 2.80192913290e-10 * z))
                )
            )
        )
    )
    return dyn_part * db2pa * 1e4


def z_from_p(p: Array, lat: Array, geo_strf_dyn_height: float = 0.0, sea_surface_geopotential: float = 0.0) -> Array:
    """Height from sea pressure and latitude.

    Parameters
    ----------
    p   : sea pressure [dbar]
    lat : latitude [°N]
    geo_strf_dyn_height : dynamic height anomaly [m²/s²], default 0
    sea_surface_geopotential : geopotential at zero sea pressure [m²/s²], default 0

    Returns
    -------
    z : height [m]  (negative in the ocean)
    """
    x = jnp.sin(lat * deg2rad)
    sin2 = x * x
    b = 9.780327 * (1.0 + (5.2792e-3 + 2.32e-5 * sin2) * sin2)
    a = -0.5 * gamma * b
    c = _enthalpy_sso_0(p) - (geo_strf_dyn_height + sea_surface_geopotential)
    return -2.0 * c / (b + jnp.sqrt(b * b - 4.0 * a * c))


def p_from_z(z: Array, lat: Array, geo_strf_dyn_height: float = 0.0, sea_surface_geopotential: float = 0.0) -> Array:
    """Sea pressure from height and latitude.

    Parameters
    ----------
    z : height [m]  (negative in the ocean)
    lat : latitude [°N]
    geo_strf_dyn_height : dynamic height anomaly [m²/s²], default 0
    sea_surface_geopotential : geopotential at zero sea pressure [m²/s²], default 0

    Returns
    -------
    p : sea pressure [dbar]

    Transcribed from gsw_p_from_z (C lines 6589-6617).
    """
    x = jnp.sin(lat * deg2rad)
    sin2 = x * x
    gs = 9.780327 * (1.0 + (5.2792e-3 + 2.32e-5 * sin2) * sin2)

    # First estimate from Saunders (1981)
    c1 = 5.25e-3 * sin2 + 5.92e-3
    p = -2.0 * z / ((1.0 - c1) + jnp.sqrt((1.0 - c1) * (1.0 - c1) + 8.84e-6 * z))

    df_dp = db2pa * _specvol_sso_0(p)
    f = _enthalpy_sso_0(p) + gs * (z - 0.5 * gamma * z * z) - (geo_strf_dyn_height + sea_surface_geopotential)
    p_old = p
    p = p_old - f / df_dp
    p_mid = 0.5 * (p + p_old)
    df_dp = db2pa * _specvol_sso_0(p_mid)
    return p_old - f / df_dp


def grav(lat: Array, p: Array) -> Array:
    """Gravitational acceleration at a given latitude and pressure.

    Parameters
    ----------
    lat : latitude [°N]
    p   : sea pressure [dbar]

    Returns
    -------
    grav : gravitational acceleration [m/s²]
    """
    x = jnp.sin(lat * deg2rad)
    sin2 = x * x
    gs = 9.780327 * (1.0 + (5.2792e-3 + 2.32e-5 * sin2) * sin2)
    z = z_from_p(p, lat, 0.0, 0.0)
    return gs * (1.0 - gamma * z)
