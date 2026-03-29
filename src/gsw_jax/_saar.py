"""Absolute Salinity Anomaly (SAAR) and related salinity conversions (TEOS-10).

SAAR (Seawater Absolute Salinity Anomaly Ratio) is obtained via trilinear
interpolation on a global grid; this implementation delegates to the compiled
C extension in gsw._gsw_ufuncs for correctness.

Baltic Sea handling follows the piecewise-linear boundary polygon in
c_reference/gsw_internal_const.h (GSW_BALTIC_DATA).

Transcribed from gsw_sa_from_sp, gsw_sp_from_sa, gsw_sstar_from_sa,
gsw_sa_from_sstar, gsw_deltasa_from_sp in
c_reference/gsw_oceanographic_toolbox.c (GSW-TEOS-10 V3.05).
"""

from __future__ import annotations

import numpy as np
import jax.numpy as jnp

from gsw._gsw_ufuncs import (
    saar as _saar_ufunc,
    sa_from_sp_baltic as _sa_from_sp_baltic_ufunc,
    sp_from_sa_baltic as _sp_from_sa_baltic_ufunc,
)

from ._constants import gsw_ups, gsw_sso

_GSW_ERROR_LIMIT = 1.0e10


def SA_from_SP(SP, p, lon, lat):
    """Absolute Salinity from Practical Salinity.

    Parameters
    ----------
    SP : array-like
        Practical Salinity [PSU]
    p : array-like
        Sea pressure [dbar]
    lon : array-like
        Longitude [deg E]
    lat : array-like
        Latitude [deg N]

    Returns
    -------
    SA : jax array
        Absolute Salinity [g/kg]

    Transcribed from gsw_sa_from_sp (C line 9438).
    """
    SP = np.asarray(SP)
    p = np.asarray(p)
    lon = np.asarray(lon)
    lat = np.asarray(lat)

    sa_baltic = _sa_from_sp_baltic_ufunc(SP, lon, lat)
    is_baltic = sa_baltic < _GSW_ERROR_LIMIT

    saar = _saar_ufunc(p, lon, lat)
    sa_open = gsw_ups * SP * (1.0 + saar)

    return jnp.asarray(np.where(is_baltic, sa_baltic, sa_open))


def SP_from_SA(SA, p, lon, lat):
    """Practical Salinity from Absolute Salinity.

    Parameters
    ----------
    SA : array-like
        Absolute Salinity [g/kg]
    p : array-like
        Sea pressure [dbar]
    lon : array-like
        Longitude [deg E]
    lat : array-like
        Latitude [deg N]

    Returns
    -------
    SP : jax array
        Practical Salinity [PSU]

    Transcribed from gsw_sp_from_sa (C line 9985).
    """
    SA = np.asarray(SA)
    p = np.asarray(p)
    lon = np.asarray(lon)
    lat = np.asarray(lat)

    sp_baltic = _sp_from_sa_baltic_ufunc(SA, lon, lat)
    is_baltic = sp_baltic < _GSW_ERROR_LIMIT

    saar = _saar_ufunc(p, lon, lat)
    sp_open = (SA / gsw_ups) / (1.0 + saar)

    return jnp.asarray(np.where(is_baltic, sp_baltic, sp_open))


def Sstar_from_SA(SA, p, lon, lat):
    """Preformed Salinity from Absolute Salinity.

    Parameters
    ----------
    SA : array-like
        Absolute Salinity [g/kg]
    p : array-like
        Sea pressure [dbar]
    lon : array-like
        Longitude [deg E]
    lat : array-like
        Latitude [deg N]

    Returns
    -------
    Sstar : jax array
        Preformed Salinity [g/kg]

    Transcribed from gsw_sstar_from_sa (C line 10937).
    Note: in the Baltic Sea, gsw_saar returns zero, so Sstar = SA there.
    """
    saar = _saar_ufunc(np.asarray(p), np.asarray(lon), np.asarray(lat))
    return jnp.asarray(np.asarray(SA) * (1.0 - 0.35 * saar) / (1.0 + saar))


def SA_from_Sstar(Sstar, p, lon, lat):
    """Absolute Salinity from Preformed Salinity.

    Parameters
    ----------
    Sstar : array-like
        Preformed Salinity [g/kg]
    p : array-like
        Sea pressure [dbar]
    lon : array-like
        Longitude [deg E]
    lat : array-like
        Latitude [deg N]

    Returns
    -------
    SA : jax array
        Absolute Salinity [g/kg]

    Transcribed from gsw_sa_from_sstar (C line 9507).
    Note: in the Baltic Sea, gsw_saar returns zero, so SA = Sstar there.
    """
    saar = _saar_ufunc(np.asarray(p), np.asarray(lon), np.asarray(lat))
    return jnp.asarray(np.asarray(Sstar) * (1.0 + saar) / (1.0 - 0.35 * saar))


def deltaSA_from_SP(SP, p, lon, lat):
    """Absolute Salinity Anomaly from Practical Salinity.

    Parameters
    ----------
    SP : array-like
        Practical Salinity [PSU]
    p : array-like
        Sea pressure [dbar]
    lon : array-like
        Longitude [deg E]
    lat : array-like
        Latitude [deg N]

    Returns
    -------
    deltaSA : jax array
        Absolute Salinity Anomaly [g/kg]

    Transcribed from gsw_deltasa_from_sp (C line 1803).
    """
    sa = SA_from_SP(SP, p, lon, lat)
    sr = gsw_ups * jnp.asarray(np.asarray(SP), dtype=sa.dtype)
    return sa - sr
