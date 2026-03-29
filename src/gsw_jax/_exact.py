"""Exact (Gibbs-based) thermodynamic functions (TEOS-10).

These use the full Gibbs free energy polynomial rather than the
optimized 48-term CT/SA polynomial, and take in-situ temperature
as input.

Transcribed from c_reference/gsw_oceanographic_toolbox.c (GSW-TEOS-10 V3.05).
"""

from __future__ import annotations

import jax.numpy as jnp

from ._constants import gsw_t0
from ._gibbs import gibbs
from ._temperature import t_from_CT


def rho_t_exact(SA, t, p):
    """In-situ density from Absolute Salinity and in-situ temperature.

    Parameters
    ----------
    SA : array-like
        Absolute Salinity [g/kg]
    t : array-like
        In-situ temperature (ITS-90) [deg C]
    p : array-like
        Sea pressure [dbar]

    Returns
    -------
    rho : jax array
        In-situ density [kg/m³]

    Transcribed from gsw_rho_t_exact (C line 8218).
    """
    return 1.0 / gibbs(0, 0, 1, SA, t, p)


def specvol_t_exact(SA, t, p):
    """Specific volume from Absolute Salinity and in-situ temperature.

    Parameters
    ----------
    SA : array-like
        Absolute Salinity [g/kg]
    t : array-like
        In-situ temperature (ITS-90) [deg C]
    p : array-like
        Sea pressure [dbar]

    Returns
    -------
    specvol : jax array
        Specific volume [m³/kg]

    Transcribed from gsw_specvol_t_exact (C line 10714).
    """
    return gibbs(0, 0, 1, SA, t, p)


def enthalpy_t_exact(SA, t, p):
    """Specific enthalpy from Absolute Salinity and in-situ temperature.

    Parameters
    ----------
    SA : array-like
        Absolute Salinity [g/kg]
    t : array-like
        In-situ temperature (ITS-90) [deg C]
    p : array-like
        Sea pressure [dbar]

    Returns
    -------
    enthalpy : jax array
        Specific enthalpy [J/kg]

    Transcribed from gsw_enthalpy_t_exact (C line 2482).
    """
    return gibbs(0, 0, 0, SA, t, p) - (t + gsw_t0) * gibbs(0, 1, 0, SA, t, p)


def sound_speed_t_exact(SA, t, p):
    """Speed of sound from Absolute Salinity and in-situ temperature.

    Parameters
    ----------
    SA : array-like
        Absolute Salinity [g/kg]
    t : array-like
        In-situ temperature (ITS-90) [deg C]
    p : array-like
        Sea pressure [dbar]

    Returns
    -------
    sound_speed : jax array
        Speed of sound [m/s]

    Transcribed from gsw_sound_speed_t_exact (C line 9877).
    """
    g_tt = gibbs(0, 2, 0, SA, t, p)
    g_tp = gibbs(0, 1, 1, SA, t, p)
    g_pp = gibbs(0, 0, 2, SA, t, p)
    v = gibbs(0, 0, 1, SA, t, p)
    return v * jnp.sqrt(g_tt / (g_tp * g_tp - g_tt * g_pp))


def adiabatic_lapse_rate_from_t(SA, t, p):
    """Adiabatic lapse rate from Absolute Salinity and in-situ temperature.

    Parameters
    ----------
    SA : array-like
        Absolute Salinity [g/kg]
    t : array-like
        In-situ temperature (ITS-90) [deg C]
    p : array-like
        Sea pressure [dbar]

    Returns
    -------
    adiabatic_lapse_rate : jax array
        Adiabatic lapse rate [K/Pa]

    Transcribed from gsw_adiabatic_lapse_rate_from_CT / C line 236.
    """
    return -gibbs(0, 1, 1, SA, t, p) / gibbs(0, 2, 0, SA, t, p)


def adiabatic_lapse_rate_from_CT(SA, CT, p):
    """Adiabatic lapse rate from Absolute Salinity and Conservative Temperature.

    Parameters
    ----------
    SA : array-like
        Absolute Salinity [g/kg]
    CT : array-like
        Conservative Temperature [deg C]
    p : array-like
        Sea pressure [dbar]

    Returns
    -------
    adiabatic_lapse_rate : jax array
        Adiabatic lapse rate [K/Pa]

    Transcribed from gsw_adiabatic_lapse_rate_from_ct (C line 228).
    """
    t = t_from_CT(SA, CT, p)
    return adiabatic_lapse_rate_from_t(SA, t, p)
