"""Entropy and related inverse functions (TEOS-10).

Transcribed from gsw_entropy_from_pt, gsw_entropy_from_t,
gsw_pt_from_entropy, gsw_ct_from_entropy in
c_reference/gsw_oceanographic_toolbox.c (GSW-TEOS-10 V3.05).
"""

from __future__ import annotations

import jax.numpy as jnp

from ._constants import gsw_cp0, gsw_t0, gsw_sso
from ._gibbs import gibbs, gibbs_pt0_pt0
from ._temperature import CT_from_pt, pt_from_CT, t_from_CT


def entropy_from_pt(SA, pt):
    """Specific entropy from potential temperature.

    Parameters
    ----------
    SA : array-like
        Absolute Salinity [g/kg]
    pt : array-like
        Potential temperature [deg C] with reference pressure of 0 dbar

    Returns
    -------
    entropy : jax array
        Specific entropy [J/(kg K)]

    Transcribed from gsw_entropy_from_pt (C line 2565).
    """
    return -gibbs(0, 1, 0, SA, pt, 0.0)


def entropy_from_CT(SA, CT):
    """Specific entropy from Conservative Temperature.

    Parameters
    ----------
    SA : array-like
        Absolute Salinity [g/kg]
    CT : array-like
        Conservative Temperature [deg C]

    Returns
    -------
    entropy : jax array
        Specific entropy [J/(kg K)]
    """
    return entropy_from_pt(SA, pt_from_CT(SA, CT))


def entropy_from_t(SA, t, p):
    """Specific entropy from in-situ temperature.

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
    entropy : jax array
        Specific entropy [J/(kg K)]

    Transcribed from gsw_entropy_from_t (C line 2586).
    """
    return -gibbs(0, 1, 0, SA, t, p)


def pot_enthalpy_from_pt(SA, pt):
    """Potential enthalpy from potential temperature.

    Parameters
    ----------
    SA : array-like
        Absolute Salinity [g/kg]
    pt : array-like
        Potential temperature [deg C] with reference pressure of 0 dbar

    Returns
    -------
    pot_enthalpy : jax array
        Potential enthalpy [J/kg]
    """
    return CT_from_pt(SA, pt) * gsw_cp0


def pt_from_entropy(SA, entropy):
    """Potential temperature from specific entropy.

    Parameters
    ----------
    SA : array-like
        Absolute Salinity [g/kg]
    entropy : array-like
        Specific entropy [J/(kg K)]

    Returns
    -------
    pt : jax array
        Potential temperature [deg C] with reference pressure of 0 dbar

    Transcribed from gsw_pt_from_entropy (C lines 7380-7415).
    """
    part1 = 1.0 - SA / gsw_sso
    part2 = 1.0 - 0.05 * part1
    ent_sa = (gsw_cp0 / gsw_t0) * part1 * (1.0 - 1.01 * part1)
    c = (entropy - ent_sa) * (part2 / gsw_cp0)
    pt = gsw_t0 * (jnp.exp(c) - 1.0)
    dentropy_dt = gsw_cp0 / ((gsw_t0 + pt) * part2)

    # 2 Newton-Raphson iterations (unrolled — safe for JAX tracing)
    for _ in range(2):
        pt_old = pt
        dentropy = entropy_from_pt(SA, pt_old) - entropy
        pt = pt_old - dentropy / dentropy_dt
        ptm = 0.5 * (pt + pt_old)
        dentropy_dt = -gibbs_pt0_pt0(SA, ptm)
        pt = pt_old - dentropy / dentropy_dt

    return pt


def CT_from_entropy(SA, entropy):
    """Conservative Temperature from specific entropy.

    Parameters
    ----------
    SA : array-like
        Absolute Salinity [g/kg]
    entropy : array-like
        Specific entropy [J/(kg K)]

    Returns
    -------
    CT : jax array
        Conservative Temperature [deg C]

    Transcribed from gsw_ct_from_entropy (C line 1425).
    """
    return CT_from_pt(SA, pt_from_entropy(SA, entropy))


def t_from_entropy(SA, entropy, p):
    """In-situ temperature from specific entropy.

    Parameters
    ----------
    SA : array-like
        Absolute Salinity [g/kg]
    entropy : array-like
        Specific entropy [J/(kg K)]
    p : array-like
        Sea pressure [dbar]

    Returns
    -------
    t : jax array
        In-situ temperature (ITS-90) [deg C]
    """
    # Initial guess: convert from potential temperature space to in-situ
    pt0 = pt_from_entropy(SA, entropy)
    t = t_from_CT(SA, CT_from_pt(SA, pt0), p)

    # 2 Newton-Raphson iterations — derivative of entropy_from_t w.r.t. t
    # is d(-gibbs(0,1,0))/dt = -gibbs(0,2,0)
    for _ in range(2):
        t_old = t
        dentropy = entropy_from_t(SA, t_old, p) - entropy
        dentropy_dt = -gibbs(0, 2, 0, SA, t_old, p)
        t = t_old - dentropy / dentropy_dt
        tm = 0.5 * (t + t_old)
        dentropy_dt = -gibbs(0, 2, 0, SA, tm, p)
        t = t_old - dentropy / dentropy_dt

    return t
