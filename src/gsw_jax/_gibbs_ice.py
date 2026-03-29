"""Ice Gibbs free energy function (TEOS-10).

Transcribed from gsw_gibbs_ice in
c_reference/gsw_oceanographic_toolbox.c (GSW-TEOS-10 V3.05).
Coefficients from GSW_GIBBS_ICE_COEFFICIENTS in c_reference/gsw_internal_const.h.
"""

from __future__ import annotations

import jax.numpy as jnp

# ---------------------------------------------------------------------------
# Ice Gibbs coefficients (complex constants, from GSW_GIBBS_ICE_COEFFICIENTS)
# ---------------------------------------------------------------------------
_t1 = 3.68017112855051e-2 + 5.10878114959572e-2j
_t2 = 3.37315741065416e-1 + 3.35449415919309e-1j
_r1 = 4.47050716285388e1 + 6.56876847463481e1j
_r20 = -7.25974574329220e1 - 7.81008427112870e1j
_r21 = -5.57107698030123e-5 + 4.64578634580806e-5j
_r22 = 2.34801409215913e-11 - 2.85651142904972e-11j

# Triple-point constants
_rec_pt = 1.634903221903779e-3   # 1/Pt, Pt = 611.657 Pa
_tt = 273.16                     # Triple-point temperature [K]
_rec_tt = 3.660858105139845e-3   # 1/tt

# Polynomial coefficients for g(p)
_g00 = -6.32020233335886e5
_g01 = 6.55022213658955e-1
_g02 = -1.89369929326131e-8
_g03 = 3.3974612327105304e-15
_g04 = -5.564648690589909e-22

# Entropy constant (inside gibbs_ice body in C)
_s0 = -3.32733756492168e3

# Celsius zero-point [K]
_gsw_t0 = 273.15
# dbar to Pa
_db2pa = 1.0e4


def gibbs_ice(nt: int, np_: int, t, p):
    """Ice Gibbs free energy or one of its derivatives.

    Parameters
    ----------
    nt : int
        Order of temperature derivative (0, 1, or 2)
    np_ : int
        Order of pressure derivative (0 or 1)
    t : array-like
        In-situ temperature (ITS-90) [deg C]
    p : array-like
        Sea pressure [dbar]

    Returns
    -------
    g : jax array
        Value of the requested Gibbs function or derivative.

    Units
    -----
    (0,0) -> J/kg
    (1,0) -> J/(kg K)
    (0,1) -> m³/kg
    (1,1) -> m³/(kg K)
    (2,0) -> J/(kg K²)

    Transcribed from gsw_gibbs_ice (C lines 4882-4976).
    """
    t = jnp.asarray(t, dtype=float)
    p = jnp.asarray(p, dtype=float)

    tau = (t + _gsw_t0) * _rec_tt   # dimensionless temperature
    dzi = _db2pa * p * _rec_pt       # dimensionless pressure

    if nt == 0 and np_ == 0:
        tau_t1 = tau / _t1
        sqtau_t1 = tau_t1 * tau_t1
        tau_t2 = tau / _t2
        sqtau_t2 = tau_t2 * tau_t2

        g0 = _g00 + dzi * (_g01 + dzi * (_g02 + dzi * (_g03 + _g04 * dzi)))
        r2 = _r20 + dzi * (_r21 + _r22 * dzi)

        g = (
            _r1 * (
                tau * jnp.log((1.0 + tau_t1) / (1.0 - tau_t1))
                + _t1 * (jnp.log(1.0 - sqtau_t1) - sqtau_t1)
            )
            + r2 * (
                tau * jnp.log((1.0 + tau_t2) / (1.0 - tau_t2))
                + _t2 * (jnp.log(1.0 - sqtau_t2) - sqtau_t2)
            )
        )

        return g0 - _tt * (_s0 * tau - jnp.real(g))

    elif nt == 1 and np_ == 0:
        tau_t1 = tau / _t1
        tau_t2 = tau / _t2
        r2 = _r20 + dzi * (_r21 + _r22 * dzi)

        g = (
            _r1 * (jnp.log((1.0 + tau_t1) / (1.0 - tau_t1)) - 2.0 * tau_t1)
            + r2 * (jnp.log((1.0 + tau_t2) / (1.0 - tau_t2)) - 2.0 * tau_t2)
        )

        return -_s0 + jnp.real(g)

    elif nt == 0 and np_ == 1:
        tau_t2 = tau / _t2
        sqtau_t2 = tau_t2 * tau_t2

        g0p = _rec_pt * (_g01 + dzi * (2.0 * _g02 + dzi * (3.0 * _g03 + 4.0 * _g04 * dzi)))
        r2p = _rec_pt * (_r21 + 2.0 * _r22 * dzi)

        g = r2p * (
            tau * jnp.log((1.0 + tau_t2) / (1.0 - tau_t2))
            + _t2 * (jnp.log(1.0 - sqtau_t2) - sqtau_t2)
        )

        return g0p + _tt * jnp.real(g)

    elif nt == 1 and np_ == 1:
        tau_t2 = tau / _t2
        r2p = _rec_pt * (_r21 + 2.0 * _r22 * dzi)

        g = r2p * (jnp.log((1.0 + tau_t2) / (1.0 - tau_t2)) - 2.0 * tau_t2)

        return jnp.real(g)

    elif nt == 2 and np_ == 0:
        r2 = _r20 + dzi * (_r21 + _r22 * dzi)

        g = (
            _r1 * (1.0 / (_t1 - tau) + 1.0 / (_t1 + tau) - 2.0 / _t1)
            + r2 * (1.0 / (_t2 - tau) + 1.0 / (_t2 + tau) - 2.0 / _t2)
        )

        return _rec_tt * jnp.real(g)

    else:
        raise ValueError(f"gibbs_ice: unsupported (nt={nt}, np_={np_})")
