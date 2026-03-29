"""Freezing temperature functions (TEOS-10).

Polynomial approximations (CT_freezing_poly, t_freezing_poly) and exact
Gibbs-ice Newton-Raphson solutions (CT_freezing, t_freezing).

Transcribed from gsw_ct_freezing_poly, gsw_t_freezing_poly and
gsw_t_freezing in c_reference/gsw_oceanographic_toolbox.c (GSW-TEOS-10 V3.05).
Coefficients from GSW_FREEZING_POLY_COEFFICIENTS in
c_reference/gsw_internal_const.h.
"""

from __future__ import annotations

import jax.numpy as jnp

from ._constants import gsw_sfac, gsw_sso
from ._gibbs import gibbs
from ._gibbs_ice import gibbs_ice
from ._temperature import CT_from_t, t_from_CT

# ---------------------------------------------------------------------------
# Freezing polynomial coefficients (from gsw_internal_const.h)
# ---------------------------------------------------------------------------
_c0  =  0.017947064327968736
_c1  = -6.076099099929818
_c2  =  4.883198653547851
_c3  = -11.88081601230542
_c4  =  13.34658511480257
_c5  = -8.722761043208607
_c6  =  2.082038908808201
_c7  = -7.389420998107497
_c8  = -2.110913185058476
_c9  =  0.2295491578006229
_c10 = -0.9891538123307282
_c11 = -0.08987150128406496
_c12 =  0.3831132432071728
_c13 =  1.054318231187074
_c14 =  1.065556599652796
_c15 = -0.7997496801694032
_c16 =  0.3850133554097069
_c17 = -2.078616693017569
_c18 =  0.8756340772729538
_c19 = -2.079022768390933
_c20 =  1.596435439942262
_c21 =  0.1338002171109174
_c22 =  1.242891021876471
_a   =  0.014289763856964   # = 0.502500117621 / gsw_sso
_b   =  0.057000649899720


def CT_freezing_poly(SA, p, saturation_fraction):
    """Conservative Temperature of seawater at its freezing point (polynomial).

    Parameters
    ----------
    SA : array-like
        Absolute Salinity [g/kg]
    p : array-like
        Sea pressure [dbar]
    saturation_fraction : float or array-like
        Saturation fraction of dissolved air in seawater (0-1)

    Returns
    -------
    CT_freezing : jax array
        Conservative Temperature at freezing point [deg C]

    Transcribed from gsw_ct_freezing_poly (C lines 1253-1345).
    """
    sa_r = SA * 1.0e-2
    x = jnp.sqrt(sa_r)
    p_r = p * 1.0e-4

    ct_freeze = (
        _c0
        + sa_r * (_c1 + x * (_c2 + x * (_c3 + x * (_c4 + x * (_c5 + _c6 * x)))))
        + p_r * (_c7 + p_r * (_c8 + _c9 * p_r))
        + sa_r * p_r * (
            _c10
            + p_r * (_c12 + p_r * (_c15 + _c21 * sa_r))
            + sa_r * (_c13 + _c17 * p_r + _c19 * sa_r)
            + x * (_c11 + p_r * (_c14 + _c18 * p_r) + sa_r * (_c16 + _c20 * p_r + _c22 * sa_r))
        )
    )

    # Adjust for dissolved air
    ct_freeze = ct_freeze - saturation_fraction * 1e-3 * (2.4 - _a * SA) * (
        1.0 + _b * (1.0 - SA / gsw_sso)
    )

    return ct_freeze


def t_freezing_poly(SA, p, saturation_fraction):
    """In-situ temperature of seawater at its freezing point (polynomial).

    Parameters
    ----------
    SA : array-like
        Absolute Salinity [g/kg]
    p : array-like
        Sea pressure [dbar]
    saturation_fraction : float or array-like
        Saturation fraction of dissolved air in seawater (0-1)

    Returns
    -------
    t_freezing : jax array
        In-situ temperature at freezing point [deg C]

    Transcribed from gsw_t_freezing_poly (C line 11252).
    """
    ctf = CT_freezing_poly(SA, p, saturation_fraction)
    return t_from_CT(SA, ctf, p)


# ---------------------------------------------------------------------------
# Chemical potential helpers (used in exact freezing Newton-Raphson)
# ---------------------------------------------------------------------------

def _chem_potential_water_t_exact(SA, t, p):
    """Chemical potential of water in seawater [J/g].

    μ_W = 1e-3 * (g - SA * g_SA)  where g_SA = gibbs(1,0,0).

    Transcribed from gsw_chem_potential_water_t_exact (C line 788).
    """
    return 1.0e-3 * (gibbs(0, 0, 0, SA, t, p) - SA * gibbs(1, 0, 0, SA, t, p))


def _t_deriv_chem_potential_water_t_exact(SA, t, p):
    """Temperature derivative of chemical potential of water [J/(g K)].

    d(μ_W)/dt = 1e-3 * (g_t - SA * g_SA_t)

    Transcribed from gsw_t_deriv_chem_potential_water_t_exact (C line 10999).
    """
    return 1.0e-3 * (gibbs(0, 1, 0, SA, t, p) - SA * gibbs(1, 1, 0, SA, t, p))


def t_freezing(SA, p, saturation_fraction):
    """In-situ temperature of seawater at its freezing point (exact).

    Uses the equality of chemical potentials of water in seawater and in ice,
    solved by Newton-Raphson iteration starting from the polynomial estimate.

    Parameters
    ----------
    SA : array-like
        Absolute Salinity [g/kg]
    p : array-like
        Sea pressure [dbar]
    saturation_fraction : float or array-like
        Saturation fraction of dissolved air in seawater (0-1)

    Returns
    -------
    t_freezing : jax array
        In-situ temperature at freezing point (ITS-90) [deg C]

    Transcribed from gsw_t_freezing (C lines 11076-11124).
    """
    SA = jnp.asarray(SA, dtype=float)
    p = jnp.asarray(p, dtype=float)

    # Initial guess from polynomial (air-free)
    tf = t_freezing_poly(SA, p, 0.0)
    # Adjust for dissolved air
    air_correction = saturation_fraction * 1.0e-3 * (2.4 - SA / (2.0 * gsw_sso))
    tf = tf - air_correction

    # Initial derivative df/dt
    df_dt = (1.0e3 * _t_deriv_chem_potential_water_t_exact(SA, tf, p)
             - gibbs_ice(1, 0, tf, p))

    # First Newton-Raphson step with midpoint derivative refinement
    tf_old = tf
    f = (1.0e3 * _chem_potential_water_t_exact(SA, tf_old, p)
         - gibbs_ice(0, 0, tf_old, p))
    tf = tf_old - f / df_dt
    tfm = 0.5 * (tf + tf_old)
    df_dt = (1.0e3 * _t_deriv_chem_potential_water_t_exact(SA, tfm, p)
             - gibbs_ice(1, 0, tfm, p))
    tf = tf_old - f / df_dt

    # Second Newton-Raphson step
    tf_old = tf
    f = (1.0e3 * _chem_potential_water_t_exact(SA, tf_old, p)
         - gibbs_ice(0, 0, tf_old, p))
    tf = tf_old - f / df_dt

    # Final saturation correction
    return tf - air_correction


def CT_freezing(SA, p, saturation_fraction):
    """Conservative Temperature of seawater at its freezing point (exact).

    Parameters
    ----------
    SA : array-like
        Absolute Salinity [g/kg]
    p : array-like
        Sea pressure [dbar]
    saturation_fraction : float or array-like
        Saturation fraction of dissolved air in seawater (0-1)

    Returns
    -------
    CT_freezing : jax array
        Conservative Temperature at freezing point [deg C]

    Transcribed from gsw_ct_freezing (C lines 1104-1110).
    """
    tf = t_freezing(SA, p, saturation_fraction)
    return CT_from_t(SA, tf, p)
