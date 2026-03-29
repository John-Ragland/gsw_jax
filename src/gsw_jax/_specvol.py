"""Specific volume, density, and related functions.

All functions use the 48-term rational-polynomial approximation from
Roquet et al. (2015) expressed in terms of the transformed coordinates:
    xs = sqrt(gsw_sfac * SA + offset)
    ys = CT * 0.025
    z  = p * 1e-4
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from ._constants import (
    a000, a001, a002, a003, a004,
    a010, a011, a012, a013,
    a020, a021, a022,
    a030, a031, a032,
    a040, a041, a050,
    a100, a101, a102, a103,
    a110, a111, a112,
    a120, a121, a122,
    a130, a131,
    a140,
    a200, a201, a202,
    a210, a211, a212,
    a220, a221,
    a230,
    a300, a301, a302,
    a310, a311,
    a320,
    a400, a401,
    a410,
    a500,
    b000, b001, b002, b003, b004,
    b010, b011, b012, b013,
    b020, b021, b022,
    b030, b031, b032,
    b040, b041, b050,
    b100, b101, b102, b103,
    b110, b111, b112,
    b120, b121, b122,
    b130, b131,
    b140,
    b200, b201, b202,
    b210, b211, b212,
    b220, b221,
    b230,
    b300, b301, b302,
    b310, b311,
    b320,
    b400, b401,
    b410,
    b500,
    c000, c001, c002, c003, c004, c005,
    c010, c011, c012, c013,
    c020, c021, c022,
    c030, c031,
    c040, c041, c050,
    c100, c101, c102, c103,
    c110, c111, c112,
    c120, c121,
    c130, c131,
    c140,
    c200, c201, c202,
    c210, c211,
    c220, c221,
    c230,
    c300, c301,
    c310, c311,
    c320,
    c400, c401,
    c410,
    c500,
    v000, v001, v002, v003, v004, v005, v006,
    v010, v011, v012, v013, v014,
    v020, v021, v022, v023,
    v030, v031, v032,
    v040, v041, v042,
    v050, v051,
    v060,
    v100, v101, v102, v103, v104,
    v110, v111, v112, v113,
    v120, v121, v122,
    v130, v131, v132,
    v140, v141,
    v150,
    v200, v201, v202, v203,
    v210, v211, v212,
    v220, v221, v222,
    v230, v231,
    v240,
    v300, v301, v302,
    v310, v311, v312,
    v320, v321,
    v330,
    v400, v401, v402,
    v410, v411,
    v420,
    v500, v501,
    v510,
    v600,
    gsw_sfac, offset, db2pa,
)


def _specvol_poly(xs: Array, ys: Array, z: Array) -> Array:
    """Core specific volume polynomial in transformed coordinates."""
    return (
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
        + z * (
            v001 + xs * (v011 + xs * (v021 + xs * (v031 + xs * (v041 + v051 * xs))))
            + ys * (
                v101 + xs * (v111 + xs * (v121 + xs * (v131 + v141 * xs)))
                + ys * (
                    v201 + xs * (v211 + xs * (v221 + v231 * xs))
                    + ys * (v301 + xs * (v311 + v321 * xs) + ys * (v401 + v411 * xs + v501 * ys))
                )
            )
            + z * (
                v002 + xs * (v012 + xs * (v022 + xs * (v032 + v042 * xs)))
                + ys * (
                    v102 + xs * (v112 + xs * (v122 + v132 * xs))
                    + ys * (v202 + xs * (v212 + v222 * xs) + ys * (v302 + v312 * xs + v402 * ys))
                )
                + z * (
                    v003 + xs * (v013 + v023 * xs)
                    + ys * (v103 + v113 * xs + v203 * ys)
                    + z * (v004 + v014 * xs + v104 * ys + z * (v005 + v006 * z))
                )
            )
        )
    )


def _v_ct_part(xs: Array, ys: Array, z: Array) -> Array:
    """CT-derivative part of specvol (used in alpha)."""
    return (
        a000
        + xs * (a100 + xs * (a200 + xs * (a300 + xs * (a400 + a500 * xs))))
        + ys * (
            a010 + xs * (a110 + xs * (a210 + xs * (a310 + a410 * xs)))
            + ys * (
                a020 + xs * (a120 + xs * (a220 + a320 * xs))
                + ys * (a030 + xs * (a130 + a230 * xs) + ys * (a040 + a140 * xs + a050 * ys))
            )
        )
        + z * (
            a001 + xs * (a101 + xs * (a201 + xs * (a301 + a401 * xs)))
            + ys * (
                a011 + xs * (a111 + xs * (a211 + a311 * xs))
                + ys * (a021 + xs * (a121 + a221 * xs) + ys * (a031 + a131 * xs + a041 * ys))
            )
            + z * (
                a002 + xs * (a102 + xs * (a202 + a302 * xs))
                + ys * (a012 + xs * (a112 + a212 * xs) + ys * (a022 + a122 * xs + a032 * ys))
                + z * (a003 + a103 * xs + a013 * ys + a004 * z)
            )
        )
    )


def _v_sa_part(xs: Array, ys: Array, z: Array) -> Array:
    """SA-derivative part of specvol (used in beta and alpha_on_beta)."""
    return (
        b000
        + xs * (b100 + xs * (b200 + xs * (b300 + xs * (b400 + b500 * xs))))
        + ys * (
            b010 + xs * (b110 + xs * (b210 + xs * (b310 + b410 * xs)))
            + ys * (
                b020 + xs * (b120 + xs * (b220 + b320 * xs))
                + ys * (b030 + xs * (b130 + b230 * xs) + ys * (b040 + b140 * xs + b050 * ys))
            )
        )
        + z * (
            b001 + xs * (b101 + xs * (b201 + xs * (b301 + b401 * xs)))
            + ys * (
                b011 + xs * (b111 + xs * (b211 + b311 * xs))
                + ys * (b021 + xs * (b121 + b221 * xs) + ys * (b031 + b131 * xs + b041 * ys))
            )
            + z * (
                b002 + xs * (b102 + xs * (b202 + b302 * xs))
                + ys * (b012 + xs * (b112 + b212 * xs) + ys * (b022 + b122 * xs + b032 * ys))
                + z * (b003 + b103 * xs + b013 * ys + b004 * z)
            )
        )
    )


def _v_p_part(xs: Array, ys: Array, z: Array) -> Array:
    """Pressure-derivative part of specvol (used in sound_speed and kappa)."""
    return (
        c000
        + xs * (c100 + xs * (c200 + xs * (c300 + xs * (c400 + c500 * xs))))
        + ys * (
            c010 + xs * (c110 + xs * (c210 + xs * (c310 + c410 * xs)))
            + ys * (
                c020 + xs * (c120 + xs * (c220 + c320 * xs))
                + ys * (c030 + xs * (c130 + c230 * xs) + ys * (c040 + c140 * xs + c050 * ys))
            )
        )
        + z * (
            c001 + xs * (c101 + xs * (c201 + xs * (c301 + c401 * xs)))
            + ys * (
                c011 + xs * (c111 + xs * (c211 + c311 * xs))
                + ys * (c021 + xs * (c121 + c221 * xs) + ys * (c031 + c131 * xs + c041 * ys))
            )
            + z * (
                c002 + xs * (c102 + c202 * xs)
                + ys * (c012 + c112 * xs + c022 * ys)
                + z * (c003 + c103 * xs + c013 * ys + z * (c004 + c005 * z))
            )
        )
    )


def specvol(SA: Array, CT: Array, p: Array) -> Array:
    """Specific volume of seawater (48-term polynomial).

    Parameters
    ----------
    SA : Absolute Salinity [g/kg]
    CT : Conservative Temperature [°C]
    p  : sea pressure [dbar]

    Returns
    -------
    specvol : specific volume [m³/kg]
    """
    xs = jnp.sqrt(gsw_sfac * SA + offset)
    ys = CT * 0.025
    z = p * 1e-4
    return _specvol_poly(xs, ys, z)


def rho(SA: Array, CT: Array, p: Array) -> Array:
    """In-situ density of seawater.

    Parameters
    ----------
    SA : Absolute Salinity [g/kg]
    CT : Conservative Temperature [°C]
    p  : sea pressure [dbar]

    Returns
    -------
    rho : in-situ density [kg/m³]
    """
    return 1.0 / specvol(SA, CT, p)


def alpha(SA: Array, CT: Array, p: Array) -> Array:
    """Thermal expansion coefficient with respect to Conservative Temperature.

    Parameters
    ----------
    SA : Absolute Salinity [g/kg]
    CT : Conservative Temperature [°C]
    p  : sea pressure [dbar]

    Returns
    -------
    alpha : thermal expansion coefficient [1/K]
    """
    xs = jnp.sqrt(gsw_sfac * SA + offset)
    ys = CT * 0.025
    z = p * 1e-4
    return 0.025 * _v_ct_part(xs, ys, z) / _specvol_poly(xs, ys, z)


def beta(SA: Array, CT: Array, p: Array) -> Array:
    """Saline contraction coefficient at constant Conservative Temperature.

    Parameters
    ----------
    SA : Absolute Salinity [g/kg]
    CT : Conservative Temperature [°C]
    p  : sea pressure [dbar]

    Returns
    -------
    beta : saline contraction coefficient [kg/g]
    """
    xs = jnp.sqrt(gsw_sfac * SA + offset)
    ys = CT * 0.025
    z = p * 1e-4
    return -_v_sa_part(xs, ys, z) * 0.5 * gsw_sfac / (_specvol_poly(xs, ys, z) * xs)


def alpha_on_beta(SA: Array, CT: Array, p: Array) -> Array:
    """Thermal expansion coefficient divided by saline contraction coefficient.

    Parameters
    ----------
    SA : Absolute Salinity [g/kg]
    CT : Conservative Temperature [°C]
    p  : sea pressure [dbar]

    Returns
    -------
    alpha_on_beta [kg/g/K]
    """
    xs = jnp.sqrt(gsw_sfac * SA + offset)
    ys = CT * 0.025
    z = p * 1e-4
    v_ct = _v_ct_part(xs, ys, z)
    v_sa = _v_sa_part(xs, ys, z)
    return -(v_ct * xs) / (20.0 * gsw_sfac * v_sa)


def sound_speed(SA: Array, CT: Array, p: Array) -> Array:
    """Speed of sound in seawater.

    Parameters
    ----------
    SA : Absolute Salinity [g/kg]
    CT : Conservative Temperature [°C]
    p  : sea pressure [dbar]

    Returns
    -------
    sound_speed : sound speed [m/s]
    """
    xs = jnp.sqrt(gsw_sfac * SA + offset)
    ys = CT * 0.025
    z = p * 1e-4
    v = _specvol_poly(xs, ys, z)
    v_p = _v_p_part(xs, ys, z)
    return 1.0e4 * jnp.sqrt(-v * v / v_p)


def kappa(SA: Array, CT: Array, p: Array) -> Array:
    """Isentropic compressibility of seawater.

    Parameters
    ----------
    SA : Absolute Salinity [g/kg]
    CT : Conservative Temperature [°C]
    p  : sea pressure [dbar]

    Returns
    -------
    kappa : isentropic compressibility [1/Pa]
    """
    xs = jnp.sqrt(gsw_sfac * SA + offset)
    ys = CT * 0.025
    z = p * 1e-4
    v = _specvol_poly(xs, ys, z)
    v_p = _v_p_part(xs, ys, z)
    return -1e-8 * v_p / v


def _specvol_sso_0(p: Array) -> Array:
    """Specific volume at Standard Ocean Salinity and CT=0, as function of p only."""
    z = p * 1e-4
    return (
        9.726613854843870e-04
        + z * (
            -4.505913211160929e-05
            + z * (
                7.130728965927127e-06
                + z * (
                    -6.657179479768312e-07
                    + z * (-2.994054447232880e-08 + z * (v005 + v006 * z))
                )
            )
        )
    )


def cabbeling(SA: Array, CT: Array, p: Array) -> Array:
    """Cabbeling coefficient of seawater in CT and SA space.

    Parameters
    ----------
    SA : Absolute Salinity [g/kg]
    CT : Conservative Temperature [°C]
    p  : sea pressure [dbar]

    Returns
    -------
    cabbeling : cabbeling coefficient [(°C)^-2]

    Transcribed from gsw_cabbeling (C line 728).
    """
    def _scalar(sa, ct, p_):
        v_sa, v_ct = jax.grad(specvol, argnums=(0, 1))(sa, ct, p_)
        rho_ = 1.0 / specvol(sa, ct, p_)
        v_sa_sa = jax.grad(lambda sa_: jax.grad(specvol, argnums=0)(sa_, ct, p_))(sa)
        v_sa_ct = jax.grad(lambda ct_: jax.grad(specvol, argnums=0)(sa, ct_, p_))(ct)
        v_ct_ct = jax.grad(lambda ct_: jax.grad(specvol, argnums=1)(sa, ct_, p_))(ct)
        alpha_ct_ = rho_ * (v_ct_ct - rho_ * v_ct * v_ct)
        alpha_sa_ = rho_ * (v_sa_ct - rho_ * v_sa * v_ct)
        beta_sa_ = -rho_ * (v_sa_sa - rho_ * v_sa * v_sa)
        aob = alpha_on_beta(sa, ct, p_)
        return alpha_ct_ + aob * (2.0 * alpha_sa_ - aob * beta_sa_)

    return jnp.vectorize(_scalar)(SA, CT, p)


def thermobaric(SA: Array, CT: Array, p: Array) -> Array:
    """Thermobaric coefficient of seawater in CT and SA space.

    Parameters
    ----------
    SA : Absolute Salinity [g/kg]
    CT : Conservative Temperature [°C]
    p  : sea pressure [dbar]

    Returns
    -------
    thermobaric : thermobaric coefficient [(°C dbar)^-1]

    Transcribed from gsw_thermobaric (C line 11321).
    """
    def _scalar(sa, ct, p_):
        v_sa, v_ct = jax.grad(specvol, argnums=(0, 1))(sa, ct, p_)
        v_sa_p = jax.grad(lambda p__: jax.grad(specvol, argnums=0)(sa, ct, p__))(p_)
        v_ct_p = jax.grad(lambda p__: jax.grad(specvol, argnums=1)(sa, ct, p__))(p_)
        rho_ = 1.0 / specvol(sa, ct, p_)
        # v_sa_p and v_ct_p computed w.r.t. p in dbar; divide by db2pa to get per Pa
        return rho_ * (v_ct_p - (v_ct / v_sa) * v_sa_p) / db2pa

    return jnp.vectorize(_scalar)(SA, CT, p)


def specvol_anom_standard(SA: Array, CT: Array, p: Array) -> Array:
    """Specific volume anomaly relative to Standard Ocean (SSO, CT=0).

    Parameters
    ----------
    SA : Absolute Salinity [g/kg]
    CT : Conservative Temperature [°C]
    p  : sea pressure [dbar]

    Returns
    -------
    specvol_anom_standard [m³/kg]
    """
    return specvol(SA, CT, p) - _specvol_sso_0(p)
