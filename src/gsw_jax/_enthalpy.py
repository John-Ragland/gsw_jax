"""Enthalpy and internal energy functions."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from ._constants import (
    gsw_cp0, gsw_p0, db2pa, gsw_sfac, offset,
    h001, h002, h003, h004, h005, h006, h007,
    h011, h012, h013, h014, h015,
    h021, h022, h023, h024,
    h031, h032, h033,
    h041, h042, h043,
    h051, h052,
    h061,
    h101, h102, h103, h104, h105,
    h111, h112, h113, h114,
    h121, h122, h123,
    h131, h132, h133,
    h141, h142,
    h151,
    h201, h202, h203, h204,
    h211, h212, h213,
    h221, h222, h223,
    h231, h232,
    h241,
    h301, h302, h303,
    h311, h312, h313,
    h321, h322,
    h331,
    h401, h402, h403,
    h411, h412,
    h421,
    h501, h502,
    h511,
    h601,
)
from ._specvol import specvol


def dynamic_enthalpy(SA: Array, CT: Array, p: Array) -> Array:
    """Dynamic enthalpy of seawater.

    Parameters
    ----------
    SA : Absolute Salinity [g/kg]
    CT : Conservative Temperature [°C]
    p  : sea pressure [dbar]

    Returns
    -------
    dynamic_enthalpy [J/kg]
    """
    xs = jnp.sqrt(gsw_sfac * SA + offset)
    ys = CT * 0.025
    z = p * 1e-4

    part = z * (
        h001 + xs * (h101 + xs * (h201 + xs * (h301 + xs * (h401 + xs * (h501 + h601 * xs)))))
        + ys * (
            h011 + xs * (h111 + xs * (h211 + xs * (h311 + xs * (h411 + h511 * xs))))
            + ys * (
                h021 + xs * (h121 + xs * (h221 + xs * (h321 + h421 * xs)))
                + ys * (
                    h031 + xs * (h131 + xs * (h231 + h331 * xs))
                    + ys * (h041 + xs * (h141 + h241 * xs) + ys * (h051 + h151 * xs + h061 * ys))
                )
            )
        )
        + z * (
            h002 + xs * (h102 + xs * (h202 + xs * (h302 + xs * (h402 + h502 * xs))))
            + ys * (
                h012 + xs * (h112 + xs * (h212 + xs * (h312 + h412 * xs)))
                + ys * (
                    h022 + xs * (h122 + xs * (h222 + h322 * xs))
                    + ys * (h032 + xs * (h132 + h232 * xs) + ys * (h042 + h142 * xs + h052 * ys))
                )
            )
            + z * (
                h003 + xs * (h103 + xs * (h203 + xs * (h303 + h403 * xs)))
                + ys * (
                    h013 + xs * (h113 + xs * (h213 + h313 * xs))
                    + ys * (h023 + xs * (h123 + h223 * xs) + ys * (h033 + h133 * xs + h043 * ys))
                )
                + z * (
                    h004 + xs * (h104 + h204 * xs)
                    + ys * (h014 + h114 * xs + h024 * ys)
                    + z * (h005 + h105 * xs + h015 * ys + z * (h006 + h007 * z))
                )
            )
        )
    )
    return part * db2pa * 1e4


def enthalpy(SA: Array, CT: Array, p: Array) -> Array:
    """Specific enthalpy of seawater.

    Parameters
    ----------
    SA : Absolute Salinity [g/kg]
    CT : Conservative Temperature [°C]
    p  : sea pressure [dbar]

    Returns
    -------
    enthalpy [J/kg]
    """
    return gsw_cp0 * CT + dynamic_enthalpy(SA, CT, p)


def internal_energy(SA: Array, CT: Array, p: Array) -> Array:
    """Specific internal energy of seawater.

    Parameters
    ----------
    SA : Absolute Salinity [g/kg]
    CT : Conservative Temperature [°C]
    p  : sea pressure [dbar]

    Returns
    -------
    internal_energy [J/kg]
    """
    return enthalpy(SA, CT, p) - (gsw_p0 + db2pa * p) * specvol(SA, CT, p)
