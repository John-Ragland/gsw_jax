"""Salinity conversion utilities and chemistry functions."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from ._constants import gsw_ups, gsw_atomic_weight, gsw_valence_factor


def SR_from_SP(SP: Array) -> Array:
    """Reference Salinity from Practical Salinity.

    Parameters
    ----------
    SP : Practical Salinity [PSU]

    Returns
    -------
    SR : Reference Salinity [g/kg]
    """
    return SP * gsw_ups


def SP_from_SR(SR: Array) -> Array:
    """Practical Salinity from Reference Salinity.

    Parameters
    ----------
    SR : Reference Salinity [g/kg]

    Returns
    -------
    SP : Practical Salinity [PSU]
    """
    return SR / gsw_ups


def molality_from_SA(SA: Array) -> Array:
    """Molality of seawater from Absolute Salinity.

    Parameters
    ----------
    SA : Absolute Salinity [g/kg]

    Returns
    -------
    molality : molality of seawater [mol/kg]
    """
    return SA / ((1000.0 - SA) * gsw_atomic_weight)


def ionic_strength_from_SA(SA: Array) -> Array:
    """Ionic strength of seawater from Absolute Salinity.

    Parameters
    ----------
    SA : Absolute Salinity [g/kg]

    Returns
    -------
    ionic_strength : ionic strength of seawater [mol/kg]
    """
    return 0.5 * gsw_valence_factor * molality_from_SA(SA)
