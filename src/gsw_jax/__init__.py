"""Copyright (c) 2026 John Ragland. All rights reserved.

gsw_jax: A fully python, fully jax implementation of TEOS-10 Gibbs Seawater Routines
"""

from __future__ import annotations

from ._version import version as __version__
from ._specvol import (
    specvol,
    rho,
    alpha,
    beta,
    alpha_on_beta,
    sound_speed,
    kappa,
    specvol_anom_standard,
)
from ._sigma import sigma0, sigma1, sigma2, sigma3, sigma4
from ._enthalpy import dynamic_enthalpy, enthalpy, internal_energy
from ._salinity import SR_from_SP, SP_from_SR, molality_from_SA, ionic_strength_from_SA
from ._spiciness import spiciness0, spiciness1, spiciness2
from ._pressure import z_from_p, p_from_z, grav
from ._temperature import pt_from_t, CT_from_pt, CT_from_t, pt_from_CT, t_from_CT, pt0_from_t

__all__ = [
    "__version__",
    # specific volume & density
    "specvol",
    "rho",
    "alpha",
    "beta",
    "alpha_on_beta",
    "sound_speed",
    "kappa",
    "specvol_anom_standard",
    # potential density
    "sigma0",
    "sigma1",
    "sigma2",
    "sigma3",
    "sigma4",
    # enthalpy & energy
    "dynamic_enthalpy",
    "enthalpy",
    "internal_energy",
    # salinity conversions & chemistry
    "SR_from_SP",
    "SP_from_SR",
    "molality_from_SA",
    "ionic_strength_from_SA",
    # spiciness
    "spiciness0",
    "spiciness1",
    "spiciness2",
    # pressure & depth
    "z_from_p",
    "p_from_z",
    "grav",
    # temperature conversions
    "pt_from_t",
    "CT_from_pt",
    "CT_from_t",
    "pt_from_CT",
    "t_from_CT",
    "pt0_from_t",
]
