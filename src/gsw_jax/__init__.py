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
    cabbeling,
    thermobaric,
)
from ._sigma import sigma0, sigma1, sigma2, sigma3, sigma4
from ._enthalpy import dynamic_enthalpy, enthalpy, internal_energy
from ._salinity import SR_from_SP, SP_from_SR, molality_from_SA, ionic_strength_from_SA
from ._spiciness import spiciness0, spiciness1, spiciness2
from ._pressure import z_from_p, p_from_z, grav
from ._temperature import pt_from_t, CT_from_pt, CT_from_t, pt_from_CT, t_from_CT, pt0_from_t
from ._entropy import (
    entropy_from_pt,
    entropy_from_CT,
    entropy_from_t,
    pot_enthalpy_from_pt,
    pt_from_entropy,
    CT_from_entropy,
    t_from_entropy,
)
from ._exact import (
    rho_t_exact,
    specvol_t_exact,
    enthalpy_t_exact,
    sound_speed_t_exact,
    adiabatic_lapse_rate_from_t,
    adiabatic_lapse_rate_from_CT,
)
from ._freezing import CT_freezing_poly, t_freezing_poly, CT_freezing, t_freezing
from ._saar import SA_from_SP, SP_from_SA, Sstar_from_SA, SA_from_Sstar, deltaSA_from_SP
from ._conductivity import SP_from_C, C_from_SP
from ._stability import Nsquared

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
    "cabbeling",
    "thermobaric",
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
    "pot_enthalpy_from_pt",
    "enthalpy_t_exact",
    # entropy
    "entropy_from_pt",
    "entropy_from_CT",
    "entropy_from_t",
    "pt_from_entropy",
    "CT_from_entropy",
    "t_from_entropy",
    # salinity conversions & chemistry
    "SR_from_SP",
    "SP_from_SR",
    "molality_from_SA",
    "ionic_strength_from_SA",
    "SA_from_SP",
    "SP_from_SA",
    "Sstar_from_SA",
    "SA_from_Sstar",
    "deltaSA_from_SP",
    # conductivity
    "SP_from_C",
    "C_from_SP",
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
    "adiabatic_lapse_rate_from_t",
    "adiabatic_lapse_rate_from_CT",
    # exact (Gibbs-based) functions
    "rho_t_exact",
    "specvol_t_exact",
    "sound_speed_t_exact",
    # freezing
    "CT_freezing",
    "t_freezing",
    "CT_freezing_poly",
    "t_freezing_poly",
    # stability
    "Nsquared",
]
