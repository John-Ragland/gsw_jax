"""Numerical accuracy tests: every implemented gsw_jax function is compared
against the reference gsw-python implementation using the canonical TEOS-10
check-value dataset.

Adding a new function
---------------------
1. Implement the function in ``src/gsw_jax/``.
2. Export it from ``src/gsw_jax/__init__.py``.
3. Add one entry to ``INPUT_REGISTRY`` below.
4. Run ``uv run pytest`` — a new named test appears automatically.

Input registry format
---------------------
Keys are gsw function names (must match both ``gsw.<name>`` and
``gsw_jax.<name>``).  Values are callables that accept the ``cv`` fixture
and return a tuple of positional arguments to pass to the function.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import gsw
import numpy as np
import pytest

import gsw_jax

# ---------------------------------------------------------------------------
# Input registry
# ---------------------------------------------------------------------------
# cv fields used here (from gsw_cv_v3_0.npz):
#   SA_chck_cast  – Absolute Salinity (g/kg), shape (n,)
#   CT_chck_cast  – Conservative Temperature (°C)
#   t_chck_cast   – in-situ temperature (°C, ITS-90)
#   p_chck_cast   – sea pressure (dbar)
#   SP_chck_cast  – Practical Salinity (PSU)
#   lat_chck_cast – latitude (°N)
#   long_chck_cast– longitude (°E)
#   pr            – reference pressure (dbar), usually 0

INPUT_REGISTRY: dict[str, Callable[..., tuple[Any, ...]]] = {
    # --- density & specific volume ---
    "rho": lambda cv: (cv.SA_chck_cast, cv.CT_chck_cast, cv.p_chck_cast),
    "specvol": lambda cv: (cv.SA_chck_cast, cv.CT_chck_cast, cv.p_chck_cast),
    "alpha": lambda cv: (cv.SA_chck_cast, cv.CT_chck_cast, cv.p_chck_cast),
    "beta": lambda cv: (cv.SA_chck_cast, cv.CT_chck_cast, cv.p_chck_cast),
    "alpha_on_beta": lambda cv: (cv.SA_chck_cast, cv.CT_chck_cast, cv.p_chck_cast),
    "sigma0": lambda cv: (cv.SA_chck_cast, cv.CT_chck_cast),
    "sigma1": lambda cv: (cv.SA_chck_cast, cv.CT_chck_cast),
    "sigma2": lambda cv: (cv.SA_chck_cast, cv.CT_chck_cast),
    "sigma3": lambda cv: (cv.SA_chck_cast, cv.CT_chck_cast),
    "sigma4": lambda cv: (cv.SA_chck_cast, cv.CT_chck_cast),
    "sound_speed": lambda cv: (cv.SA_chck_cast, cv.CT_chck_cast, cv.p_chck_cast),
    "kappa": lambda cv: (cv.SA_chck_cast, cv.CT_chck_cast, cv.p_chck_cast),
    "cabbeling": lambda cv: (cv.SA_chck_cast, cv.CT_chck_cast, cv.p_chck_cast),
    "thermobaric": lambda cv: (cv.SA_chck_cast, cv.CT_chck_cast, cv.p_chck_cast),
    "specvol_anom_standard": lambda cv: (cv.SA_chck_cast, cv.CT_chck_cast, cv.p_chck_cast),
    "rho_t_exact": lambda cv: (cv.SA_chck_cast, cv.t_chck_cast, cv.p_chck_cast),
    "specvol_t_exact": lambda cv: (cv.SA_chck_cast, cv.t_chck_cast, cv.p_chck_cast),
    "sound_speed_t_exact": lambda cv: (cv.SA_chck_cast, cv.t_chck_cast, cv.p_chck_cast),
    # --- temperature conversions ---
    "CT_from_t": lambda cv: (cv.SA_chck_cast, cv.t_chck_cast, cv.p_chck_cast),
    "CT_from_pt": lambda cv: (cv.SA_chck_cast, cv.pt_from_t),
    "pt_from_t": lambda cv: (cv.SA_chck_cast, cv.t_chck_cast, cv.p_chck_cast, cv.pr),
    "pt_from_CT": lambda cv: (cv.SA_chck_cast, cv.CT_chck_cast),
    "t_from_CT": lambda cv: (cv.SA_chck_cast, cv.CT_chck_cast, cv.p_chck_cast),
    "pt0_from_t": lambda cv: (cv.SA_chck_cast, cv.t_chck_cast, cv.p_chck_cast),
    "adiabatic_lapse_rate_from_CT": lambda cv: (cv.SA_chck_cast, cv.CT_chck_cast, cv.p_chck_cast),
    "adiabatic_lapse_rate_from_t": lambda cv: (cv.SA_chck_cast, cv.t_chck_cast, cv.p_chck_cast),
    # --- salinity conversions ---
    "SA_from_SP": lambda cv: (cv.SP_chck_cast, cv.p_chck_cast, cv.long_chck_cast, cv.lat_chck_cast),
    "SP_from_SA": lambda cv: (cv.SA_chck_cast, cv.p_chck_cast, cv.long_chck_cast, cv.lat_chck_cast),
    "Sstar_from_SA": lambda cv: (cv.SA_chck_cast, cv.p_chck_cast, cv.long_chck_cast, cv.lat_chck_cast),
    "SA_from_Sstar": lambda cv: (cv.Sstar_from_SA, cv.p_chck_cast, cv.long_chck_cast, cv.lat_chck_cast),
    "SR_from_SP": lambda cv: (cv.SP_chck_cast,),
    "SP_from_SR": lambda cv: (cv.SR_from_SP,),
    "SP_from_C": lambda cv: (cv.C_from_SP, cv.t_chck_cast, cv.p_chck_cast),
    "C_from_SP": lambda cv: (cv.SP_chck_cast, cv.t_chck_cast, cv.p_chck_cast),
    "deltaSA_from_SP": lambda cv: (cv.SP_chck_cast, cv.p_chck_cast, cv.long_chck_cast, cv.lat_chck_cast),
    # --- enthalpy / energy ---
    "enthalpy": lambda cv: (cv.SA_chck_cast, cv.CT_chck_cast, cv.p_chck_cast),
    "dynamic_enthalpy": lambda cv: (cv.SA_chck_cast, cv.CT_chck_cast, cv.p_chck_cast),
    "enthalpy_t_exact": lambda cv: (cv.SA_chck_cast, cv.t_chck_cast, cv.p_chck_cast),
    "internal_energy": lambda cv: (cv.SA_chck_cast, cv.CT_chck_cast, cv.p_chck_cast),
    "pot_enthalpy_from_pt": lambda cv: (cv.SA_chck_cast, cv.pt_from_t),
    # --- entropy ---
    "entropy_from_CT": lambda cv: (cv.SA_chck_cast, cv.CT_chck_cast),
    "entropy_from_pt": lambda cv: (cv.SA_chck_cast, cv.pt_from_t),
    "entropy_from_t": lambda cv: (cv.SA_chck_cast, cv.t_chck_cast, cv.p_chck_cast),
    "CT_from_entropy": lambda cv: (cv.SA_chck_cast, cv.entropy_from_CT),
    "pt_from_entropy": lambda cv: (cv.SA_chck_cast, cv.entropy_from_pt),
    "t_from_entropy": lambda cv: (cv.SA_chck_cast, cv.entropy_from_t, cv.p_chck_cast),
    # --- pressure / depth ---
    "z_from_p": lambda cv: (cv.p_chck_cast, cv.lat_chck_cast),
    "p_from_z": lambda cv: (cv.z_from_p, cv.lat_chck_cast),
    # --- freezing ---
    "CT_freezing": lambda cv: (cv.SA_chck_cast, cv.p_chck_cast, 1),
    "CT_freezing_poly": lambda cv: (cv.SA_chck_cast, cv.p_chck_cast, 1),
    "t_freezing": lambda cv: (cv.SA_chck_cast, cv.p_chck_cast, 1),
    "t_freezing_poly": lambda cv: (cv.SA_chck_cast, cv.p_chck_cast, 1),
    # --- stability ---
    "Nsquared": lambda cv: (cv.SA_chck_cast, cv.CT_chck_cast, cv.p_chck_cast, cv.lat_chck_cast),
    # --- utility ---
    "grav": lambda cv: (cv.lat_chck_cast, cv.p_chck_cast),
    "molality_from_SA": lambda cv: (cv.SA_chck_cast,),
    "ionic_strength_from_SA": lambda cv: (cv.SA_chck_cast,),
    "spiciness0": lambda cv: (cv.SA_chck_cast, cv.CT_chck_cast),
    "spiciness1": lambda cv: (cv.SA_chck_cast, cv.CT_chck_cast),
    "spiciness2": lambda cv: (cv.SA_chck_cast, cv.CT_chck_cast),
}

# Reference implementations for functions absent from gsw-python.
# These use the same TEOS-10 formulas as the gsw_jax implementations.
_gsw_atomic_weight = 31.4038218  # g/mol
_gsw_valence_factor = 1.2452898

REFERENCE_OVERRIDES: dict[str, Callable[..., Any]] = {
    "molality_from_SA": lambda SA: SA / ((1000.0 - SA) * _gsw_atomic_weight),
    "ionic_strength_from_SA": lambda SA: 0.5 * _gsw_valence_factor * (SA / ((1000.0 - SA) * _gsw_atomic_weight)),
    # Not in public gsw API — use ufunc or equivalent
    "adiabatic_lapse_rate_from_t": lambda SA, t, p: gsw._gsw_ufuncs.adiabatic_lapse_rate_from_ct(SA, gsw.CT_from_t(SA, t, p), p),
    "t_from_entropy": lambda SA, entropy, p: gsw.t_from_CT(SA, gsw.CT_from_entropy(SA, entropy), p),
    "pot_enthalpy_from_pt": lambda SA, pt: gsw.CT_from_pt(SA, pt) * 3991.86795711963,
}

# ---------------------------------------------------------------------------
# Parametrized accuracy test
# ---------------------------------------------------------------------------
_registered_names = sorted(INPUT_REGISTRY.keys())


@pytest.mark.parametrize("func_name", _registered_names)
def test_accuracy(func_name: str, cv: object) -> None:
    """Compare gsw_jax output against gsw-python for ``func_name``."""
    if not hasattr(gsw_jax, func_name):
        pytest.skip(f"gsw_jax.{func_name} not yet implemented")

    gsw_jax_fn = getattr(gsw_jax, func_name)
    gsw_fn = REFERENCE_OVERRIDES.get(func_name) or getattr(gsw, func_name)
    args = INPUT_REGISTRY[func_name](cv)

    result_jax = gsw_jax_fn(*args)
    result_ref = gsw_fn(*args)

    if isinstance(result_ref, tuple):
        for i, (r_jax, r_ref) in enumerate(zip(result_jax, result_ref)):
            np.testing.assert_allclose(
                np.asarray(r_jax),
                np.asarray(r_ref),
                rtol=1e-10,
                atol=1e-10,
                err_msg=f"Output {i} of {func_name} does not match gsw reference",
            )
    else:
        np.testing.assert_allclose(
            np.asarray(result_jax),
            np.asarray(result_ref),
            rtol=1e-10,
            atol=1e-10,
            err_msg=f"{func_name} does not match gsw reference",
        )
