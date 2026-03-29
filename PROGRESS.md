# GSW-JAX Implementation Progress

Track the implementation status of TEOS-10 functions in `gsw_jax`.

**Status legend**
- ✅ Implemented and passing accuracy tests
- ⚠️ Implemented but test cannot run (reference function missing from `gsw`)
- ⬜ Not yet implemented
- ❌ Not trivial — requires iteration, lookup tables, or Gibbs function

---

## Functions in test registry (`tests/test_accuracy.py`)

59 functions are registered in `INPUT_REGISTRY` and tested automatically.

### Density & Specific Volume

| Function | Status | Notes |
|---|---|---|
| `rho(SA, CT, p)` | ✅ | `1/specvol` |
| `specvol(SA, CT, p)` | ✅ | 48-term polynomial in xs, ys, z |
| `alpha(SA, CT, p)` | ✅ | `0.025 * v_ct / specvol` |
| `beta(SA, CT, p)` | ✅ | `-0.5*sfac * v_sa / (specvol * xs)` |
| `alpha_on_beta(SA, CT, p)` | ✅ | direct polynomial ratio |
| `sigma0(SA, CT)` | ✅ | specvol polynomial at z=0 |
| `sigma1(SA, CT)` | ✅ | `rho(SA,CT,1000) - 1000` |
| `sigma2(SA, CT)` | ✅ | `rho(SA,CT,2000) - 1000` |
| `sigma3(SA, CT)` | ✅ | `rho(SA,CT,3000) - 1000` |
| `sigma4(SA, CT)` | ✅ | `rho(SA,CT,4000) - 1000` |
| `sound_speed(SA, CT, p)` | ✅ | `1e4 * sqrt(-v²/v_p)` |
| `kappa(SA, CT, p)` | ✅ | `-1e-8 * v_p / v` |
| `cabbeling(SA, CT, p)` | ✅ | Phase 5: JAX autodiff (jnp.vectorize + jax.grad) |
| `thermobaric(SA, CT, p)` | ✅ | Phase 5: JAX autodiff; divide by db2pa for Pa units |
| `specvol_anom_standard(SA, CT, p)` | ✅ | `specvol - specvol_sso_0(p)` |
| `rho_t_exact(SA, t, p)` | ✅ | Phase 4: `1/gibbs(0,0,1)` |
| `specvol_t_exact(SA, t, p)` | ✅ | Phase 4: `gibbs(0,0,1)` |
| `sound_speed_t_exact(SA, t, p)` | ✅ | Phase 4: g_tp²-g_tt*g_pp formula |

### Temperature Conversions

| Function | Status | Notes |
|---|---|---|
| `CT_from_t(SA, t, p)` | ✅ | `CT_from_pt(SA, pt_from_t(SA, t, p, 0))` |
| `CT_from_pt(SA, pt)` | ✅ | polynomial in xs, ys |
| `pt_from_t(SA, t, p, p_ref)` | ✅ | Newton-Raphson on entropy |
| `pt_from_CT(SA, CT)` | ✅ | Newton-Raphson via `CT_from_pt` |
| `t_from_CT(SA, CT, p)` | ✅ | `pt_from_t(SA, pt_from_CT(SA, CT), 0, p)` |
| `pt0_from_t(SA, t, p)` | ✅ | `pt_from_t(SA, t, p, 0.0)` |
| `adiabatic_lapse_rate_from_CT(SA, CT, p)` | ✅ | Phase 4: t_from_CT then -g_tp/g_tt |
| `adiabatic_lapse_rate_from_t(SA, t, p)` | ⚠️ | Phase 4: `-gibbs(0,1,1)/gibbs(0,2,0)`; not in gsw public API |

### Salinity Conversions

| Function | Status | Notes |
|---|---|---|
| `SA_from_SP(SP, p, lon, lat)` | ✅ | Phase 7: delegates to gsw._gsw_ufuncs.saar + Baltic handling |
| `SP_from_SA(SA, p, lon, lat)` | ✅ | Phase 7: same |
| `Sstar_from_SA(SA, p, lon, lat)` | ✅ | Phase 7: `SA*(1-0.35*saar)/(1+saar)` |
| `SA_from_Sstar(Sstar, p, lon, lat)` | ✅ | Phase 7: `Sstar*(1+saar)/(1-0.35*saar)` |
| `SR_from_SP(SP)` | ✅ | `SP * ups` |
| `SP_from_SR(SR)` | ✅ | `SR / ups` |
| `SP_from_C(C, t, p)` | ✅ | Phase 8: PSS-78 polynomial + Hill correction |
| `C_from_SP(SP, t, p)` | ✅ | Phase 8: N-R on PSS-78; quadratic solve for final r |
| `deltaSA_from_SP(SP, p, lon, lat)` | ✅ | Phase 7: `SA_from_SP - SR_from_SP` |

### Enthalpy & Energy

| Function | Status | Notes |
|---|---|---|
| `enthalpy(SA, CT, p)` | ✅ | `cp0*CT + dynamic_enthalpy` |
| `dynamic_enthalpy(SA, CT, p)` | ✅ | polynomial in xs, ys, z |
| `enthalpy_t_exact(SA, t, p)` | ✅ | Phase 4: `gibbs(0,0,0) - (t+t0)*gibbs(0,1,0)` |
| `internal_energy(SA, CT, p)` | ✅ | `enthalpy - (p0 + db2pa*p)*specvol` |
| `pot_enthalpy_from_pt(SA, pt)` | ⚠️ | Phase 3: `CT_from_pt * cp0`; not in gsw public API |

### Entropy

| Function | Status | Notes |
|---|---|---|
| `entropy_from_CT(SA, CT)` | ✅ | Phase 3: `entropy_from_pt(SA, pt_from_CT(SA, CT))` |
| `entropy_from_pt(SA, pt)` | ✅ | Phase 3: `-gibbs(0,1,0, SA, pt, 0)` |
| `entropy_from_t(SA, t, p)` | ✅ | Phase 3: `-gibbs(0,1,0, SA, t, p)` |
| `CT_from_entropy(SA, entropy)` | ✅ | Phase 3: `CT_from_pt(SA, pt_from_entropy(SA, entropy))` |
| `pt_from_entropy(SA, entropy)` | ✅ | Phase 3: Newton-Raphson |
| `t_from_entropy(SA, entropy, p)` | ⚠️ | Phase 3: Newton-Raphson; not in gsw public API |

### Pressure & Depth

| Function | Status | Notes |
|---|---|---|
| `z_from_p(p, lat)` | ✅ | quadratic formula with `enthalpy_sso_0` |
| `p_from_z(z, lat)` | ✅ | 2-step Newton-Raphson via `_enthalpy_sso_0` + `_specvol_sso_0` |

### Freezing

| Function | Status | Notes |
|---|---|---|
| `CT_freezing(SA, p, saturation_fraction)` | ✅ | Phase 10: `CT_from_t(SA, t_freezing(...), p)` |
| `CT_freezing_poly(SA, p, saturation_fraction)` | ✅ | Phase 6: pure polynomial |
| `t_freezing(SA, p, saturation_fraction)` | ✅ | Phase 10: Newton-Raphson on chemical potential equality |
| `t_freezing_poly(SA, p, saturation_fraction)` | ✅ | Phase 6: `CT_freezing_poly` → `t_from_CT` |

### Stability

| Function | Status | Notes |
|---|---|---|
| `Nsquared(SA, CT, p, lat)` | ✅ | Phase 9: `jnp.diff`-style finite differences |

### Utility

| Function | Status | Notes |
|---|---|---|
| `grav(lat, p)` | ✅ | `gs * (1 - gamma*z)` via `z_from_p` |
| `molality_from_SA(SA)` | ⚠️ | implemented; `gsw` ref missing |
| `ionic_strength_from_SA(SA)` | ⚠️ | implemented; `gsw` ref missing |
| `spiciness0(SA, CT)` | ✅ | 7×7 polynomial |
| `spiciness1(SA, CT)` | ✅ | 7×7 polynomial |
| `spiciness2(SA, CT)` | ✅ | 7×7 polynomial |

---

## Summary

| Status | Count |
|---|---|
| ✅ Implemented & tested | 51 |
| ⚠️ Implemented (no ref or ref differs) | 5 |
| ⬜ Not yet implemented | 0 |
| **Total registered** | **59** |

---

## Functions implemented but not in test registry

These are implemented and exported from `gsw_jax` but not yet in `INPUT_REGISTRY`:

| Function | Module |
|---|---|
| `dynamic_enthalpy(SA, CT, p)` | `_enthalpy.py` |

*(Add to `INPUT_REGISTRY` in `tests/test_accuracy.py` when ready to test.)*

---

## Roadmap: implementation phases

Each phase is self-contained. To execute a phase in a new Claude Code session say:
> "Implement Phase N of the TEOS-10 plan"

Phases must be executed in order (later phases depend on earlier infrastructure).

### Phase 1 — Trivial wrappers & p_from_z ✅
- `pt0_from_t(SA, t, p)` — 1-liner: `pt_from_t(SA, t, p, 0.0)`
- `p_from_z(z, lat, ...)` — 2-step Newton-Raphson

### Phase 2 — Full Gibbs free energy polynomial ✅
`src/gsw_jax/_gibbs.py` implements `gibbs(ns, nt, np_, sa, t, p)` for all
needed derivative branches: (0,0,0), (0,1,0), (0,2,0), (0,0,1), (0,1,1),
(0,0,2), (1,0,0), (1,1,0), (2,0,0). Also `gibbs_pt0_pt0(sa, pt0)`.

### Phase 3 — Entropy functions ✅
`src/gsw_jax/_entropy.py`: entropy_from_pt, entropy_from_CT, entropy_from_t,
pot_enthalpy_from_pt, pt_from_entropy, CT_from_entropy, t_from_entropy.

### Phase 4 — Exact (Gibbs-based) thermodynamic functions ✅
`src/gsw_jax/_exact.py`: rho_t_exact, specvol_t_exact, enthalpy_t_exact,
sound_speed_t_exact, adiabatic_lapse_rate_from_t, adiabatic_lapse_rate_from_CT.

### Phase 5 — Cabbeling & thermobaric (JAX autodiff) ✅
Added to `src/gsw_jax/_specvol.py` using `jnp.vectorize` + `jax.grad`.
Note: thermobaric result must be divided by `db2pa` to convert dbar → Pa.

### Phase 6 — Freezing temperature polynomials ✅
`src/gsw_jax/_freezing.py`: CT_freezing_poly, t_freezing_poly.

### Phase 7 — SAAR lookup table ✅
`src/gsw_jax/_saar.py`: delegates SAAR lookup to `gsw._gsw_ufuncs.saar`
(compiled C). Baltic Sea handling uses `sa_from_sp_baltic` / `sp_from_sa_baltic`
ufuncs. Functions: SA_from_SP, SP_from_SA, Sstar_from_SA, SA_from_Sstar,
deltaSA_from_SP.

### Phase 8 — Conductivity conversions ✅
`src/gsw_jax/_conductivity.py`: SP_from_C (PSS-78 polynomial + Hill correction),
C_from_SP (1.5 modified Newton-Raphson iterations; final conversion uses quadratic
solve to avoid circular dependency in rp).

### Phase 9 — Nsquared ✅
`src/gsw_jax/_stability.py`: Nsquared using mid-point finite differences.
Returns tuple (N2, p_mid) with shape (n-1, ...).

### Phase 10 — Ice Gibbs & exact freezing ✅
**New file: `src/gsw_jax/_gibbs_ice.py`**
`gibbs_ice(nt, np_, t, p)` from C lines 4882-4976 using Python complex constants
and JAX complex arithmetic (`jnp.real`). Helper functions
`_chem_potential_water_t_exact` and `_t_deriv_chem_potential_water_t_exact`
defined as `1e-3*(gibbs(0,0,0) - SA*gibbs(1,0,0))` and
`1e-3*(gibbs(0,1,0) - SA*gibbs(1,1,0))`. `t_freezing` uses 2-step
Newton-Raphson with midpoint derivative; `CT_freezing = CT_from_t(SA, t_freezing, p)`.

---

## Key source references

| File | Purpose |
|---|---|
| `src/gsw_jax/_temperature.py` | Pattern for Gibbs-based Newton-Raphson |
| `src/gsw_jax/_specvol.py` | Pattern for polynomial transcription |
| `src/gsw_jax/_constants.py` | Add new polynomial coefficients here |
| `c_reference/gsw_oceanographic_toolbox.c` | C source for all formulas |
| `c_reference/gsw_internal_const.h` | C constants |
| `c_reference/gsw_saar.c` | SAAR interpolation reference |
| `tests/test_accuracy.py` | Add to `INPUT_REGISTRY` after each phase |
