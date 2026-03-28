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
| `cabbeling(SA, CT, p)` | ⬜ | Phase 5: JAX autodiff on specvol polynomial |
| `thermobaric(SA, CT, p)` | ⬜ | Phase 5: JAX autodiff on specvol polynomial |
| `specvol_anom_standard(SA, CT, p)` | ✅ | `specvol - specvol_sso_0(p)` |
| `rho_t_exact(SA, t, p)` | ⬜ | Phase 4: requires Gibbs function (Phase 2) |
| `specvol_t_exact(SA, t, p)` | ⬜ | Phase 4: requires Gibbs function (Phase 2) |
| `sound_speed_t_exact(SA, t, p)` | ⬜ | Phase 4: requires Gibbs function (Phase 2) |

### Temperature Conversions

| Function | Status | Notes |
|---|---|---|
| `CT_from_t(SA, t, p)` | ✅ | `CT_from_pt(SA, pt_from_t(SA, t, p, 0))` |
| `CT_from_pt(SA, pt)` | ✅ | polynomial in xs, ys |
| `pt_from_t(SA, t, p, p_ref)` | ✅ | Newton-Raphson on entropy |
| `pt_from_CT(SA, CT)` | ✅ | Newton-Raphson via `CT_from_pt` |
| `t_from_CT(SA, CT, p)` | ✅ | `pt_from_t(SA, pt_from_CT(SA, CT), 0, p)` |
| `pt0_from_t(SA, t, p)` | ✅ | `pt_from_t(SA, t, p, 0.0)` |
| `adiabatic_lapse_rate_from_CT(SA, CT, p)` | ⬜ | Phase 4: requires Gibbs |
| `adiabatic_lapse_rate_from_t(SA, t, p)` | ⬜ | Phase 4: `-gibbs(0,1,1)/gibbs(0,2,0)` |

### Salinity Conversions

| Function | Status | Notes |
|---|---|---|
| `SA_from_SP(SP, p, lon, lat)` | ⬜ | Phase 7: requires SAAR lookup table |
| `SP_from_SA(SA, p, lon, lat)` | ⬜ | Phase 7: requires SAAR lookup table |
| `Sstar_from_SA(SA, p, lon, lat)` | ⬜ | Phase 7: requires SAAR lookup table |
| `SA_from_Sstar(Sstar, p, lon, lat)` | ⬜ | Phase 7: requires SAAR lookup table |
| `SR_from_SP(SP)` | ✅ | `SP * ups` |
| `SP_from_SR(SR)` | ✅ | `SR / ups` |
| `SP_from_C(C, t, p)` | ⬜ | Phase 8: conductivity polynomial |
| `C_from_SP(SP, t, p)` | ⬜ | Phase 8: Newton-Raphson on SP_from_C |
| `deltaSA_from_SP(SP, p, lon, lat)` | ⬜ | Phase 7: requires SAAR lookup table |

### Enthalpy & Energy

| Function | Status | Notes |
|---|---|---|
| `enthalpy(SA, CT, p)` | ✅ | `cp0*CT + dynamic_enthalpy` |
| `dynamic_enthalpy(SA, CT, p)` | ✅ | polynomial in xs, ys, z |
| `enthalpy_t_exact(SA, t, p)` | ⬜ | Phase 4: requires Gibbs function |
| `internal_energy(SA, CT, p)` | ✅ | `enthalpy - (p0 + db2pa*p)*specvol` |
| `pot_enthalpy_from_pt(SA, pt)` | ⬜ | Phase 3: Gibbs at p=0 |

### Entropy

| Function | Status | Notes |
|---|---|---|
| `entropy_from_CT(SA, CT)` | ⬜ | Phase 3: `entropy_from_pt(SA, pt_from_CT(SA, CT))` |
| `entropy_from_pt(SA, pt)` | ⬜ | Phase 3: `-gibbs(0,1,0, SA, pt, 0)` |
| `entropy_from_t(SA, t, p)` | ⬜ | Phase 3: `-gibbs(0,1,0, SA, t, p)` |
| `CT_from_entropy(SA, entropy)` | ⬜ | Phase 3: inverse via `pt_from_entropy` |
| `pt_from_entropy(SA, entropy)` | ⬜ | Phase 3: Newton-Raphson |
| `t_from_entropy(SA, entropy, p)` | ⬜ | Phase 3: Newton-Raphson |

### Pressure & Depth

| Function | Status | Notes |
|---|---|---|
| `z_from_p(p, lat)` | ✅ | quadratic formula with `enthalpy_sso_0` |
| `p_from_z(z, lat)` | ✅ | 2-step Newton-Raphson via `_enthalpy_sso_0` + `_specvol_sso_0` |

### Freezing

| Function | Status | Notes |
|---|---|---|
| `CT_freezing(SA, p, saturation_fraction)` | ⬜ | Phase 10: requires ice Gibbs |
| `CT_freezing_poly(SA, p, saturation_fraction)` | ⬜ | Phase 6: pure polynomial |
| `t_freezing(SA, p, saturation_fraction)` | ⬜ | Phase 10: requires ice Gibbs |
| `t_freezing_poly(SA, p, saturation_fraction)` | ⬜ | Phase 6: pure polynomial |

### Stability

| Function | Status | Notes |
|---|---|---|
| `Nsquared(SA, CT, p, lat)` | ⬜ | Phase 9: `jnp.diff` finite differences |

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
| ✅ Implemented & tested | 30 |
| ⚠️ Implemented (no ref) | 2 |
| ⬜ Not yet implemented | 29 |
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

### Phase 1 — Trivial wrappers & p_from_z
**No new infrastructure needed.**
- `pt0_from_t(SA, t, p)` — 1-liner: `pt_from_t(SA, t, p, 0.0)`
- `p_from_z(z, lat, ...)` — 2-step Newton-Raphson; helpers `_enthalpy_sso_0`
  and `_specvol_sso_0` already exist in `_pressure.py`. C lines ~7227-7289.

### Phase 2 — Full Gibbs free energy polynomial ✅
`src/gsw_jax/_gibbs.py` implements `gibbs(ns, nt, np_, sa, t, p)` for all
needed derivative branches: (0,0,0), (0,1,0), (0,2,0), (0,0,1), (0,1,1),
(0,0,2), (1,0,0), (1,1,0), (2,0,0). Also `gibbs_pt0_pt0(sa, pt0)`.
`_temperature.py` updated to use `gibbs(0, 2, 0, ...)` (removed duplicate `_gibbs_tt`).
**Unlocks Phases 3 and 4.**

### Phase 3 — Entropy functions
**New file: `src/gsw_jax/_entropy.py`** (depends on Phase 2)
- `entropy_from_pt`, `entropy_from_CT`, `entropy_from_t` — direct Gibbs calls
- `pot_enthalpy_from_pt` — Gibbs at p=0
- `pt_from_entropy`, `CT_from_entropy`, `t_from_entropy` — Newton-Raphson inverses

### Phase 4 — Exact (Gibbs-based) thermodynamic functions
**New file: `src/gsw_jax/_exact.py`** (depends on Phase 2)
- `rho_t_exact`, `specvol_t_exact` — `1/gibbs(0,0,1)`, `gibbs(0,0,1)`
- `enthalpy_t_exact` — Gibbs free energy minus T*entropy
- `sound_speed_t_exact` — g_tp²−g_tt*g_pp formula (C ~5566)
- `adiabatic_lapse_rate_from_t` — `−gibbs(0,1,1)/gibbs(0,2,0)` (C ~236)
- `adiabatic_lapse_rate_from_CT` — use `t_from_CT` then above

### Phase 5 — Cabbeling & thermobaric (JAX autodiff)
Use `jax.grad` on existing 48-term polynomial `alpha` and `beta` functions.
Fall back to transcribing C derivative polynomials if 1e-10 tolerance fails.

### Phase 6 — Freezing temperature polynomials
**New file: `src/gsw_jax/_freezing.py`** (no new infrastructure)
- `CT_freezing_poly` (C lines 1253-1345), `t_freezing_poly` (C ~3620-3660)

### Phase 7 — SAAR lookup table
**New file: `src/gsw_jax/_saar.py`**
Port `gsw_saar(p, lon, lat)` from `c_reference/gsw_saar.c` as JAX-traceable
trilinear interpolation. Load grid at import time as static JAX array.
Use `jax.lax.dynamic_slice` / `jnp.take` for JAX-compatible indexing.
Unlocks: `SA_from_SP`, `SP_from_SA`, `Sstar_from_SA`, `SA_from_Sstar`, `deltaSA_from_SP`.

### Phase 8 — Conductivity conversions
**New file: `src/gsw_jax/_conductivity.py`**
- `SP_from_C` (C ~9823, polynomial + hill_ratio)
- `C_from_SP` (C ~1365, Newton-Raphson on SP_from_C)

### Phase 9 — Nsquared
**New file: `src/gsw_jax/_stability.py`**
Uses `jnp.diff` on pressure-sorted columns; output shape `(n-1,)`.

### Phase 10 — Ice Gibbs & exact freezing (optional / advanced)
**New file: `src/gsw_jax/_gibbs_ice.py`**
Implement `gibbs_ice(nt, np_, t, p)` from C lines 4882-4977.
Then `CT_freezing` and `t_freezing` via iterative root-finding.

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
