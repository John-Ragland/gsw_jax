"""Conductivity–salinity conversions (TEOS-10 / PSS-78).

Transcribed from gsw_sp_from_c and gsw_c_from_sp in
c_reference/gsw_oceanographic_toolbox.c (GSW-TEOS-10 V3.05).
Coefficients from GSW_SP_COEFFICIENTS in c_reference/gsw_internal_const.h.
"""

from __future__ import annotations

import jax.numpy as jnp

from ._constants import gsw_c3515

# ---------------------------------------------------------------------------
# PSS-78 / SP coefficients (from GSW_SP_COEFFICIENTS in gsw_internal_const.h)
# ---------------------------------------------------------------------------
_a0 =  0.0080
_a1 = -0.1692
_a2 = 25.3851
_a3 = 14.0941
_a4 = -7.0261
_a5 =  2.7081
_b0 =  0.0005
_b1 = -0.0056
_b2 = -0.0066
_b3 = -0.0375
_b4 =  0.0636
_b5 = -0.0144
_c0 =  0.6766097
_c1 =  2.00564e-2
_c2 =  1.104259e-4
_c3 = -6.9698e-7
_c4 =  1.0031e-9
_d1 =  3.426e-2
_d2 =  4.464e-4
_d3 =  4.215e-1
_d4 = -3.107e-3
_e1 =  2.070e-5
_e2 = -6.370e-10
_e3 =  3.989e-15
_k  =  0.0162

# Hill ratio coefficients (for SP < 2)
_g0 = 2.641463563366498e-1
_g1 = 2.007883247811176e-4
_g2 = -4.107694432853053e-6
_g3 = 8.401670882091225e-8
_g4 = -1.711392021989210e-9
_g5 = 3.374193893377380e-11
_g6 = -5.923731174730784e-13
_g7 = 8.057771569962299e-15
_g8 = -7.054313817447962e-17
_g9 = 2.859992717347235e-19


def _pss78_sp(rtx, ft68):
    """PSS-78 polynomial: SP as function of rtx and ft68."""
    return (
        _a0
        + (_a1 + (_a2 + (_a3 + (_a4 + _a5 * rtx) * rtx) * rtx) * rtx) * rtx
        + ft68 * (
            _b0 + (_b1 + (_b2 + (_b3 + (_b4 + _b5 * rtx) * rtx) * rtx) * rtx) * rtx
        )
    )


def _dsp_drtx(rtx, ft68):
    """Derivative of PSS-78 polynomial w.r.t. rtx (without Hill correction)."""
    return (
        _a1 + (2.0 * _a2 + (3.0 * _a3 + (4.0 * _a4 + 5.0 * _a5 * rtx) * rtx) * rtx) * rtx
        + ft68 * (
            _b1 + (2.0 * _b2 + (3.0 * _b3 + (4.0 * _b4 + 5.0 * _b5 * rtx) * rtx) * rtx) * rtx
        )
    )


def _hill_ratio_at_sp2(t):
    """Hill ratio at SP=2 for low-salinity correction.

    Transcribed from gsw_hill_ratio_at_sp2 (C line 5178).
    """
    t68 = t * 1.00024
    ft68 = (t68 - 15.0) / (1.0 + _k * (t68 - 15.0))

    # Initial estimate of rtx at SP = 2
    rtx0 = _g0 + t68 * (_g1 + t68 * (_g2 + t68 * (_g3 + t68 * (
        _g4 + t68 * (_g5 + t68 * (_g6 + t68 * (_g7 + t68 * (_g8 + t68 * _g9))))))))

    # Modified Newton-Raphson (1 full iteration) to find rtx at SP=2
    dsp_dr = _dsp_drtx(rtx0, ft68)
    sp_est = _pss78_sp(rtx0, ft68)
    rtx = rtx0 - (sp_est - 2.0) / dsp_dr
    rtxm = 0.5 * (rtx + rtx0)
    dsp_dr = _dsp_drtx(rtxm, ft68)
    rtx = rtx0 - (sp_est - 2.0) / dsp_dr

    x = 400.0 * rtx * rtx
    sqrty = 10.0 * rtx
    part1 = 1.0 + x * (1.5 + x)
    part2 = 1.0 + sqrty * (1.0 + sqrty * (1.0 + sqrty))
    sp_hill_raw_at_sp2 = 2.0 - _a0 / part1 - _b0 * ft68 / part2
    return 2.0 / sp_hill_raw_at_sp2


def _apply_hill(sp, rtx, ft68, t):
    """Apply Hill et al. (1986) low-salinity correction where SP < 2."""
    x = 400.0 * rtx * rtx
    sqrty = 10.0 * rtx
    part1 = 1.0 + x * (1.5 + x)
    part2 = 1.0 + sqrty * (1.0 + sqrty * (1.0 + sqrty))
    sp_hill_raw = sp - _a0 / part1 - _b0 * ft68 / part2
    hill_ratio = _hill_ratio_at_sp2(t)
    return hill_ratio * sp_hill_raw


def SP_from_C(C, t, p):
    """Practical Salinity from conductivity.

    Parameters
    ----------
    C : array-like
        Conductivity [mS/cm]
    t : array-like
        In-situ temperature (ITS-90) [deg C]
    p : array-like
        Sea pressure [dbar]

    Returns
    -------
    SP : jax array
        Practical Salinity [PSU]

    Transcribed from gsw_sp_from_c (C line 9914).
    """
    C = jnp.asarray(C)
    t = jnp.asarray(t)
    p = jnp.asarray(p)

    t68 = t * 1.00024
    ft68 = (t68 - 15.0) / (1.0 + _k * (t68 - 15.0))

    r = C / gsw_c3515
    rt_lc = _c0 + (_c1 + (_c2 + (_c3 + _c4 * t68) * t68) * t68) * t68
    rp = 1.0 + (p * (_e1 + _e2 * p + _e3 * p * p)) / (
        1.0 + _d1 * t68 + _d2 * t68 * t68 + (_d3 + _d4 * t68) * r
    )
    rt = r / (rp * rt_lc)

    rtx = jnp.sqrt(jnp.maximum(rt, 0.0))

    sp = _pss78_sp(rtx, ft68)

    # Hill correction for SP < 2
    sp_hill = _apply_hill(sp, rtx, ft68, t)
    sp = jnp.where(sp < 2.0, sp_hill, sp)

    return jnp.where(sp < 0.0, 0.0, sp)


def C_from_SP(SP, t, p):
    """Conductivity from Practical Salinity.

    Parameters
    ----------
    SP : array-like
        Practical Salinity [PSU]
    t : array-like
        In-situ temperature (ITS-90) [deg C]
    p : array-like
        Sea pressure [dbar]

    Returns
    -------
    C : jax array
        Conductivity [mS/cm]

    Transcribed from gsw_c_from_sp (C line 497).
    Uses 1.5 modified Newton-Raphson iterations on the PSS-78 polynomial.
    """
    SP = jnp.asarray(SP)
    t = jnp.asarray(t)
    p = jnp.asarray(p)

    t68 = t * 1.00024
    ft68 = (t68 - 15.0) / (1.0 + _k * (t68 - 15.0))

    # C_from_SP coefficients (4 ranges, from gsw_c_from_sp in C)
    p0  = 4.577801212923119e-3;  p1  = 1.924049429136640e-1
    p2  = 2.183871685127932e-5;  p3  = -7.292156330457999e-3
    p4  = 1.568129536470258e-4;  p5  = -1.478995271680869e-6
    p6  = 9.086442524716395e-4;  p7  = -1.949560839540487e-5
    p8  = -3.223058111118377e-6; p9  = 1.175871639741131e-7
    p10 = -7.522895856600089e-5; p11 = -2.254458513439107e-6
    p12 = 6.179992190192848e-7;  p13 = 1.005054226996868e-8
    p14 = -1.923745566122602e-9; p15 = 2.259550611212616e-6
    p16 = 1.631749165091437e-7;  p17 = -5.931857989915256e-9
    p18 = -4.693392029005252e-9; p19 = 2.571854839274148e-10
    p20 = 4.198786822861038e-12

    q0  = 5.540896868127855e-5;  q1  = 2.015419291097848e-1
    q2  = -1.445310045430192e-5; q3  = -1.567047628411722e-2
    q4  = 2.464756294660119e-4;  q5  = -2.575458304732166e-7
    q6  = 5.071449842454419e-3;  q7  = -9.081985795339206e-5
    q8  = -3.635420818812898e-6; q9  = 2.249490528450555e-8
    q10 = -1.143810377431888e-3; q11 = 2.066112484281530e-5
    q12 = 7.482907137737503e-7;  q13 = 4.019321577844724e-8
    q14 = -5.755568141370501e-10; q15 = 1.120748754429459e-4
    q16 = -2.420274029674485e-6; q17 = -4.774829347564670e-8
    q18 = -4.279037686797859e-9; q19 = -2.045829202713288e-10
    q20 = 5.025109163112005e-12

    s0  = 3.432285006604888e-3;  s1  = 1.672940491817403e-1
    s2  = 2.640304401023995e-5;  s3  = 1.082267090441036e-1
    s4  = -6.296778883666940e-5; s5  = -4.542775152303671e-7
    s6  = -1.859711038699727e-1; s7  = 7.659006320303959e-4
    s8  = -4.794661268817618e-7; s9  = 8.093368602891911e-9
    s10 = 1.001140606840692e-1;  s11 = -1.038712945546608e-3
    s12 = -6.227915160991074e-6; s13 = 2.798564479737090e-8
    s14 = -1.343623657549961e-10; s15 = 1.024345179842964e-2
    s16 = 4.981135430579384e-4;  s17 = 4.466087528793912e-6
    s18 = 1.960872795577774e-8;  s19 = -2.723159418888634e-10
    s20 = 1.122200786423241e-12

    u0  = 5.180529787390576e-3;  u1  = 1.052097167201052e-3
    u2  = 3.666193708310848e-5;  u3  = 7.112223828976632e0
    u4  = -3.631366777096209e-4; u5  = -7.336295318742821e-7
    u6  = -1.576886793288888e+2; u7  = -1.840239113483083e-3
    u8  = 8.624279120240952e-6;  u9  = 1.233529799729501e-8
    u10 = 1.826482800939545e+3;  u11 = 1.633903983457674e-1
    u12 = -9.201096427222349e-5; u13 = -9.187900959754842e-8
    u14 = -1.442010369809705e-10; u15 = -8.542357182595853e+3
    u16 = -1.408635241899082e0;  u17 = 1.660164829963661e-4
    u18 = 6.797409608973845e-7;  u19 = 3.345074990451475e-10
    u20 = 8.285687652694768e-13

    x = jnp.sqrt(SP)

    # Compute initial rtx for all 4 SP ranges
    def _rtx_poly(c0_, c1_, c2_, c3_, c4_, c5_, c6_, c7_, c8_, c9_,
                   c10_, c11_, c12_, c13_, c14_, c15_, c16_, c17_, c18_, c19_, c20_,
                   x_, t68_):
        return (
            c0_ + x_ * (c1_ + c4_ * t68_ + x_ * (c3_ + c7_ * t68_ + x_ * (c6_
                  + c11_ * t68_ + x_ * (c10_ + c16_ * t68_ + x_ * c15_))))
            + t68_ * (c2_ + t68_ * (c5_ + x_ * x_ * (c12_ + x_ * c17_) + c8_ * x_
                  + t68_ * (c9_ + x_ * (c13_ + x_ * c18_) + t68_ * (c14_ + c19_ * x_ + c20_ * t68_))))
        )

    rtx_sp9   = _rtx_poly(p0,p1,p2,p3,p4,p5,p6,p7,p8,p9,p10,p11,p12,p13,p14,p15,p16,p17,p18,p19,p20,x,t68)
    rtx_sp025 = _rtx_poly(q0,q1,q2,q3,q4,q5,q6,q7,q8,q9,q10,q11,q12,q13,q14,q15,q16,q17,q18,q19,q20,x,t68)
    rtx_sp003 = _rtx_poly(s0,s1,s2,s3,s4,s5,s6,s7,s8,s9,s10,s11,s12,s13,s14,s15,s16,s17,s18,s19,s20,x,t68)
    rtx_sp0   = _rtx_poly(u0,u1,u2,u3,u4,u5,u6,u7,u8,u9,u10,u11,u12,u13,u14,u15,u16,u17,u18,u19,u20,x,t68)

    rtx = jnp.where(SP >= 9.0, rtx_sp9,
           jnp.where(SP >= 0.25, rtx_sp025,
           jnp.where(SP >= 0.003, rtx_sp003, rtx_sp0)))

    # Initial dsp_drtx
    dsp_dr = _dsp_drtx(rtx, ft68)
    sp_est = _pss78_sp(rtx, ft68)
    # Hill correction on dsp_drtx if sp_est < 2
    x4 = 400.0 * rtx * rtx
    sqrty = 10.0 * rtx
    part1 = 1.0 + x4 * (1.5 + x4)
    part2 = 1.0 + sqrty * (1.0 + sqrty * (1.0 + sqrty))
    hill_ratio = _hill_ratio_at_sp2(t)
    dsp_dr_hill = hill_ratio * (
        dsp_dr
        + _a0 * 800.0 * rtx * (1.5 + 2.0 * x4) / (part1 * part1)
        + _b0 * ft68 * (10.0 + sqrty * (20.0 + 30.0 * sqrty)) / (part2 * part2)
    )
    dsp_dr = jnp.where(sp_est < 2.0, dsp_dr_hill, dsp_dr)

    # First half-step of modified Newton-Raphson
    sp_est_hill = _apply_hill(sp_est, rtx, ft68, t)
    sp_est = jnp.where(sp_est < 2.0, sp_est_hill, sp_est)
    rtx_old = rtx
    rtx = rtx_old - (sp_est - SP) / dsp_dr

    # Mid-point derivative for second half-step
    rtxm = 0.5 * (rtx + rtx_old)
    dsp_dr = _dsp_drtx(rtxm, ft68)
    x4m = 400.0 * rtxm * rtxm
    sqrtym = 10.0 * rtxm
    part1m = 1.0 + x4m * (1.5 + x4m)
    part2m = 1.0 + sqrtym * (1.0 + sqrtym * (1.0 + sqrtym))
    dsp_dr_hillm = hill_ratio * (
        dsp_dr
        + _a0 * 800.0 * rtxm * (1.5 + 2.0 * x4m) / (part1m * part1m)
        + _b0 * ft68 * (10.0 + sqrtym * (20.0 + 30.0 * sqrtym)) / (part2m * part2m)
    )
    dsp_dr = jnp.where(sp_est < 2.0, dsp_dr_hillm, dsp_dr)

    # Complete first full iteration
    rtx = rtx_old - (sp_est - SP) / dsp_dr

    # Half-iteration: evaluate sp_est at new rtx
    sp_est = _pss78_sp(rtx, ft68)
    sp_est_hill = _apply_hill(sp_est, rtx, ft68, t)
    sp_est = jnp.where(sp_est < 2.0, sp_est_hill, sp_est)

    # Final half-step
    rtx = rtx - (sp_est - SP) / dsp_dr

    # Convert rtx → r (conductivity ratio) via quadratic solve.
    # From rt = r / (rp * rt_lc) with rp = 1 + cc/(bb + aa*r):
    #   aa*r^2 + (bb - aa*rt_lc*rt)*r - rt*rt_lc*(bb + cc) = 0
    rt = rtx * rtx
    rt_lc = _c0 + (_c1 + (_c2 + (_c3 + _c4 * t68) * t68) * t68) * t68
    aa = _d3 + _d4 * t68
    bb = 1.0 + t68 * (_d1 + _d2 * t68)
    cc = p * (_e1 + p * (_e2 + _e3 * p))
    dd = bb - aa * rt_lc * rt
    ee = rt_lc * rt * aa * (bb + cc)
    ra = jnp.sqrt(dd * dd + 4.0 * ee) - dd
    r = 0.5 * ra / aa
    return gsw_c3515 * r
