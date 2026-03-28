"""Temperature conversion functions (TEOS-10).

Transcribed from c_reference/gsw_oceanographic_toolbox.c (GSW-TEOS-10 V3.05).
"""

from __future__ import annotations

import jax.numpy as jnp

from ._constants import gsw_sfac, gsw_cp0, gsw_t0, gsw_sso, gsw_ups
from ._gibbs import gibbs


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _entropy_part(sa, t, p):
    """Entropy minus the terms that are a function of only SA.

    Transcribed from gsw_entropy_part (C lines 2626-2679).
    """
    x2 = gsw_sfac * sa
    x = jnp.sqrt(x2)
    y = t * 0.025
    z = p * 1e-4

    g03 = (
        z * (-270.983805184062
             + z * (776.153611613101
                    + z * (-196.51255088122
                           + (28.9796526294175 - 2.13290083518327 * z) * z)))
        + y * (-24715.571866078
               + z * (2910.0729080936
                      + z * (-1513.116771538718
                             + z * (546.959324647056
                                    + z * (-111.1208127634436
                                           + 8.68841343834394 * z))))
               + y * (2210.2236124548363
                      + z * (-2017.52334943521
                             + z * (1498.081172457456
                                    + z * (-718.6359919632359
                                           + (146.4037555781616
                                              - 4.9892131862671505 * z) * z)))
                      + y * (-592.743745734632
                             + z * (1591.873781627888
                                    + z * (-1207.261522487504
                                           + (608.785486935364
                                              - 105.4993508931208 * z) * z))
                             + y * (290.12956292128547
                                    + z * (-973.091553087975
                                           + z * (602.603274510125
                                                  + z * (-276.361526170076
                                                         + 32.40953340386105 * z)))
                                    + y * (-113.90630790850321
                                           + y * (21.35571525415769
                                                  - 67.41756835751434 * z)
                                           + z * (381.06836198507096
                                                  + z * (-133.7383902842754
                                                         + 49.023632509086724 * z))))))))

    g08 = x2 * (
        z * (729.116529735046
             + z * (-343.956902961561
                    + z * (124.687671116248
                           + z * (-31.656964386073 + 7.04658803315449 * z))))
        + x * (
            x * (y * (-137.1145018408982
                      + y * (148.10030845687618
                             + y * (-68.5590309679152 + 12.4848504784754 * y)))
                 - 22.6683558512829 * z)
            + z * (-175.292041186547
                   + (83.1923927801819 - 29.483064349429 * z) * z)
            + y * (-86.1329351956084
                   + z * (766.116132004952
                          + z * (-108.3834525034224 + 51.2796974779828 * z))
                   + y * (-30.0682112585625 - 1380.9597954037708 * z
                          + y * (3.50240264723578 + 938.26075044542 * z)))
        )
        + y * (1760.062705994408
               + y * (-675.802947790203
                      + y * (365.7041791005036
                             + y * (-108.30162043765552 + 12.78101825083098 * y)
                             + z * (-1190.914967948748
                                    + (298.904564555024
                                       - 145.9491676006352 * z) * z))
                      + z * (2082.7344423998043
                             + z * (-614.668925894709
                                    + (340.685093521782
                                       - 33.3848202979239 * z) * z)))
               + z * (-1721.528607567954
                      + z * (674.819060538734
                             + z * (-356.629112415276
                                    + (88.4080716616
                                       - 15.84003094423364 * z) * z))))
    )

    return -(g03 + g08) * 0.025


def _entropy_part_zerop(sa, pt0):
    """Entropy part evaluated at p=0 (reference pressure).

    Transcribed from gsw_entropy_part_zerop (C lines 2694-2716).
    """
    x2 = gsw_sfac * sa
    x = jnp.sqrt(x2)
    y = pt0 * 0.025

    g03 = y * (
        -24715.571866078
        + y * (2210.2236124548363
               + y * (-592.743745734632
                      + y * (290.12956292128547
                             + y * (-113.90630790850321
                                    + y * 21.35571525415769))))
    )

    g08 = x2 * (
        x * (x * (y * (-137.1145018408982
                       + y * (148.10030845687618
                              + y * (-68.5590309679152
                                     + 12.4848504784754 * y))))
             + y * (-86.1329351956084
                    + y * (-30.0682112585625
                           + y * 3.50240264723578)))
        + y * (1760.062705994408
               + y * (-675.802947790203
                      + y * (365.7041791005036
                             + y * (-108.30162043765552
                                    + 12.78101825083098 * y))))
    )

    return -(g03 + g08) * 0.025


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def pt_from_t(SA, t, p, p_ref):
    """Potential temperature from in-situ temperature.

    Calculates potential temperature with the general reference pressure,
    p_ref, from in-situ temperature, t.

    Parameters
    ----------
    SA : array-like
        Absolute Salinity [g/kg]
    t : array-like
        In-situ temperature (ITS-90) [deg C]
    p : array-like
        Sea pressure [dbar]
    p_ref : array-like
        Reference pressure [dbar]

    Returns
    -------
    pt : jax array
        Potential temperature [deg C] with reference pressure p_ref

    References
    ----------
    McDougall, T.J., D.R. Jackett, D.G. Wright and R. Feistel, 2003:
    Accurate and computationally efficient algorithms for potential
    temperature and density of seawater. J. Atmosph. Ocean. Tech., 20,
    pp. 730-741.

    Transcribed from gsw_pt_from_t (C lines 7588-7616).
    """
    s1 = SA / gsw_ups

    # First-order polynomial initial estimate
    pt = t + (p - p_ref) * (
        8.65483913395442e-6
        - s1 * 1.41636299744881e-6
        - (p + p_ref) * 7.38286467135737e-9
        + t * (
            -8.38241357039698e-6
            + s1 * 2.83933368585534e-8
            + t * 1.77803965218656e-8
            + (p + p_ref) * 1.71155619208233e-10
        )
    )

    dentropy_dt = gsw_cp0 / ((gsw_t0 + pt) * (1.0 - 0.05 * (1.0 - SA / gsw_sso)))
    true_entropy_part = _entropy_part(SA, t, p)

    # 2 Newton-Raphson iterations (unrolled — safe for JAX tracing)
    for _ in range(2):
        pt_old = pt
        dentropy = _entropy_part(SA, pt_old, p_ref) - true_entropy_part
        pt = pt_old - dentropy / dentropy_dt
        ptm = 0.5 * (pt + pt_old)
        dentropy_dt = -gibbs(0, 2, 0, SA, ptm, p_ref)
        pt = pt_old - dentropy / dentropy_dt

    return pt


def CT_from_pt(SA, pt0):
    """Conservative Temperature from potential temperature.

    Parameters
    ----------
    SA : array-like
        Absolute Salinity [g/kg]
    pt0 : array-like
        Potential temperature [deg C] with reference pressure of 0 dbar

    Returns
    -------
    CT : jax array
        Conservative Temperature [deg C]

    Transcribed from gsw_ct_from_pt (C lines 1446-1472).
    """
    x2 = gsw_sfac * SA
    x = jnp.sqrt(x2)
    y = pt0 * 0.025

    pot_enthalpy = (
        61.01362420681071
        + y * (168776.46138048015
               + y * (-2735.2785605119625
                      + y * (2574.2164453821433
                             + y * (-1536.6644434977543
                                    + y * (545.7340497931629
                                           + (-50.91091728474331
                                              - 18.30489878927802 * y) * y)))))
        + x2 * (268.5520265845071
                + y * (-12019.028203559312
                       + y * (3734.858026725145
                              + y * (-2046.7671145057618
                                     + y * (465.28655623826234
                                            + (-0.6370820302376359
                                               - 10.650848542359153 * y) * y))))
                + x * (937.2099110620707
                       + y * (588.1802812170108
                              + y * (248.39476522971285
                                     + (-3.871557904936333
                                        - 2.6268019854268356 * y) * y))
                       + x * (-1687.914374187449
                              + x * (246.9598888781377
                                     + x * (123.59576582457964
                                            - 48.5891069025409 * x))
                              + y * (936.3206544460336
                                     + y * (-942.7827304544439
                                            + y * (369.4389437509002
                                                   + (-33.83664947895248
                                                      - 9.987880382780322 * y) * y))))))
    )

    return pot_enthalpy / gsw_cp0


def CT_from_t(SA, t, p):
    """Conservative Temperature from in-situ temperature.

    Parameters
    ----------
    SA : array-like
        Absolute Salinity [g/kg]
    t : array-like
        In-situ temperature (ITS-90) [deg C]
    p : array-like
        Sea pressure [dbar]

    Returns
    -------
    CT : jax array
        Conservative Temperature [deg C]

    Transcribed from gsw_ct_from_t (C lines 1642-1648).
    """
    return CT_from_pt(SA, pt_from_t(SA, t, p, 0.0))


def pt_from_CT(SA, CT):
    """Potential temperature from Conservative Temperature.

    Parameters
    ----------
    SA : array-like
        Absolute Salinity [g/kg]
    CT : array-like
        Conservative Temperature [deg C]

    Returns
    -------
    pt0 : jax array
        Potential temperature [deg C] with reference pressure of 0 dbar

    Transcribed from gsw_pt_from_ct (C lines 7318-7362).
    """
    a0 = -1.446013646344788e-2
    a1 = -3.305308995852924e-3
    a2 =  1.062415929128982e-4
    a3 =  9.477566673794488e-1
    a4 =  2.166591947736613e-3
    a5 =  3.828842955039902e-3
    b0 =  1.000000000000000e0
    b1 =  6.506097115635800e-4
    b2 =  3.830289486850898e-3
    b3 =  1.247811760368034e-6

    s1 = SA / gsw_ups

    a5ct = a5 * CT
    b3ct = b3 * CT

    ct_factor = a3 + a4 * s1 + a5ct
    pt_num = a0 + s1 * (a1 + a2 * s1) + CT * ct_factor
    pt_recden = 1.0 / (b0 + b1 * s1 + CT * (b2 + b3ct))
    pt = pt_num * pt_recden

    dpt_dct = pt_recden * (ct_factor + a5ct - (b2 + b3ct + b3ct) * pt)

    # 1.5 Newton-Raphson iterations (unrolled — safe for JAX tracing)
    ct_diff = CT_from_pt(SA, pt) - CT
    pt_old = pt
    pt = pt_old - ct_diff * dpt_dct
    ptm = 0.5 * (pt + pt_old)

    dpt_dct = -gsw_cp0 / ((ptm + gsw_t0) * gibbs(0, 2, 0, SA, ptm, 0.0))

    pt = pt_old - ct_diff * dpt_dct
    ct_diff = CT_from_pt(SA, pt) - CT
    pt_old = pt
    return pt_old - ct_diff * dpt_dct


def pt0_from_t(SA, t, p):
    """Potential temperature with reference pressure of 0 dbar.

    Parameters
    ----------
    SA : array-like
        Absolute Salinity [g/kg]
    t : array-like
        In-situ temperature (ITS-90) [deg C]
    p : array-like
        Sea pressure [dbar]

    Returns
    -------
    pt0 : jax array
        Potential temperature [deg C] with reference pressure of 0 dbar

    Transcribed from gsw_pt0_from_t (C lines 7318-7362).
    """
    return pt_from_t(SA, t, p, 0.0)


def t_from_CT(SA, CT, p):
    """In-situ temperature from Conservative Temperature.

    Parameters
    ----------
    SA : array-like
        Absolute Salinity [g/kg]
    CT : array-like
        Conservative Temperature [deg C]
    p : array-like
        Sea pressure [dbar]

    Returns
    -------
    t : jax array
        In-situ temperature (ITS-90) [deg C]

    Transcribed from gsw_t_from_ct (C lines 11274-11280).
    """
    return pt_from_t(SA, pt_from_CT(SA, CT), 0.0, p)
