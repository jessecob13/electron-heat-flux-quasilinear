'''
Dispersion relation of parallel right-hand (whistler) waves for an electron
Hermite-Laguerre distribution.

Normalisation: time 1/|Omega_e|, length d_e = c/omega_pe, velocity v_Ae = d_e |Omega_e|,
    varpi = omega/|Omega_e| (complex),  k d_e,  beta_par = w_par^2/v_Ae^2,
    a = k d_e sqrt(beta_par),  zeta = (varpi - 1)/a,  r = T_perp/T_par.

Dispersion relation (displacement current neglected, zero electron bulk drift):
    D = (k d_e)^2 - P(varpi) + mu varpi/(varpi + mu) = 0
    P = -1 + sum_n [ c_n0 J_n(zeta)/a + (r/2)(c_n0 - c_n1) J_{n+1}(zeta) ]
P is the same function as in the proton code (P_and_dP_FG with pol = +1); only the
cold background species changes:
    mu = 0           immobile protons
    mu = m_e/m_p     cold mobile protons

direction = +1 (along the field) or -1 (against it). As in run_ql, the -1 waves are the
+1 waves of the reflected distribution, c_nm -> (-1)^n c_nm.
'''
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'Hermite_EMPC'))
from emic_ql_common import build_J, J_array, sigma_tau_from_HL

MU_PROTON = 1.0 / 1836.15267

# |zeta| above which J_array uses high precision. Double-precision recursion loses digits
# as ~ 1e-16 (2|zeta|)^n, harmless for the few Hermite orders of the heat-flux
# distribution (N = 3); return this to 3.5 for distributions with many orders.
ZETA_SWITCH = 8.0


def cold_whistler(k, mu=0.0):
    '''Cold right-hand branch: (k d_e)^2 = varpi/(1 - varpi) - mu varpi/(varpi + mu).'''
    k2 = np.asarray(k, float)**2
    b  = k2 * (1.0 - mu)
    qa = 1.0 + mu + k2
    return (b + np.sqrt(b**2 + 4.0 * qa * k2 * mu)) / (2.0 * qa)


def P_and_dP(varpi, k, sigma, tau, beta):
    a    = k * np.sqrt(beta)
    zeta = (varpi - 1.0) / a
    used = np.nonzero((sigma != 0.0) | (tau != 0.0))[0]
    N    = int(used[-1])
    # J_0 .. J_{N+2}: double precision suffices for N = 0; otherwise the stable version
    J    = build_J(zeta, 1) if N == 0 else J_array(zeta, N + 2, zeta_switch=ZETA_SWITCH)[0]
    s, t, n = sigma[:N + 1], tau[:N + 1], np.arange(N + 1)
    P  = -1.0 + np.sum(s * J[n] / a + t * J[n + 1])
    dP = -np.sum(s * J[n + 1] / a + t * J[n + 2]) / a
    return P, dP


def D_and_dD(varpi, k, sigma, tau, beta, mu):
    P, dP = P_and_dP(varpi, k, sigma, tau, beta)
    D, dD = k**2 - P, -dP
    if mu > 0.0:
        D  += mu * varpi / (varpi + mu)
        dD += mu**2 / (varpi + mu)**2
    return D, dD


def newton_root(guess, k, sigma, tau, beta, mu, max_iter=50, step_tol=1e-14, resid_tol=1e-11):
    '''Complex Newton iteration; returns nan if it does not converge.'''
    x = complex(guess)
    for _ in range(max_iter):
        D, dD = D_and_dD(x, k, sigma, tau, beta, mu)
        if not np.isfinite(D) or not np.isfinite(dD) or dD == 0.0:
            return complex(np.nan, np.nan)
        step = D / dD
        x -= step
        if abs(step) < step_tol:
            break
    D, _ = D_and_dD(x, k, sigma, tau, beta, mu)
    return x if np.isfinite(D) and abs(D) < resid_tol else complex(np.nan, np.nan)


def solve_whistler(c, r, beta, ks, mu=0.0, direction=1):
    '''
    Follow the whistler branch from the smallest to the largest wavenumber in ks
    (increasing). The first mode starts from the cold frequency; later modes start from
    the linear extrapolation of the last two accepted roots. A root is accepted if
    0 < Re varpi < 1 and it lies close to its starting guess.
    Returns the complex varpi for each k (nan where no root was accepted).
    '''
    c = np.atleast_2d(np.asarray(c, float))
    if direction < 0:
        c = ((-1.0) ** np.arange(c.shape[0]))[:, None] * c
    sigma, tau = sigma_tau_from_HL(c, r)
    out, found = np.full(len(ks), complex(np.nan, np.nan)), []
    for i, k in enumerate(ks):
        if len(found) >= 2:
            (k1, x1), (k2, x2) = found[-1], found[-2]
            guess = x1 + (x1 - x2) / (k1 - k2) * (k - k1)
            jump  = 0.02 + 2.0 * abs(x1 - x2)
        elif found:
            guess = found[-1][1] + cold_whistler(k, mu) - cold_whistler(found[-1][0], mu)
            jump  = 0.05
        else:
            guess, jump = cold_whistler(k, mu), 0.1
        x = newton_root(guess, k, sigma, tau, beta, mu)
        if np.isfinite(x) and 0.0 < x.real < 1.0 and abs(x - guess) < jump:
            out[i] = x
            found.append((k, x))
    return out
