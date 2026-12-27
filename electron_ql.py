'''
Quasilinear evolution of the electron distribution with a mean temperature gradient,
Lenard-Bernstein collisions and parallel whistlers along and against the field.

Units: time 1/|Omega_e|, length d_e, velocity v_Ae; W_k = <delta B_k^2>/B_0^2.
Basis and coefficients c_nm as in emic_ql_hermite_laguerre.py (moving widths w_par, w_perp).
Immobile protons. The quasilinear operator is ql_rates_HL of the proton project
(resonant kernel, pol = +1), unchanged.

Terms in dc_nm/dt
  gradient    : -(w_par/L_T) [H_3(u)/8 - H_1(u) L_1(x)/2] F_M, equal gradients of T_par and
                T_perp, acting on the (bi-)Maxwellian part only (first order in the gradient)
  waves       : ql_rates_HL, both directions, plus the moving-basis terms
  collisions  : Lenard-Bernstein towards the ISOTROPIC temperature T = (T_par + 2 T_perp)/3.
                With the basis following T_par and T_perp this is exactly
                    dc_nm = -nu_c (n T/T_par + 2 m T/T_perp) c_nm,
                    dT_par/dt = -2 nu_c (T_par - T),  dT_perp/dt = -2 nu_c (T_perp - T).
                This differs from run_ql, whose collisions keep the anisotropy: here a
                steady state needs something to remove the anisotropy the waves create.
  zero current: the bulk drift is held at U = 0 by a uniform parallel electric field, which
                balances the momentum given by the waves (-QL_10 c_{n-1,m} shift).

  anisotropy  : optional prescribed forcing at rate G (default 0),
                    dT_perp/dt = +G T,  dT_par/dt = -2 G T,
                a linear stretching of the velocity widths: it conserves the thermal energy
                and leaves every c_nm unchanged. Without waves and for G < nu_c the steady
                state is T_par = T (1 - G/nu_c), T_perp = T (1 + G/(2 nu_c)).
                It stands for whatever maintains the anisotropy; no source is modelled.

Conservation check: beta_par + 2 beta_perp + 2 sum_k W_k varpi (dP/dvarpi)/(k d_e)^2.

Time step dt: dispersion solve and wave growth. The coefficients are sub-cycled with the
waves frozen, |lambda| dt_sub <= cfl.
'''
import os
import sys
import numpy as np
from tqdm.auto import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'Hermite_EMPC'))
from emic_ql_common import J_array, ql_rates_HL, laguerre_integrals, sigma_tau_from_HL
from emic_ql_stream import _largest_rate
from electron_dispersion import solve_whistler


def P_and_dP_modes(x, ks, sigma, tau, beta):
    '''P and dP/dvarpi for all modes at once (stable J at every Hermite order).'''
    a  = ks * np.sqrt(beta)
    N  = len(sigma) - 1
    J  = J_array((x - 1.0) / a, N + 2, zeta_switch=3.5, dps=60)
    P  = -1.0 + (J[:, :N + 1] @ sigma) / a + J[:, 1:N + 2] @ tau
    dP = -((J[:, 1:N + 2] @ sigma) / a + J[:, 2:N + 3] @ tau) / a
    return P, dP


def follow_roots(x_prev, ks, sigma, tau, beta, max_jump=0.05, max_iter=12):
    '''Newton iteration of every mode from its previous root. Returns roots and an ok flag.'''
    x, ok = x_prev.copy(), np.isfinite(x_prev)
    if not ok.any():
        return x, ok
    k, y = ks[ok], x_prev[ok].copy()
    for _ in range(max_iter):
        P, dP = P_and_dP_modes(y, k, sigma, tau, beta)
        step  = (k**2 - P) / (-dP)
        y     = y - step
        if np.nanmax(np.abs(step)) < 1e-12:
            break
    good = (np.isfinite(y) & (np.abs(step) < 1e-9) & (np.abs(y - x_prev[ok]) < max_jump)
            & (y.real > 0.0) & (y.real < 1.0))
    idx = np.nonzero(ok)[0]
    x[idx[good]] = y[good]                 # failed modes keep their last accepted root
    ok_new = np.zeros(len(ks), bool); ok_new[idx[good]] = True
    return x, ok_new


def heat_flux(c, r, beta_ratio=1.0):
    '''q_tot, q_par/2, q_perp in units of n_e T_e w_par at t = 0 (T_e = m_e w_par^2/2).'''
    scale = beta_ratio**1.5
    half_par, perp = scale * 6.0 * c[3, 0], -scale * r * c[1, 1]
    return half_par + perp, half_par, perp


def run_electrons(Kn, beta_par0, nu_c, ks, W0, T_total, dt, N=32, M=8, waves=True,
                  start='collisional', W_floor=1e-12, save_every=20, cfl=0.5, max_sub=2000,
                  desc='electrons', G_over_nu=0.0):
    '''
    Kn     : w_par/(nu_c L_T) at t = 0;   nu_c in units of |Omega_e|
    ks     : k d_e (> 0, increasing), used for both directions;  W0 : initial W_k per mode
    G_over_nu : anisotropy forcing rate G/nu_c
    start  : 'collisional' -- steady response without waves;  'maxwellian'
    Returns a dict of arrays; the last axis of the wave arrays is k, and the axis before it
    is the direction, in the order (along the heat flux, against it).
    '''
    dirs = (-1, +1)                         # T_e increases along s, heat flux along -s
    c = np.zeros((N + 1, M + 1)); c[0, 0] = 1.0
    if start == 'collisional':
        c[3, 0], c[1, 1] = -Kn / 24.0, Kn / 6.0
    n_idx = np.arange(N + 1)[:, None].astype(float)
    m_idx = np.arange(M + 1)[None, :].astype(float)
    refl  = ((-1.0) ** np.arange(N + 1))[:, None]
    I1, _ = laguerre_integrals(M)
    drive = np.zeros_like(c); drive[3, 0], drive[1, 1] = -1.0 / 8.0, 0.5
    beta, r = float(beta_par0), 1.0
    nk = len(ks)
    W  = np.full((2, nk), float(W0)) if waves else np.zeros((2, nk))
    X  = np.full((2, nk), complex(np.nan, np.nan))
    ok = np.zeros((2, nk), bool)
    if waves:
        for i, d in enumerate(dirs):
            X[i] = solve_whistler(c, r, beta, ks, direction=d)

    def zero_constraints(d):
        d[0, 0] = d[1, 0] = d[2, 0] = d[0, 1] = 0.0
        return d

    def QL(cX, beta, r):
        out = np.zeros_like(cX)
        for i, d in enumerate(dirs):
            m = ok[i]
            if not m.any():
                continue
            z = (X[i, m].real - 1.0) / (ks[m] * np.sqrt(beta))
            if d < 0:
                out += refl * ql_rates_HL(refl * cX, r, beta, ks[m], W[i, m], z)
            else:
                out += ql_rates_HL(cX, r, beta, ks[m], W[i, m], z)
        return out

    keys = ('t', 'c', 'beta_par', 'r', 'q', 'W', 'gamma', 'varpi_r', 'ok', 'wave_energy', 'n_sub')
    hist = {k: [] for k in keys}

    def save(t, n_sub):
        wave_energy = 0.0
        if waves:
            for i, d in enumerate(dirs):
                m = ok[i]
                if m.any():
                    s_, t_ = sigma_tau_from_HL(refl * c if d < 0 else c, r)
                    _, dP = P_and_dP_modes(X[i, m].real + 0j, ks[m], s_, t_, beta)
                    wave_energy += np.sum(W[i, m] * X[i, m].real * dP.real / ks[m]**2)
        vals = (t, c.copy(), beta, r, heat_flux(c, r, beta / beta_par0), W.copy(),
                np.where(ok, X.imag, np.nan), np.where(ok, X.real, np.nan), ok.copy(),
                wave_energy, n_sub)
        for k, v in zip(keys, vals):
            hist[k].append(v)

    nsteps = int(round(T_total / dt))
    t, n_sub, vec, worst = 0.0, 1, None, 0
    for step in tqdm(range(nsteps + 1), desc=desc):
        if beta <= 0 or r <= 0 or not np.all(np.isfinite(c)):
            print(f'  invalid state at t = {t:.4g}; stopping.')
            break
        if waves:
            for i, d in enumerate(dirs):
                s_, t_ = sigma_tau_from_HL(refl * c if d < 0 else c, r)
                X[i], ok[i] = follow_roots(X[i], ks, s_, t_, beta)
            worst = max(worst, int(np.sum(~ok)))
        if step % save_every == 0 or step == nsteps:
            save(t, n_sub)
        if step == nsteps:
            break

        lam = nu_c * (N + 2 * M) * 1.5
        if waves:
            lq, vec = _largest_rate(c.shape, lambda y: QL(y, beta, r), 8 if vec is None else 3, v0=vec)
            lam += 1.2 * lq
        need = int(np.ceil(lam * dt / cfl))
        if need > max_sub:
            print(f'  {need} sub-cycles needed at t = {t:.4g} (max_sub = {max_sub}); stopping.')
            break
        n_sub = max(1, need)
        h = dt / n_sub
        for _ in range(n_sub):
            q = QL(c, beta, r) if waves else np.zeros_like(c)
            shift, dpar, dperp = q[1, 0], 2.0 * q[2, 0], -0.5 * q[0, 1]
            cm1 = np.vstack((np.zeros((1, M + 1)), c[:-1]))
            cm2 = np.vstack((np.zeros((2, M + 1)), c[:-2]))
            T_par, T_perp = (1.0 + 2.0 * r) / 3.0, (1.0 + 2.0 * r) / (3.0 * r)   # T/T_par, T/T_perp
            dc = (q + Kn * nu_c * np.sqrt(beta / beta_par0) * drive
                  - shift * cm1 - dpar * (n_idx * c + 0.5 * cm2) - 2.0 * dperp * (c @ I1)
                  - nu_c * (n_idx * T_par + 2.0 * m_idx * T_perp) * c)
            c = c + h * zero_constraints(dc)
            gpar, gperp = dpar + nu_c * (T_par - 1.0), dperp + nu_c * (T_perp - 1.0)
            gpar, gperp = gpar - G_over_nu * nu_c * T_par, gperp + 0.5 * G_over_nu * nu_c * T_perp
            beta, r = beta * (1.0 + 2.0 * gpar * h), r * (1.0 + 2.0 * (gperp - gpar) * h)
        if waves:
            growth = np.where(ok, np.exp(np.clip(2.0 * X.imag * dt, -50.0, 50.0)), 1.0)
            W = np.maximum(W * growth, W_floor)
        t += dt

    out = {k: np.array(v) for k, v in hist.items()}
    out.update({'ks': np.array(ks), 'Kn': Kn, 'beta_par0': beta_par0, 'nu_c': nu_c, 'dt': dt,
                'N': N, 'M': M,
                'G_over_nu': G_over_nu})
    if waves:
        print(f'  Most modes without an accepted root at any step: {worst} of {2 * nk}')
    return out
