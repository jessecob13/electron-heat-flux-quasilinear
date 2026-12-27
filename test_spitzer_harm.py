'''
Collisional heat flux from a mean electron temperature gradient, matched to
Spitzer-Harm (singly charged ions). No waves, isotropic Maxwellian background.

Drive (T_e increasing along s, L_T = 1/|d ln T_e/ds|, parallel electric field included):
    dFbar/dt|grad = -(w_par/L_T) u (u^2 + x - 5/2) F_M
                  = -(w_par/L_T) [ H_3(u)/8 - H_1(u) L_1(x)/2 ] F_M
    so  dc_30/dt = -(w_par/L_T)/8,   dc_11/dt = +(w_par/L_T)/2.

Lenard-Bernstein collisions damp both at (n + 2m) nu_c = 3 nu_c. With
Kn_par = w_par/(nu_c L_T) the prediction is
    c_30 = -(Kn_par/24) (1 - e^{-3 nu_c t}),   c_11 = (Kn_par/6) (1 - e^{-3 nu_c t}),
    q_tot/(n_e T_e w_par) = -(5/12) Kn_par.

Spitzer-Harm: q = -3.16 (n_e T_e tau_e/m_e) dT_e/ds, tau_e = Braginskii collision time.
Equal heat fluxes require nu_c tau_e = 5/(6 x 3.16).

HOW THE DRIVE IS APPLIED (read before interpreting): run_stream has no drive term and is
not modified. It is run once per nu_c on the free decay of a perturbation with the shape
of the drive. The operator is linear and constant in time here, so the response to a
steady drive is the time integral of that decay (Duhamel). The left Riemann sum used is
identical to explicit Euler stepping with the drive switched on (one sub-cycle per step).

The heat flux is integrated over velocity from the reconstructed distribution,
not read from the coefficients.

Output: outputs/test_spitzer_harm.npz, plots/test_spitzer_harm.pdf
Run   : python3 test_spitzer_harm.py
'''
import os
import sys
import numpy as np
from numpy.polynomial.hermite import hermgauss, hermval
from numpy.polynomial.laguerre import laggauss, lagval
import matplotlib.pyplot as plt

# the solver is imported from the proton project, not copied
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'Hermite_EMPC'))
from emic_ql_stream import run_stream

plt.rcParams['text.usetex'] = True

# --- parameters (time in units of 1/|Omega_e|, velocity in units of v_Ae) ---
N, M      = 4, 2
N_hat     = 4                               # hat F_K is zero, only needs a valid shape
beta_par  = 1.0
w_par     = np.sqrt(beta_par)
gradient  = 1e-4                            # w_par/L_T, fixed
Kn_list   = [0.01, 0.03, 0.1]
nu_dt     = 0.005                           # nu_c dt
nu_T      = 5.0                             # nu_c T_total
SH_COEFF  = 3.16
nu_tau    = 5.0 / (6.0 * SH_COEFF)          # nu_c tau_e from the matching

# --- heat flux by quadrature: q_tot/(n_e T_e w_par) = int (u^2 + x) u f du dx ---
ug, wu = hermgauss(16)
xg, wx = laggauss(16)

def heat_flux(c):
    f = np.zeros((len(ug), len(xg)))
    for n in range(N + 1):
        Hn = hermval(ug, np.eye(N + 1)[n])
        for m in range(M + 1):
            f += c[n, m] * np.outer(Hn, lagval(xg, np.eye(M + 1)[m]))
    weight = (ug[:, None]**2 + xg[None, :]) * ug[:, None]
    return np.einsum('i,j,ij,ij->', wu, wx, weight, f) / np.sqrt(np.pi)

drive = np.zeros((N + 1, M + 1))            # dc/dt in units of w_par/L_T
drive[3, 0] = -1.0 / 8.0
drive[1, 1] = +1.0 / 2.0
e00 = np.zeros_like(drive); e00[0, 0] = 1.0

results = []
for Kn in Kn_list:
    nu_c = gradient / Kn
    dt   = nu_dt / nu_c
    hist = run_stream(e00 + drive, 1.0, beta_par, np.array([0.5]), np.zeros(1),
                      nu_T / nu_c, np.zeros((N_hat + 1, M + 1), complex), K=0.0,
                      dt=dt, save_every=1, nu_c=nu_c, waves=False)
    decay = np.array([h['c'] for h in hist]) - e00
    resp  = np.concatenate([np.zeros((1, N + 1, M + 1)), np.cumsum(decay, axis=0) * dt])
    c_t   = e00 + gradient * resp           # driven solution
    t     = dt * np.arange(len(c_t))
    q     = heat_flux(c_t[-1])
    results.append({'Kn': Kn, 'nu_t': nu_c * t, 'c30': c_t[:, 3, 0], 'c11': c_t[:, 1, 1], 'q': q})

# --- printout ---
print(f'\nnu_c tau_e = {nu_tau:.4f}  (matching to the coefficient {SH_COEFF})')
print(f'{"Kn_par":>8} | {"c_30":>11} {"-Kn/24":>11} | {"c_11":>11} {"Kn/6":>11} | '
      f'{"q_tot":>11} {"q_SH":>11} | {"rel. error":>10}')
for R in results:
    Kn = R['Kn']
    # w_par tau_e/L_T = Kn_par nu_c tau_e, and T_e = m_e w_par^2/2
    R['q_SH'] = -0.5 * SH_COEFF * Kn * nu_tau
    print(f'{Kn:8.3f} | {R["c30"][-1]:11.4e} {-Kn/24:11.4e} | {R["c11"][-1]:11.4e} {Kn/6:11.4e} | '
          f'{R["q"]:11.4e} {R["q_SH"]:11.4e} | {abs(R["q"]/R["q_SH"] - 1):10.2e}')
print('q_tot and q_SH in units of n_e T_e w_par')

# --- figure ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.0))
kk = np.geomspace(0.5 * Kn_list[0], 2.0 * Kn_list[-1], 50)
ax1.loglog(kk, 0.5 * SH_COEFF * nu_tau * kk, 'k-', lw=1.3, label=r"Spitzer--H\"arm")
ax1.loglog(Kn_list, [-R['q'] for R in results], 'o', color='C3', ms=7, mfc='none', mew=1.6,
           label=r'Hermite--Laguerre')
ax1.set_xlabel(r'$\mathrm{Kn}_\parallel = w_\parallel/(\nu_c L_T)$')
ax1.set_ylabel(r'$-q_{\rm tot}/(n_e T_e w_\parallel)$')
ax1.set_title(rf'$\nu_c\tau_e = {nu_tau:.3f}$')
ax1.legend(fontsize=9)

R = results[1]
ax2.plot(R['nu_t'], R['c30'] / (-R['Kn'] / 24), 'C0-', lw=2.5,
         label=r'$c_{30}/(-\mathrm{Kn}_\parallel/24)$')
ax2.plot(R['nu_t'], R['c11'] / (R['Kn'] / 6), 'C1--', lw=1.8,
         label=r'$c_{11}/(\mathrm{Kn}_\parallel/6)$')
ax2.plot(R['nu_t'], 1 - np.exp(-3 * R['nu_t']), 'k:', lw=1.3, label=r'$1 - e^{-3\nu_c t}$')
ax2.set_xlabel(r'$\nu_c t$')
ax2.set_ylabel(r'coefficient / predicted steady value')
ax2.set_title(rf'$\mathrm{{Kn}}_\parallel = {R["Kn"]:g}$')
ax2.legend(fontsize=9)
fig.tight_layout()

os.makedirs(os.path.join(HERE, 'outputs'), exist_ok=True)
os.makedirs(os.path.join(HERE, 'plots'), exist_ok=True)
np.savez(os.path.join(HERE, 'outputs', 'test_spitzer_harm.npz'), Kn=Kn_list, nu_tau=nu_tau,
         q=[R['q'] for R in results], q_SH=[R['q_SH'] for R in results],
         nu_t=results[1]['nu_t'], c30=results[1]['c30'], c11=results[1]['c11'])
fig.savefig(os.path.join(HERE, 'plots', 'test_spitzer_harm.pdf'))
print('Saved: outputs/test_spitzer_harm.npz, plots/test_spitzer_harm.pdf')
