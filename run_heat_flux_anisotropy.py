'''
Do anisotropy-driven parallel whistlers (T_perp > T_par) reduce the heat flux?

A prescribed forcing at rate G maintains the anisotropy: dT_perp/dt = G T, dT_par/dt = -2 G T.
Runs: G/nu_c in G_list with whistlers in both directions, and one control without waves.

READ BEFORE INTERPRETING
  * G is imposed. The result is the heat flux for a given forcing, not a prediction of the
    anisotropy or of its source.
  * The forcing changes the heat flux even without waves, because it lowers T_par. With
    g = G/nu_c < 1 the wave-free steady state is
      q_tot/q_SH = (12/5) { (1-g)^3/4 + (1-g)(1+g/2)/2 / [1/(1-g) + 2/(1+g/2)] },
    used to check the control. q_SH is always that of the isotropic temperature T.
  * nu_c/|Omega_e| is far larger than in the solar wind.
  * The gradient drive is first order in the gradient (see electron_ql.py).

Settings tied to the time step: number of steps = nu_T/(nu_c dt), snapshots every
save_every steps. Lowering nu_c lengthens the runs in proportion.

Output: outputs/heat_flux_anisotropy_*.npz, plots/heat_flux_anisotropy_*.pdf
Run   : python3 run_heat_flux_anisotropy.py
'''
import os
import numpy as np
from numpy.polynomial.hermite import hermval
from scipy.optimize import brentq
import matplotlib.pyplot as plt

from electron_ql import run_electrons, HERE

plt.rcParams['text.usetex'] = True

# --- parameters ---
Kn, beta_par = 0.1, 5.0
G_list = [0.0, 0.5, 2.0]         # G/nu_c, with waves
G_ctrl = 0.5                     # G/nu_c, without waves (must be < 1)
nu_c   = 1e-4                    # nu_c/|Omega_e|
nu_T   = 4.0                     # nu_c T_total
dt     = 20.0                    # in 1/|Omega_e|
N, M   = 32, 8
n_k    = 80
z_max, z_min = 4.0, 0.5          # range of |zeta_r| covered (cold estimate)
W0     = 1e-10
save_every = 20

zs = np.linspace(z_max, z_min, n_k)
ks = np.array([brentq(lambda k: k * (1 + k**2) * np.sqrt(beta_par) - 1.0 / z, 0.0, 50.0) for z in zs])
q_SH = -5.0 / 12.0 * Kn
u  = np.linspace(-7.0, 7.0, 2801)
du = u[1] - u[0]


def heat_flux_density(run, i):
    '''dq_tot/du in units of n_e T_e w_par(t=0), Maxwellian part subtracted.'''
    d = run['c'][i].copy(); d[0, 0] -= 1.0
    r = run['r'][i]
    return ((run['beta_par'][i] / beta_par)**1.5 * np.exp(-u**2) / np.sqrt(np.pi)
            * (u**3 * hermval(u, d[:, 0]) + r * u * hermval(u, d[:, 0] - d[:, 1])))


def wave_mean_resonance(run, i, side):
    '''W-weighted mean and 5-95 per cent range of |zeta_r|.'''
    ok = run['ok'][i, side]
    W  = np.where(ok, run['W'][i, side], 0.0)
    z  = (1.0 - np.nan_to_num(run['varpi_r'][i, side])) / (ks * np.sqrt(run['beta_par'][i]))
    s  = np.argsort(z); cw = np.cumsum(W[s]) / W.sum()
    return np.sum(W * z) / W.sum(), np.interp(0.05, cw, z[s]), np.interp(0.95, cw, z[s])


# --- runs ---
ctrl = run_electrons(Kn, beta_par, nu_c, ks, 0.0, nu_T / nu_c, dt, N, M, waves=False,
                     start='collisional', save_every=save_every, G_over_nu=G_ctrl,
                     desc=f'no waves, G/nu_c = {G_ctrl:g}')
runs = [run_electrons(Kn, beta_par, nu_c, ks, W0, nu_T / nu_c, dt, N, M, waves=True,
                      start='collisional', save_every=save_every, G_over_nu=g,
                      desc=f'whistlers, G/nu_c = {g:g}') for g in G_list]

# --- printout ---
print(f'\nKn_par = {Kn:g}, beta_par(0) = {beta_par:g}, nu_c/|Omega_e| = {nu_c:g}, N = {N}, M = {M}')
g = G_ctrl
q_nw = 2.4 * ((1 - g)**3 / 4 + (1 - g) * (1 + g / 2) / 2 / (1 / (1 - g) + 2 / (1 + g / 2)))
print(f'control without waves, G/nu_c = {g:g}: q_tot/q_SH = {ctrl["q"][-1, 0] / q_SH:.4f} '
      f'(exact {q_nw:.4f}), T_perp/T_par = {ctrl["r"][-1]:.4f} (exact {(1 + g / 2) / (1 - g):.4f})')
for R in runs:
    tn = nu_c * R['t']; q = R['q'][:, 0] / q_SH; Wt = R['W'].sum(axis=2)
    print(f'\nwith whistlers, G/nu_c = {R["G_over_nu"]:g}')
    print(f'{"nu_c t":>7} | {"q_tot/q_SH":>10} | {"T_perp/T_par":>12} | {"sum W along":>11} | '
          f'{"sum W against":>13} | {"max gamma":>10} | {"sub-cycles":>10}')
    for i in np.unique(np.linspace(0, len(tn) - 1, 9).astype(int)):
        print(f'{tn[i]:7.2f} | {q[i]:10.4f} | {R["r"][i]:12.5f} | {Wt[i, 0]:11.3e} | {Wt[i, 1]:13.3e} | '
              f'{np.nanmax(R["gamma"][i]):10.2e} | {R["n_sub"][i]:10d}')
    last = tn >= tn[-1] - 1.0
    dens = heat_flux_density(R, -1)
    print(f'  last collision time: mean q_tot/q_SH = {q[last].mean():.4f}, '
          f'range {q[last].min():.4f} to {q[last].max():.4f}')
    print(f'  share of q_SH at the end: u < 0 (along the heat flux) {np.sum(dens[u < 0]) * du / q_SH:.4f}, '
          f'u > 0 {np.sum(dens[u > 0]) * du / q_SH:.4f}')
    for side, name in enumerate(('along', 'against')):
        a, b, d = wave_mean_resonance(R, -1, side)
        print(f'  waves {name:>7} the heat flux: |zeta_r| mean {a:.2f}, 5-95 per cent {b:.2f} to {d:.2f}')
    E, Ew = R['beta_par'] * (1 + 2 * R['r']), 2 * R['wave_energy']
    print(f'  energy: largest wave part {Ew.max():.2e}, largest error of the total '
          f'{np.max(np.abs(E + Ew - E[0] - Ew[0])):.2e}')
    lognorm = np.array([0.5 * (n * np.log(2.0) + np.sum(np.log(np.arange(1, n + 1)))) for n in range(N + 1)])
    cN = np.abs(R['c'][-1]) * np.exp(lognorm)[:, None]; cN[0, 0] = 0.0
    print(f'  truncation: max over n >= {N - 3}: {cN[N - 3:].max():.1e}, max over m = {M}: '
          f'{cN[:, M].max():.1e}, largest shape coefficient {cN.max():.1e}')
    f0 = hermval(u, R['c'][-1][:, 0]); neg = np.abs(u[f0 < 0])
    print(f'  F_0 first negative at |u| = {neg.min() if len(neg) else np.inf:.2f}')

# --- figure ---
fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.2))
cols = ['C0', 'C1', 'C3']
lab  = lambda R: rf'whistlers, $G/\nu_c = {R["G_over_nu"]:g}$'
ax = axs[0, 0]
ax.plot(nu_c * ctrl['t'], ctrl['q'][:, 0] / q_SH, 'k--', lw=1.3, label=rf'no waves, $G/\nu_c = {G_ctrl:g}$')
for R, c in zip(runs, cols):
    ax.plot(nu_c * R['t'], R['q'][:, 0] / q_SH, color=c, lw=1.8, label=lab(R))
ax.set_xlabel(r'$\nu_c t$'); ax.set_ylabel(r'$q_{\rm tot}/q_{\rm SH}$'); ax.set_ylim(0, 1.1)
ax.set_title(rf'$\mathrm{{Kn}}_\parallel = w_\parallel/(\nu_c L_T) = {Kn:g}$, '
             rf'$\beta_{{\parallel e}}(t=0) = {beta_par:g}$, $\nu_c/|\Omega_e| = 10^{{{np.log10(nu_c):.0f}}}$')
ax.legend(fontsize=9)

ax = axs[0, 1]
ax.plot(nu_c * ctrl['t'], ctrl['r'], 'k--', lw=1.3)
for R, c in zip(runs, cols):
    ax.plot(nu_c * R['t'], R['r'], color=c, lw=1.8)
ax.set_xlabel(r'$\nu_c t$'); ax.set_ylabel(r'$T_{\perp e}/T_{\parallel e}$')
ax.set_title(r'forcing: $\mathrm{d}T_{\perp e}/\mathrm{d}t = G T_e$, $\mathrm{d}T_{\parallel e}/\mathrm{d}t = -2GT_e$')

ax = axs[1, 0]
for R, c in zip(runs, cols):
    Wt = R['W'].sum(axis=2)
    ax.semilogy(nu_c * R['t'], Wt[:, 0], color=c, lw=1.8)
    ax.semilogy(nu_c * R['t'], Wt[:, 1], color=c, lw=1.5, ls=':')
ax.set_xlabel(r'$\nu_c t$'); ax.set_ylabel(r'$\sum_k W_k = \sum_k \langle\delta B_k^2\rangle/B_0^2$')
ax.set_title('solid: along the heat flux; dotted: against it')

ax = axs[1, 1]
ax.plot(u, -heat_flux_density(runs[0], 0), 'k:', lw=1.3, label='start')
for R, c in zip(runs, cols):
    ax.plot(u, -heat_flux_density(R, -1), color=c, lw=1.6, label=lab(R) + ', end')
ax.axhline(0.0, color='0.6', lw=0.8); ax.axvline(0.0, color='0.6', lw=0.8)
ax.set_xlim(-4, 4)
ax.set_xlabel(r'$u = v_\parallel/w_\parallel$ \quad ($u<0$: electrons moving along the heat flux)')
ax.set_ylabel(r'$-\mathrm{d}q_{\rm tot}/\mathrm{d}u \;/\; (n_e T_e w_\parallel)$')
ax.set_title('Maxwellian part subtracted'); ax.legend(fontsize=8)
fig.tight_layout()

tag = f'heat_flux_anisotropy_Kn{Kn:g}_beta{beta_par:g}_nu{nu_c:g}'
data = {'q_SH': q_SH, 'G_list': G_list, 'G_control': G_ctrl}
data.update({'control_' + k: v for k, v in ctrl.items()})
for j, R in enumerate(runs):
    data.update({f'run{j}_{k}': v for k, v in R.items()})
np.savez(os.path.join(HERE, 'outputs', tag + '.npz'), **data)
fig.savefig(os.path.join(HERE, 'plots', tag + '.pdf'))
print(f'\nSaved: outputs/{tag}.npz, plots/{tag}.pdf')
