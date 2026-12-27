'''
One case: does scattering by self-generated parallel whistlers reduce the heat flux below
the Spitzer-Harm value?

READ BEFORE INTERPRETING
  * nu_c/|Omega_e| is far larger than in the solar wind (otherwise the run is not feasible).
    The steady heat flux must be shown not to depend on it before it is used.
  * The first-order distribution is negative beyond a few thermal speeds on the side
    moving against the heat flux. The printout gives that speed at the start and the end;
    waves resonant beyond it are not physical.
  * The control run (no waves) starts from a Maxwellian and must reach q_tot = q_SH.

Settings tied to the time step: T_total = nu_T/nu_c, number of steps = T_total/dt,
snapshot spacing = save_every * dt. Lowering nu_c lengthens the run in proportion.

Output: outputs/heat_flux_single_*.npz, plots/heat_flux_single_*.pdf
Run   : python3 run_heat_flux_single.py
'''
import os
import numpy as np
from numpy.polynomial.hermite import hermval
from scipy.optimize import brentq
import matplotlib.pyplot as plt

from electron_ql import run_electrons, HERE

plt.rcParams['text.usetex'] = True

# --- parameters ---
Kn, beta_par = 0.2, 5.0
nu_c   = 1e-4                    # nu_c/|Omega_e|
nu_T   = 4.0                     # nu_c T_total
dt     = 20.0                    # in 1/|Omega_e|
N, M   = 32, 8
n_k    = 64
z_max, z_min = 4.0, 1.0          # range of |zeta_r| covered (cold estimate)
W0     = 1e-10                   # initial W_k per mode
save_every = 20

zs = np.linspace(z_max, z_min, n_k)
ks = np.array([brentq(lambda k: k * (1 + k**2) * np.sqrt(beta_par) - 1.0 / z, 0.0, 50.0) for z in zs])
q_SH = -5.0 / 12.0 * Kn

ctrl = run_electrons(Kn, beta_par, nu_c, ks, 0.0, nu_T / nu_c, dt, N, M, waves=False,
                     start='maxwellian', save_every=save_every, desc='control, no waves')
run  = run_electrons(Kn, beta_par, nu_c, ks, W0, nu_T / nu_c, dt, N, M, waves=True,
                     start='collisional', save_every=save_every, desc='with whistlers')

# --- velocity-resolved quantities ---
u = np.linspace(-4.0, 4.0, 801)

def reduced_ratio(c):
    '''F_0(u) divided by the Maxwellian of the basis, F_0 = int f d^2v_perp.'''
    return hermval(u, c[:, 0])

def heat_flux_density(c, r):
    '''d q_tot/du without the Maxwellian part (which is odd and integrates to zero).'''
    d = c.copy(); d[0, 0] -= 1.0
    return np.exp(-u**2) / np.sqrt(np.pi) * (u**3 * hermval(u, d[:, 0])
                                             + r * u * hermval(u, d[:, 0] - d[:, 1]))

def first_negative(c):
    '''Smallest |u| at which F_0 < 0, for u > 0 (against the heat flux) and u < 0.'''
    f = reduced_ratio(c)
    p, m = u[(f < 0) & (u > 0)], u[(f < 0) & (u < 0)]
    return (p.min() if len(p) else np.inf), (-m.max() if len(m) else np.inf)

# --- printout ---
q    = run['q'][:, 0]
tn   = nu_c * run['t']
Wtot = run['W'].sum(axis=2)
E    = run['beta_par'] * (1.0 + 2.0 * run['r'])
Ew   = 2.0 * run['wave_energy']
last = tn >= tn[-1] - 1.0
print(f'\nKn_par = {Kn:g}, beta_par = {beta_par:g}, nu_c/|Omega_e| = {nu_c:g}, N = {N}, M = {M}')
print(f'control: q_tot/q_SH at the end = {ctrl["q"][-1, 0] / q_SH:.6f}')
print(f'{"nu_c t":>7} | {"q_tot/q_SH":>10} | {"T_perp/T_par":>12} | {"sum W along":>11} | '
      f'{"sum W against":>13} | {"max gamma":>10} | {"sub-cycles":>10}')
for i in np.unique(np.linspace(0, len(tn) - 1, 13).astype(int)):
    print(f'{tn[i]:7.2f} | {q[i] / q_SH:10.4f} | {run["r"][i]:12.5f} | {Wtot[i, 0]:11.3e} | '
          f'{Wtot[i, 1]:13.3e} | {np.nanmax(run["gamma"][i]):10.2e} | {run["n_sub"][i]:10d}')
print(f'last collision time: q_tot/q_SH = {np.mean(q[last]) / q_SH:.4f}, '
      f'range {np.min(q[last] / q_SH):.4f} to {np.max(q[last] / q_SH):.4f}')
print(f'energy: largest wave part {np.max(Ew):.3e}, largest error of the total '
      f'{np.max(np.abs(E + Ew - E[0] - Ew[0])):.3e}  (total {E[0]:.3g})')
for name, c in (('start', run['c'][0]), ('end', run['c'][-1])):
    a, b = first_negative(c)
    print(f'{name:>5}: F_0 first negative at |u| = {a:.2f} (against the heat flux), {b:.2f} (along it)'
          f'  [inf: positive for |u| <= 4]')
cN = np.abs(run['c'][-1]) * np.exp(0.5 * np.array([n * np.log(2.0) + sum(np.log(np.arange(1, n + 1)))
                                                  for n in range(N + 1)]))[:, None]
print(f'truncation (normalised coefficients, end): max over n >= {N - 3}: {cN[N - 3:].max():.1e}, '
      f'max over m = {M}: {cN[:, M].max():.1e}, largest shape coefficient {np.max(cN[1:]):.1e}')

# --- figure ---
fig, axs = plt.subplots(2, 2, figsize=(11.0, 8.0))
ax = axs[0, 0]
ax.plot(nu_c * ctrl['t'], ctrl['q'][:, 0] / q_SH, 'k--', lw=1.3, label='no waves, from a Maxwellian')
ax.plot(tn, q / q_SH, 'C3-', lw=1.8, label='with whistlers')
ax.set_xlabel(r'$\nu_c t$'); ax.set_ylabel(r'$q_{\rm tot}/q_{\rm SH}$')
ax.set_ylim(0, 1.1); ax.legend(fontsize=9)
ax.set_title(rf'$\mathrm{{Kn}}_\parallel = w_\parallel/(\nu_c L_T) = {Kn:g}$, '
             rf'$\beta_{{\parallel e}} = {beta_par:g}$, $\nu_c/|\Omega_e| = 10^{{{np.log10(nu_c):.0f}}}$')

ax = axs[0, 1]
ax.semilogy(tn, Wtot[:, 0], 'C3-', lw=1.8, label='along the heat flux')
ax.semilogy(tn, Wtot[:, 1], 'C0--', lw=1.8, label='against the heat flux')
ax.set_xlabel(r'$\nu_c t$'); ax.set_ylabel(r'$\sum_k W_k = \sum_k \langle\delta B_k^2\rangle/B_0^2$')
ax.legend(fontsize=9)

ax = axs[1, 0]
ax.plot(u, -heat_flux_density(run['c'][0], run['r'][0]), 'k--', lw=1.3, label=r'start (no waves)')
ax.plot(u, -heat_flux_density(run['c'][-1], run['r'][-1]), 'C3-', lw=1.8, label=r'end, with whistlers')
ax.axhline(0.0, color='0.6', lw=0.8); ax.axvline(0.0, color='0.6', lw=0.8)
ax.set_xlabel(r'$u = v_\parallel/w_\parallel$ \quad ($u<0$: electrons moving along the heat flux)')
ax.set_ylabel(r'$-\mathrm{d}q_{\rm tot}/\mathrm{d}u \;/\; (n_e T_e w_\parallel)$')
ax.set_title('Maxwellian part subtracted'); ax.legend(fontsize=9)

ax = axs[1, 1]
ax.plot(ks, run['gamma'][0, 0], 'k--', lw=1.3, label=r'start')
ax.plot(ks, run['gamma'][-1, 0], 'C3-', lw=1.8, label=r'end')
ax.axhline(0.0, color='0.6', lw=0.8)
gm = max(np.nanmax(run['gamma'][0, 0]), 1e-8)
ax.set_ylim(-2.0 * gm, 1.4 * gm)
ax.set_xlabel(r'$k d_e$'); ax.set_ylabel(r'$\gamma/|\Omega_e|$, waves along the heat flux')
ax.legend(fontsize=9)
fig.tight_layout()

tag = f'heat_flux_single_Kn{Kn:g}_beta{beta_par:g}_nu{nu_c:g}'
np.savez(os.path.join(HERE, 'outputs', tag + '.npz'), **run,
         q_control=ctrl['q'], t_control=ctrl['t'], q_SH=q_SH)
fig.savefig(os.path.join(HERE, 'plots', tag + '.pdf'))
print(f'\nSaved: outputs/{tag}.npz, plots/{tag}.pdf')
