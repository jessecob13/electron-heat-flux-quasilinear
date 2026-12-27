'''
Tests of electron_dispersion.py (bi-Maxwellian electrons, no heat flux yet).

1. Cold limit, immobile protons:  varpi_cold = (k d_e)^2/(1 + (k d_e)^2).
   Expanding the dispersion relation for small beta (T_perp = T_par) gives the first
   thermal correction exactly:
       varpi_cold - varpi = (beta_par/2)(k d_e)^4 + O(beta_par^2),
   so the remainder should fall by about 100 per factor 10 in beta_par.
2. Cold limit with cold mobile protons (mu = m_e/m_p), against the cold formula.
3. Anisotropic electrons: the growth rate must vanish exactly at
       varpi = 1 - T_par/T_perp,   (k d_e)^2 = T_perp/T_par - 1,
   with growth below and damping above, for any beta_par.

Output: outputs/test_electron_dispersion.npz, plots/test_electron_dispersion.pdf
Run   : python3 test_electron_dispersion.py
'''
import os
import numpy as np
from scipy.optimize import brentq
import matplotlib.pyplot as plt

from electron_dispersion import (solve_whistler, cold_whistler, newton_root,
                                 MU_PROTON, HERE)
from emic_ql_common import sigma_tau_from_HL

plt.rcParams['text.usetex'] = True
maxwellian = np.array([[1.0, 0.0]])          # c_00 = 1, c_01 = 0

# --- 1. cold limit, immobile protons ---
ks    = np.linspace(0.1, 1.0, 46)
betas = [1e-2, 1e-3, 1e-4]
cold  = cold_whistler(ks)
print('1. Cold limit, immobile protons, 0.1 <= k d_e <= 1')
print(f'{"beta_par":>9} | {"max|cold - varpi|":>18} | {"max|remainder|":>15} | {"max|gamma|":>10} | accepted')
dep = []
for b in betas:
    x = solve_whistler(maxwellian, 1.0, b, ks)
    d = cold - x.real
    dep.append(d)
    print(f'{b:9.0e} | {np.max(np.abs(d)):18.3e} | {np.max(np.abs(d - 0.5 * b * ks**4)):15.3e} | '
          f'{np.max(np.abs(x.imag)):10.1e} | {np.sum(np.isfinite(x))}/{len(ks)}')
x_cold = x

# --- 2. cold limit, mobile protons ---
kp = np.geomspace(2e-3, 1.0, 80)
xp = solve_whistler(maxwellian, 1.0, 1e-4, kp, mu=MU_PROTON)
err_p = np.max(np.abs(xp.real / cold_whistler(kp, MU_PROTON) - 1.0))
print('\n2. Cold mobile protons, beta_par = 1e-4, 0.002 <= k d_e <= 1')
print(f'   max relative difference from the cold formula: {err_p:.2e}, '
      f'accepted {np.sum(np.isfinite(xp))}/{len(kp)}')

# --- 3. anisotropic electrons ---
r, beta_list = 2.0, [0.5, 1.0, 2.0]
ka = np.linspace(0.1, 1.5, 141)
sigma, tau = sigma_tau_from_HL(maxwellian, r)
print(f'\n3. T_perp/T_par = {r:g}: zero of the growth rate, exact varpi = {1 - 1 / r:.6f}, '
      f'k d_e = {np.sqrt(r - 1):.6f}')
aniso = []
for b in beta_list:
    x = solve_whistler(maxwellian, r, b, ka)
    aniso.append(x)
    good = np.isfinite(x)
    kg, xg = ka[good], x[good]
    cross = np.nonzero((xg.imag[:-1] > 0) & (xg.imag[1:] <= 0))[0]
    # below the resonant range gamma is exponentially small; take the last crossing
    if len(cross) == 0:
        print(f'   beta_par = {b:g}: no crossing found, accepted {good.sum()}/{len(ka)}')
        continue
    j = cross[-1]
    root = lambda k: newton_root(xg[j], k, sigma, tau, b, 0.0)
    # one extra grid point on each side: the exact zero (k d_e = 1 for r = 2) lies on the
    # grid, where the sign of gamma is only rounding error
    k0 = brentq(lambda k: root(k).imag, kg[max(j - 1, 0)], kg[min(j + 2, len(kg) - 1)], xtol=1e-13)
    im = np.argmax(xg.imag)
    print(f'   beta_par = {b:g}: varpi = {root(k0).real:.10f} at k d_e = {k0:.10f}; '
          f'max gamma/|Omega_e| = {xg.imag[im]:.4f} at k d_e = {kg[im]:.2f}; '
          f'accepted {good.sum()}/{len(ka)}')

# --- figure ---
fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.0))
ax = axs[0]
ax.plot(ks, cold, 'k-', lw=1.3, label=r'$k^2d_e^2/(1+k^2d_e^2)$')
ax.plot(ks[::3], x_cold.real[::3], 'o', color='C3', mfc='none', mew=1.4,
        label=r'solver, $\beta_{\parallel e}=10^{-4}$')
ax.set_xlabel(r'$k d_e$'); ax.set_ylabel(r'$\varpi_{\rm r} = \mathrm{Re}\,\omega/|\Omega_e|$')
ax.set_title(r'cold limit, immobile protons'); ax.legend(fontsize=9)

ax = axs[1]
ax.loglog(ks, 0.5 * ks**4, 'k-', lw=1.3, label=r'$k^4d_e^4/2$')
for b, d, m in zip(betas, dep, ('s', '^', 'o')):
    ax.loglog(ks[::3], d[::3] / b, m, mfc='none', mew=1.3,
              label=rf'$\beta_{{\parallel e}}=10^{{{int(round(np.log10(b)))}}}$')
ax.set_xlabel(r'$k d_e$')
ax.set_ylabel(r'$(\varpi_{\rm cold}-\varpi_{\rm r})/\beta_{\parallel e}$')
ax.set_title(r'$\varpi_{\rm cold} = k^2d_e^2/(1+k^2d_e^2)$'); ax.legend(fontsize=9)

ax = axs[2]
for b, x in zip(beta_list, aniso):
    ax.plot(x.real, x.imag, lw=1.5, label=rf'$\beta_{{\parallel e}}={b:g}$')
ax.axhline(0.0, color='0.6', lw=0.8)
ax.axvline(1 - 1 / r, color='k', ls=':', lw=1.3, label=r'$1 - T_{\parallel e}/T_{\perp e}$')
gmax = max(np.nanmax(x.imag) for x in aniso)
ax.set_ylim(-2.0 * gmax, 1.3 * gmax)
ax.set_xlabel(r'$\varpi_{\rm r} = \mathrm{Re}\,\omega/|\Omega_e|$')
ax.set_ylabel(r'$\gamma/|\Omega_e|$')
ax.set_title(rf'$T_{{\perp e}}/T_{{\parallel e}} = {r:g}$'); ax.legend(fontsize=9)
fig.tight_layout()

np.savez(os.path.join(HERE, 'outputs', 'test_electron_dispersion.npz'),
         ks=ks, betas=betas, departure=np.array(dep), kp=kp, varpi_protons=xp,
         ka=ka, r=r, beta_list=beta_list, varpi_anisotropic=np.array(aniso))
fig.savefig(os.path.join(HERE, 'plots', 'test_electron_dispersion.pdf'))
print('\nSaved: outputs/test_electron_dispersion.npz, plots/test_electron_dispersion.pdf')
