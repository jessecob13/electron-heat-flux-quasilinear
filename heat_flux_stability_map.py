'''
Whistler stability of the collisional, heat-flux-carrying electron distribution.

Distribution (isotropic Maxwellian + steady response to a mean temperature gradient,
checked in test_spitzer_harm.py), T_e increasing along s, so the heat flux points along -s:
    c_00 = 1,   c_30 = -Kn_par/24,   c_11 = Kn_par/6,
    |q_tot|/(n_e T_e w_par) = (5/12) Kn_par,   Kn_par = w_par/(nu_c L_T).
Immobile protons, no collisional damping of the waves.

For each (Kn_par, beta_par) the whistler branch is followed in k d_e for waves along and
against the heat flux, and the largest growth rate is recorded.

WHERE THE DISTRIBUTION FAILS (read before interpreting): the heat flux is a first-order
perturbation. At the resonant velocity |zeta_r| = (1 - varpi_r)/(k d_e sqrt(beta_par)) its
size relative to the Maxwellian, integrated over perpendicular velocity, is
    delta = (Kn_par/3) |zeta_r| (zeta_r^2 - 3/2).
Waves along the heat flux resonate on the side where the perturbation is negative, so for
delta > 1 the distribution itself is negative there and the growth rate is unphysical.
That region is hatched.

Check: at a zero of the growth rate, with z = |zeta_r| and a = k d_e sqrt(beta_par), the
waves along the heat flux must satisfy exactly
    (varpi/a) [1 - Kn_par z (z^2/3 - 1/2)] = Kn_par (z^2 - 1/2)/6.

Output: outputs/heat_flux_stability_map.npz, plots/heat_flux_stability_map.pdf
Run   : python3 heat_flux_stability_map.py
'''
import os
import numpy as np
from scipy.optimize import brentq
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from tqdm.auto import tqdm

import electron_dispersion as ed
from electron_dispersion import solve_whistler, newton_root, HERE
from emic_ql_common import sigma_tau_from_HL, CMAP

plt.rcParams['text.usetex'] = True

# --- parameters ---
Kn_grid    = np.geomspace(0.01, 0.5, 25)
beta_grid  = np.geomspace(0.1, 10.0, 25)
n_k        = 60
z_max, z_min = 6.0, 1.0          # range of |zeta| (cold estimate) that sets the k range
gamma_floor = 1e-8               # growth below this is treated as none
ALONG, AGAINST = -1, +1          # the heat flux points along -s
Kn_ex, beta_ex = 0.1, 3.0        # example for the third panel and the checks


def distribution(Kn):
    c = np.zeros((4, 2))
    c[0, 0], c[3, 0], c[1, 1] = 1.0, -Kn / 24.0, Kn / 6.0
    return c


def k_range(beta):
    '''k d_e at which the cold whistler has |zeta| = z: k (1 + k^2) sqrt(beta) = 1/z.'''
    inv_z = np.linspace(1.0 / z_max, 1.0 / z_min, n_k)
    return np.array([brentq(lambda k: k * (1 + k**2) * np.sqrt(beta) - q, 0.0, 50.0)
                     for q in inv_z])


def resonance(x, k, beta):
    return (1.0 - x.real) / (k * np.sqrt(beta))


def size_of_perturbation(Kn, z):
    return Kn / 3.0 * z * (z**2 - 1.5)


# --- checks on the example ---
k_ex  = k_range(beta_ex)
x_al  = solve_whistler(distribution(Kn_ex), 1.0, beta_ex, k_ex, direction=ALONG)
x_ag  = solve_whistler(distribution(Kn_ex), 1.0, beta_ex, k_ex, direction=AGAINST)
print(f'Example: Kn_par = {Kn_ex:g}, beta_par = {beta_ex:g}')
switch = ed.ZETA_SWITCH
ed.ZETA_SWITCH = 3.5
x_hp = solve_whistler(distribution(Kn_ex), 1.0, beta_ex, k_ex, direction=ALONG)
ed.ZETA_SWITCH = switch
print(f'  max |varpi(switch {switch:g}) - varpi(switch 3.5)| = {np.nanmax(np.abs(x_al - x_hp)):.1e}')
g = x_al.imag
cross = np.nonzero((g[:-1] > 0) & (g[1:] <= 0))[0]
if len(cross):
    j = cross[-1]
    c_ref = ((-1.0) ** np.arange(4))[:, None] * distribution(Kn_ex)     # ALONG = reflected
    s_, t_ = sigma_tau_from_HL(c_ref, 1.0)
    root = lambda k: newton_root(x_al[j], k, s_, t_, beta_ex, 0.0)
    k0 = brentq(lambda k: root(k).imag, k_ex[j], k_ex[j + 1], xtol=1e-14)
    v0 = root(k0).real; a0 = k0 * np.sqrt(beta_ex); z0 = (1.0 - v0) / a0
    lhs = v0 / a0 * (1.0 - Kn_ex * z0 * (z0**2 / 3.0 - 0.5))
    rhs = Kn_ex * (z0**2 - 0.5) / 6.0
    print(f'  zero growth at k d_e = {k0:.5f}, |zeta_r| = {z0:.4f}: '
          f'exact condition {lhs:.10f} = {rhs:.10f}')
else:
    print('  no zero of the growth rate in the k range; exact condition not tested')

# --- map ---
shape = (len(beta_grid), len(Kn_grid))
gmax  = {d: np.full(shape, np.nan) for d in (ALONG, AGAINST)}
kmax, wmax, zres = (np.full(shape, np.nan) for _ in range(3))
n_acc, n_all = 0, 0
for i, b in enumerate(tqdm(beta_grid, desc='beta_par')):
    ks = k_range(b)
    for j, Kn in enumerate(Kn_grid):
        for d in (ALONG, AGAINST):
            x = solve_whistler(distribution(Kn), 1.0, b, ks, direction=d)
            n_acc += int(np.sum(np.isfinite(x))); n_all += len(ks)
            if not np.any(np.isfinite(x)):
                continue
            m = np.nanargmax(x.imag)
            gmax[d][i, j] = x.imag[m]
            if d == ALONG and x.imag[m] > gamma_floor:
                kmax[i, j], wmax[i, j] = ks[m], x[m].real
                zres[i, j] = resonance(x[m], ks[m], b)
delta = size_of_perturbation(Kn_grid[None, :], zres)
g_al  = np.where(gmax[ALONG] > gamma_floor, gmax[ALONG], np.nan)

print(f'\nMap: accepted roots {n_acc}/{n_all} (strongly damped modes at large k may be rejected)')
print(f'  waves along the heat flux  : max gamma/|Omega_e| over the map = {np.nanmax(gmax[ALONG]):.3e}')
print(f'  waves against the heat flux: max gamma/|Omega_e| over the map = {np.nanmax(gmax[AGAINST]):.3e}')
print(f'\nSmallest Kn_par with gamma/|Omega_e| >= level (grid value), waves along the heat flux')
levels = [1e-5, 1e-4, 1e-3]
print(f'{"beta_par":>9} | ' + ' | '.join(f'{"level " + format(l, ".0e"):>28}' for l in levels))
for i in range(0, len(beta_grid), 4):
    cells = []
    for l in levels:
        jj = np.nonzero(np.nan_to_num(g_al[i]) >= l)[0]
        cells.append(f'{"none":>28}' if len(jj) == 0 else
                     f'Kn={Kn_grid[jj[0]]:.3f} z={zres[i, jj[0]]:.2f} delta={delta[i, jj[0]]:.2f}'.rjust(28))
    print(f'{beta_grid[i]:9.3f} | ' + ' | '.join(cells))
print('z = |zeta_r| of the fastest-growing wave; delta > 1 means the distribution is negative there')

# --- figure ---
KN_LABEL   = r'$\mathrm{Kn}_\parallel = w_\parallel/(\nu_c L_T)$'
BETA_LABEL = r'$\beta_{\parallel e}$'
ZETA_DEF   = r'$|\zeta_{\rm r}| = (1-\varpi_{\rm r})/(k d_e\sqrt{\beta_{\parallel e}})$'

def hatch_unphysical(ax):
    if np.any(delta > 1):
        ax.contourf(Kn_grid, beta_grid, np.nan_to_num(delta), levels=[1.0, 1e9],
                    colors='none', hatches=['///'])
        ax.contour(Kn_grid, beta_grid, np.nan_to_num(delta), levels=[1.0], colors='k', linewidths=1.5)

fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.6))
ax = axs[0]
top = np.nanmax(g_al)
im = ax.pcolormesh(Kn_grid, beta_grid, g_al, norm=LogNorm(1e-6, top), cmap=CMAP, shading='nearest')
fig.colorbar(im, ax=ax, label=r'$\gamma_{\max}/|\Omega_e|$', extend='min')
lv = [l for l in (1e-5, 1e-4, 1e-3, 1e-2) if l < top]
cs = ax.contour(Kn_grid, beta_grid, np.nan_to_num(g_al), levels=lv, colors='w', linewidths=1.2)
ax.clabel(cs, fmt=lambda v: rf'$10^{{{int(round(np.log10(v)))}}}$', fontsize=9)
ax.plot(Kn_grid, 0.3 / Kn_grid, 'r--', lw=1.4, label=r'slope $\beta_{\parallel e}\propto \mathrm{Kn}_\parallel^{-1}$')
hatch_unphysical(ax)
ax.legend(fontsize=9, loc='lower left')
ax.set_title(r'waves along the heat flux; hatched: $\delta > 1$')

ax = axs[1]
im = ax.pcolormesh(Kn_grid, beta_grid, zres, cmap=CMAP, shading='nearest')
fig.colorbar(im, ax=ax, label=ZETA_DEF + r' at $\gamma_{\max}$')
hatch_unphysical(ax)
ax.set_title(r'hatched: $\delta = \frac{1}{3}\mathrm{Kn}_\parallel|\zeta_{\rm r}|(\zeta_{\rm r}^2-\frac{3}{2}) > 1$')
for ax in axs[:2]:
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlim(Kn_grid[0], Kn_grid[-1]); ax.set_ylim(beta_grid[0], beta_grid[-1])
    ax.set_xlabel(KN_LABEL); ax.set_ylabel(BETA_LABEL)

ax = axs[2]
ax.plot(k_ex, x_al.imag, 'C3-', lw=1.6, label='along the heat flux')
ax.plot(k_ex, x_ag.imag, 'C0--', lw=1.6, label='against the heat flux')
ax.axhline(0.0, color='0.6', lw=0.8)
gm = max(np.nanmax(x_al.imag), 1e-6)
ax.set_ylim(-3 * gm, 1.5 * gm)
ax.set_xlabel(r'$k d_e$'); ax.set_ylabel(r'$\gamma/|\Omega_e|$')
ax.set_title(rf'$\mathrm{{Kn}}_\parallel = {Kn_ex:g}$, $\beta_{{\parallel e}} = {beta_ex:g}$')
ax.legend(fontsize=9)
fig.tight_layout()

np.savez(os.path.join(HERE, 'outputs', 'heat_flux_stability_map.npz'),
         Kn=Kn_grid, beta=beta_grid, gamma_along=gmax[ALONG], gamma_against=gmax[AGAINST],
         k_max=kmax, varpi_max=wmax, zeta_res=zres, delta=delta,
         k_ex=k_ex, x_along=x_al, x_against=x_ag, Kn_ex=Kn_ex, beta_ex=beta_ex)
fig.savefig(os.path.join(HERE, 'plots', 'heat_flux_stability_map.pdf'))
print('\nSaved: outputs/heat_flux_stability_map.npz, plots/heat_flux_stability_map.pdf')
