'''
Where does the Wind electron heat flux leave Spitzer-Harm: at fixed Kn_par, or at fixed
beta_e Kn_par as expected if Chapman-Enskog whistler stability (Bott et al. 2024) sets it?

    R = qhat/(A_SH Kn_par),  qhat = |q_e,par|/q_sat,  A_SH = 1.054,  Kn_par = lambda_mfp/L_T,par
R = 1 is Spitzer-Harm. In equal-count bins of beta_e, Kn_star(beta_e) is where the median of
R falls through LEVEL. Then
    slope d log10 Kn_star / d log10 beta_e =  0 : departure at fixed Kn_par
                                             -1 : departure at fixed beta_e Kn_par

READ BEFORE INTERPRETING
  * Medians are taken from fine histograms of log10 R (width DR) and Kn_star is
    interpolated linearly in log-log between Kn_par bins. No data are smoothed or resampled.
  * Shared variables: Kn_par ~ T_e^2/n_e and beta_e ~ n_e T_e/B^2, so the density cancels in
    beta_e Kn_par ~ T_e^3/B^2. R also contains 1/Kn_par. Errors in T_e enter every axis.
  * L_T,par uses the assumed large-scale temperature profile, not a measured gradient.
  * A slope of -1 would support the idea but would not identify whistlers as the cause.

Uncertainty: block bootstrap over 27-day blocks (16th to 84th percentile).
Input : driver_dataset/wind_drivers_2005_2016.h5 on the external drive (read only)
Output: outputs/wind_departure_test.npz, plots/wind_departure_test.pdf (this project)
Run   : python3 wind_departure_test.py
'''
import os
import h5py
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({'text.usetex': True, 'font.family': 'serif'})
HERE = os.path.dirname(os.path.abspath(__file__))
FILE = '/Volumes/My Passport for Mac/WIND_data/3DP_eletron_mom/driver_dataset/wind_drivers_2005_2016.h5'

A_SH   = 3.1616 / 3.0
NB     = 8                                   # equal-count beta_e bins
KN     = np.geomspace(0.03, 5.0, 31)         # Kn_par bin edges
DR     = 0.02
RE     = np.arange(-2.0, 1.0 + DR / 2, DR)   # log10 R bin edges
MIN_N  = 300                                 # records needed for a median
LEVELS = [0.7, 0.5]                          # R at which the departure is measured
N_BOOT = 300
BLOCK  = 27 * 86400.0

# --- data ---
with h5py.File(FILE, 'r') as h:
    qhat, kn, beta, time = (h[k][()].astype('f8') for k in ('qhat', 'kn_par', 'beta_e', 'UNIX_TIME'))
ok = np.isfinite(qhat) & np.isfinite(kn) & np.isfinite(beta) & np.isfinite(time)
ok &= (qhat > 0) & (kn > 0) & (beta > 0)
qhat, kn, beta, time = qhat[ok], kn[ok], beta[ok], time[ok]
logR = np.log10(qhat / (A_SH * kn))
print(f'{len(kn):,} records')

be = np.quantile(beta, np.linspace(0, 1, NB + 1))
ib = np.clip(np.searchsorted(be, beta, side='right') - 1, 0, NB - 1)
b_med = np.array([np.median(beta[ib == j]) for j in range(NB)])
ik = np.digitize(kn, KN) - 1
ir = np.digitize(logR, RE) - 1
blk = ((time - time.min()) // BLOCK).astype(int)
_, blk = np.unique(blk, return_inverse=True)
n_blk = blk.max() + 1
nk, nr = len(KN) - 1, len(RE) - 1
inside = (ik >= 0) & (ik < nk)
outR = inside & ((ir < 0) | (ir >= nr))
print(f'outside the Kn_par range: {np.mean(~inside):.2%}; outside the log10 R range: {np.mean(outR):.2%} '
      '(counted in the edge bins)')
ir = np.clip(ir, 0, nr - 1)
flat = np.ravel_multi_index((blk[inside], ib[inside], ik[inside], ir[inside]), (n_blk, NB, nk, nr))
H = np.bincount(flat, minlength=n_blk * NB * nk * nr).reshape(n_blk, NB, nk, nr).astype('f4')

kc = np.sqrt(KN[1:] * KN[:-1])
rc = 0.5 * (RE[1:] + RE[:-1])


def percentile(hist, p):
    '''Percentile of log10 R in every (beta_e, Kn_par) cell; nan below MIN_N records.'''
    n   = hist.sum(axis=-1)
    cum = np.cumsum(hist, axis=-1)
    tgt = p * n
    j   = np.argmax(cum >= tgt[..., None], axis=-1)
    c1  = np.take_along_axis(cum, j[..., None], -1)[..., 0]
    h1  = np.take_along_axis(hist, j[..., None], -1)[..., 0]
    val = RE[j + 1] - DR * (c1 - tgt) / np.where(h1 > 0, h1, 1.0)
    return np.where(n >= MIN_N, val, np.nan)


def kn_star(med, level):
    '''Kn_par where the median of log10 R last falls through log10(level), per beta_e bin.'''
    L, out = np.log10(level), np.full(NB, np.nan)
    for j in range(NB):
        g = np.isfinite(med[j]); x, y = np.log10(kc[g]), med[j][g]
        c = np.nonzero((y[:-1] >= L) & (y[1:] < L))[0]
        if len(c):
            i = c[-1]
            out[j] = 10**(x[i] + (y[i] - L) / (y[i] - y[i + 1]) * (x[i + 1] - x[i]))
    return out


def slope(ks, sel):
    g = sel & np.isfinite(ks)
    return np.polyfit(np.log10(b_med[g]), np.log10(ks[g]), 1)[0] if g.sum() >= 3 else np.nan


H_all = H.sum(axis=0)
med = percentile(H_all, 0.5)
ks  = {l: kn_star(med, l) for l in LEVELS}
half = np.arange(NB) < NB // 2
sels = {'all': np.ones(NB, bool), 'lower half': half, 'upper half': ~half}

rng = np.random.default_rng(1)
boot_ks = {l: np.full((N_BOOT, NB), np.nan) for l in LEVELS}
boot_sl = {(l, s): np.full(N_BOOT, np.nan) for l in LEVELS for s in sels}
for b in range(N_BOOT):
    w = np.bincount(rng.integers(0, n_blk, n_blk), minlength=n_blk).astype('f4')
    mb = percentile(np.tensordot(w, H, axes=(0, 0)), 0.5)
    for l in LEVELS:
        boot_ks[l][b] = kn_star(mb, l)
        for s in sels:
            boot_sl[l, s][b] = slope(boot_ks[l][b], sels[s])


def interval(x):
    x = x[np.isfinite(x)]
    return tuple(np.percentile(x, [16, 84])) if len(x) >= 0.5 * N_BOOT else (np.nan, np.nan)


# --- printout ---
low = (kc > 0.05) & (kc < 0.10)
print(f'\n{n_blk} blocks of 27 days. Median R for 0.05 < Kn_par < 0.10 should be close to 1.')
print(f'{"beta_e":>8} | {"R, 0.05<Kn<0.1":>14} | ' + ' | '.join(
      f'{"Kn_star (R=" + str(l) + ")":>28} {"beta_e Kn_star":>15}' for l in LEVELS))
for j in range(NB):
    R0 = 10**np.nanmean(med[j, low]) if np.any(np.isfinite(med[j, low])) else np.nan
    cells = []
    for l in LEVELS:
        a, c = interval(boot_ks[l][:, j])
        cells.append(f'{ks[l][j]:9.3f} [{a:7.3f}, {c:7.3f}] {b_med[j] * ks[l][j]:15.3f}'.rjust(44))
    print(f'{b_med[j]:8.3f} | {R0:14.3f} | ' + ' | '.join(cells))
print('\nslope d log10 Kn_star / d log10 beta_e   (0: fixed Kn_par,  -1: fixed beta_e Kn_par)')
for l in LEVELS:
    for s in sels:
        a, c = interval(boot_sl[l, s])
        print(f'  R = {l}: {s:>10} beta_e bins: {slope(ks[l], sels[s]):6.2f}  [{a:5.2f}, {c:5.2f}]')

# --- figure ---
KNLAB = r'$\mathrm{Kn}_\parallel=\lambda_{\rm mfp}/L_{T,\parallel}$'
RLAB  = r'$R=\hat q/(A_{\rm SH}\,\mathrm{Kn}_\parallel)$'
fig, axs = plt.subplots(2, 3, figsize=(15.5, 9.0))
for ax, j in zip(axs[0], (0, NB // 2, NB - 1)):
    n = H_all[j].sum(axis=1, keepdims=True)
    pdf = np.where(n >= MIN_N, H_all[j] / np.maximum(n, 1) / DR, np.nan)
    im = ax.pcolormesh(KN, 10**RE, np.where(pdf > 0, pdf, np.nan).T, cmap='viridis', rasterized=True)
    fig.colorbar(im, ax=ax, label=r'column probability density of $\log_{10}R$')
    ax.plot(kc, 10**med[j], 'w-', lw=2.0, label='median')
    for p in (0.16, 0.84):
        ax.plot(kc, 10**percentile(H_all, p)[j], 'w--', lw=1.1,
                label=r'16th, 84th percentiles' if p < 0.5 else None)
    ax.axhline(1.0, color='r', lw=1.3, label=r"Spitzer--H\"arm")
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(0.03, 5)
    ax.set_xlabel(KNLAB); ax.set_ylabel(RLAB)
    ax.set_title(rf'${be[j]:.2f}<\beta_e<{be[j + 1]:.2f}$')
    leg = ax.legend(fontsize=8, loc='lower left', facecolor='0.35')
    for t in leg.get_texts():
        t.set_color('w')

cols = plt.cm.plasma(np.linspace(0.0, 0.88, NB))
for ax, product in ((axs[1, 0], False), (axs[1, 1], True)):
    for j in range(NB):
        ax.plot(kc * (b_med[j] if product else 1.0), 10**med[j], color=cols[j], lw=1.6,
                label=rf'$\beta_e={b_med[j]:.2f}$')
    ax.axhline(1.0, color='r', lw=1.0)
    for l in LEVELS:
        ax.axhline(l, color='0.6', lw=0.8, ls=':')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(0.03, 5)
    ax.set_xlabel(r'$\beta_e\,\mathrm{Kn}_\parallel$' if product else KNLAB)
    ax.set_ylabel(r'median of $R$')
    ax.set_title(r'curves coincide if $\beta_e\,\mathrm{Kn}_\parallel$ sets the departure' if product
                 else r'curves coincide if $\mathrm{Kn}_\parallel$ sets the departure')
axs[1, 0].legend(fontsize=8, title=r'median $\beta_e$ of the bin')

ax = axs[1, 2]
for l, c, m in zip(LEVELS, ('C0', 'C3'), ('o', 's')):
    lo, hi = np.array([interval(boot_ks[l][:, j]) for j in range(NB)]).T
    ax.vlines(b_med, lo, hi, color=c, lw=1.5)
    ax.plot(b_med, ks[l], m, color=c, ms=6, label=rf'median $R={l}$')
    g = np.isfinite(ks[l])
    if g.any():
        x0 = np.exp(np.mean(np.log(b_med[g]))); y0 = np.exp(np.mean(np.log(ks[l][g])))
        ax.plot(b_med, y0 * x0 / b_med, color=c, ls='--', lw=1.0)
        ax.axhline(y0, color=c, ls=':', lw=1.0)
ax.plot([], [], 'k--', lw=1.0, label=r'slope $-1$: fixed $\beta_e\,\mathrm{Kn}_\parallel$')
ax.plot([], [], 'k:', lw=1.0, label=r'slope $0$: fixed $\mathrm{Kn}_\parallel$')
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel(r'$\beta_e$'); ax.set_ylabel(r'$\mathrm{Kn}_\star$, where the median of $R$ falls to the level')
ax.set_title('bars: 16th to 84th percentile, 27-day block bootstrap'); ax.legend(fontsize=8)
fig.tight_layout()

np.savez(os.path.join(HERE, 'outputs', 'wind_departure_test.npz'), beta_edges=be, beta_median=b_med,
         Kn=kc, median_log10R=med, p16=percentile(H_all, 0.16), p84=percentile(H_all, 0.84),
         counts=H_all.sum(axis=-1), levels=LEVELS, Kn_star=np.array([ks[l] for l in LEVELS]),
         boot_Kn_star=np.array([boot_ks[l] for l in LEVELS]))
fig.savefig(os.path.join(HERE, 'plots', 'wind_departure_test.pdf'))
print('\nSaved: outputs/wind_departure_test.npz, plots/wind_departure_test.pdf')
