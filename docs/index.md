---
layout: page
title: "Electron heat flux: a Hermite–Laguerre quasilinear model"
---

<script>
  window.MathJax = { tex: { inlineMath: [['$', '$'], ['\\(', '\\)']] } };
</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>

Electrons carry most of the heat in the solar wind. In a collisional plasma the heat flux follows Spitzer and Härm; in the weakly collisional solar wind it falls below that, and whistler waves are one candidate for limiting it. This code builds the electron distribution that carries the heat flux, tests whether it emits whistlers, and lets those whistlers scatter the electrons.

[Code on GitHub](https://github.com/jessecob13/electron-heat-flux-quasilinear) · [Jesse T. Coburn](https://jessecob13.github.io)

## The model

The electron distribution is expanded in Hermite and Laguerre functions, as in the [proton quasilinear code](https://jessecob13.github.io/hermite-laguerre-quasilinear/). A mean temperature gradient, with scale length $L_T$, drives the distribution away from a Maxwellian; Lenard–Bernstein collisions at frequency $\nu_c$ relax it; parallel whistlers, along and against the field, scatter it. The collisionality is measured by the parallel Knudsen number

$$
\mathrm{Kn}_\parallel = \frac{w_\parallel}{\nu_c L_T},
$$

where $w_\parallel$ is the parallel thermal speed.

## Test: the collisional heat flux

Without waves, the gradient drive and the collisions balance in two coefficients, $c_{30}$ and $c_{11}$, which carry the heat flux. Matching the collision frequency to the Braginskii collision time $\tau_e$ reproduces the Spitzer–Härm heat flux.

![The collisional heat flux compared with Spitzer and Härm](figures/test_spitzer_harm.png)

*Left: the total heat flux $-q_{\mathrm{tot}}/(n_e T_e w_\parallel)$ against $\mathrm{Kn}_\parallel$, from the Hermite–Laguerre model and from Spitzer and Härm, with $\nu_c \tau_e = 0.264$. Right: the approach of $c_{30}$ and $c_{11}$ to their predicted steady values, which follow $1 - e^{-3\nu_c t}$.*

## Test: the whistler dispersion relation

![Tests of the whistler dispersion relation](figures/test_electron_dispersion.png)

*Left: the cold limit with immobile protons, $\varpi_{\mathrm{cold}} = k^2 d_e^2/(1 + k^2 d_e^2)$, where $\varpi = \omega/|\Omega_e|$ and $d_e$ is the electron inertial length. Middle: the first thermal correction, $(\varpi_{\mathrm{cold}} - \varpi_r)/\beta_{\parallel e} = k^4 d_e^4/2$, for three values of $\beta_{\parallel e}$. Right: anisotropic electrons with $T_{\perp e}/T_{\parallel e} = 2$; the growth rate $\gamma$ changes sign exactly at $\varpi_r = 1 - T_{\parallel e}/T_{\perp e}$.*

## Also in the code

- **Stability map:** whistler growth rates of the heat-flux-carrying distribution across $\mathrm{Kn}_\parallel$ and $\beta_{\parallel e}$, with the region where the first-order distribution turns negative marked.
- **Quasilinear runs:** the heat flux with self-generated whistlers, and with whistlers driven by a maintained temperature anisotropy.
- **Comparison with Wind:** where the measured electron heat flux departs from Spitzer and Härm.
