"""1D radial reaction-diffusion inside one organoid, by method of lines.

The lumped ODE in sim/core.py treats an organoid as well mixed. Real organoids
develop a nutrient gradient and, past a critical radius, a necrotic core. This
module solves the radial problem so the repo can say when the well-mixed
assumption stops being safe instead of assuming it.

Nutrient N(r, t), spherical symmetry:
    dN/dt = Dn * (1/r^2) d/dr (r^2 dN/dr) - q * rho(r) * N / (KN + N)
with dN/dr = 0 at r = 0 and a stagnant boundary layer at r = R:
    Dn * dN/dr |_R = kL * (N_bulk - N(R))
kL is the mass transfer coefficient, which is what orbital shaking changes.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

DN = 5.0e-2          # nutrient diffusivity, mm^2/day in the N units used here
Q_CONSUME = 1.50     # max consumption per unit cell density per day
KN = 0.15
N_DEATH = 0.12       # below this local nutrient the tissue is counted as necrotic


def kl_from_shaking(rpm: float) -> float:
    """Mass transfer coefficient. Shaking thins the boundary layer."""
    return 0.05 + 0.25 * (float(rpm) / 90.0)


def solve_profile(radius_mm: float, n_bulk: float, rpm: float, cell_density: float = 1.0,
                  n_r: int = 80, t_end: float = 2.0):
    """Integrate to a quasi-steady profile. Returns (r, N(r))."""
    r = np.linspace(0.0, radius_mm, n_r)
    dr = r[1] - r[0]
    kl = kl_from_shaking(rpm)

    def rhs(t, n):
        n = np.clip(n, 0.0, None)
        lap = np.empty_like(n)
        # Spherical Laplacian, with the r -> 0 limit 3 * d2N/dr2.
        lap[0] = 3.0 * (2.0 * (n[1] - n[0])) / dr**2
        lap[1:-1] = (n[2:] - 2 * n[1:-1] + n[:-2]) / dr**2 + (2.0 / r[1:-1]) * (n[2:] - n[:-2]) / (2 * dr)
        # Robin boundary at the surface, one-sided.
        n_ghost = n[-2] + 2 * dr * kl * (n_bulk - n[-1]) / DN
        lap[-1] = (n_ghost - 2 * n[-1] + n[-2]) / dr**2 + (2.0 / r[-1]) * (n_ghost - n[-2]) / (2 * dr)
        return DN * lap - Q_CONSUME * cell_density * n / (KN + n)

    sol = solve_ivp(rhs, (0.0, t_end), np.full(n_r, n_bulk), method="BDF",
                    rtol=1e-6, atol=1e-9, t_eval=[t_end])
    return r, np.clip(sol.y[:, -1], 0.0, None)


def viable_fraction(radius_mm: float, n_bulk: float, rpm: float, cell_density: float = 1.0) -> float:
    """Volume fraction of the organoid above the death threshold."""
    r, n = solve_profile(radius_mm, n_bulk, rpm, cell_density)
    alive = (n > N_DEATH).astype(float)
    # Volume weighted: integrate 4 pi r^2 over the sphere.
    w = r**2
    return float(np.trapezoid(alive * w, r) / max(np.trapezoid(w, r), 1e-12))


def critical_radius(n_bulk: float, rpm: float, cell_density: float = 1.0,
                    lo: float = 0.02, hi: float = 1.5, tol: float = 5e-3) -> float:
    """Smallest radius at which a necrotic core appears (viable fraction < 0.99)."""
    if viable_fraction(hi, n_bulk, rpm, cell_density) > 0.99:
        return float("nan")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if viable_fraction(mid, n_bulk, rpm, cell_density) > 0.99:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def radius_from_cells(live_k_cells: float, cells_per_mm3: float = 1.0e6) -> float:
    """Sphere radius in mm for a given live cell count (in thousands)."""
    volume_mm3 = live_k_cells * 1000.0 / cells_per_mm3
    return float((3.0 * volume_mm3 / (4.0 * np.pi)) ** (1.0 / 3.0))
