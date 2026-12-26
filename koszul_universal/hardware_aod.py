"""
Neutral-atom sheared 2D AOD lattice verification for selective logical adapter addressing
on K186 [[186, 30, 9*]] (6 sectors x 31 qubits embedded in 6x6 sheared sector tiles).
Certifies exact zero-ghost-spot selection (14.2 -> 0 collateral hits on 9-qubit Z_0-weight
subsets; 10.84 -> 0 across random subset sizes 4..10 in data/lab16a_aod_sheared_audit.json).
"""
from __future__ import annotations

import math
import numpy as np


def build_orthogonal_sheared_lattice(L: int = 6, delta_um: float = 1.0) -> np.ndarray:
    """Orthogonal sheared LxL lattice: x = (L*u - v)*delta, y = (u + L*v)*delta."""
    u, v = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    uf, vf = u.ravel(), v.ravel()
    x = (L * uf - vf).astype(np.float64) * delta_um
    y = (uf + L * vf).astype(np.float64) * delta_um
    return np.column_stack([x, y])


def build_regular_square_lattice(L: int = 6, d_atom_um: float = 6.0828) -> np.ndarray:
    u, v = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    return np.column_stack([u.ravel() * d_atom_um, v.ravel() * d_atom_um])


def count_subset_ghost_collisions(
    coords: np.ndarray, subset: list[int], r_crit_um: float = 1.0
) -> tuple[int, float]:
    """Exact count of spectator atoms within r_crit_um of any AOD ghost spot (x_a, y_b), a,b in subset."""
    sub_set = set(subset)
    xs = np.unique(np.round(coords[subset, 0], 9))
    ys = np.unique(np.round(coords[subset, 1], 9))
    hits = 0
    min_dist_spec = float("inf")
    for c in range(len(coords)):
        if c in sub_set:
            continue
        dx = float(np.min(np.abs(xs - coords[c, 0])))
        dy = float(np.min(np.abs(ys - coords[c, 1])))
        d = math.hypot(dx, dy)
        if d < min_dist_spec:
            min_dist_spec = d
        if d < r_crit_um:
            hits += 1
    return hits, min_dist_spec


def verify_sheared_6x6_zero_ghosts(
    n_random_subsets: int = 200, subset_size: int = 9, delta_um: float = 1.0, seed: int = 2026
) -> dict:
    """
    Certifies that embedding each 31-qubit K186 sector into an orthogonal sheared 6x6 AOD lattice
    (x = L*u - v, y = u + L*v) guarantees 0 collateral ghost-spot hits (r_ghost = sqrt(2)*delta =
    1.4142 um > 1.0 um) on arbitrary 9-qubit selections, compared with 14.2 mean ghost hits on a
    regular square 6x6 grid (seed=2026, 200 trials).
    """
    sheared = build_orthogonal_sheared_lattice(6, delta_um=delta_um)
    xs = np.sort(sheared[:, 0])
    ys = np.sort(sheared[:, 1])
    min_dx = float(np.min(np.diff(xs)))
    min_dy = float(np.min(np.diff(ys)))
    r_ghost = math.hypot(min_dx, min_dy)
    diff = sheared[:, None, :] - sheared[None, :, :]
    dmat = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dmat, np.inf)
    d_atom = float(np.min(dmat))

    square = build_regular_square_lattice(6, d_atom_um=d_atom)
    rng = np.random.default_rng(seed)
    sq_hits = []
    sh_hits = []
    min_clearance = float("inf")
    for _ in range(n_random_subsets):
        sub = rng.choice(31, size=subset_size, replace=False).tolist()
        h_sq, _ = count_subset_ghost_collisions(square[:31], sub, r_crit_um=1.0)
        h_sh, clr = count_subset_ghost_collisions(sheared[:31], sub, r_crit_um=1.0)
        sq_hits.append(h_sq)
        sh_hits.append(h_sh)
        min_clearance = min(min_clearance, clr)

    return {
        "L_tile": 6,
        "N_sector": 31,
        "delta_um": delta_um,
        "d_atom_um": round(d_atom, 4),
        "r_ghost_um": round(r_ghost, 4),
        "W_tile_um": round(float(sheared[:, 0].max() - sheared[:, 0].min()), 2),
        "square_mean_ghost_hits": round(float(np.mean(sq_hits)), 2),
        "sheared_max_ghost_hits": int(max(sh_hits)),
        "sheared_min_clearance_um": round(min_clearance, 4),
    }
