r"""
Core algebraic constructions for universal addressable fault-tolerant logic on
4D Trinomial Koszul single-shot qLDPC codes (K186 [[186, 30, 9]] and K378 [[378, 36, 12]]):
  - Exact 5-term Koszul chain complexes over F_2[x]/(x^L - 1) with c4 = 0/0.
    Explicit convention implemented here (and reconciled in paper/koszul4d_universal_logic.tex):
      * 2-cell sector ordering: SECTORS_4D = [(0,1), (0,2), (0,3), (1,2), (1,3), (2,3)]
      * Circulant shift convention: M[u, (u + e) mod L] = 1 for exponent e in A_j(x)
      * Boundary maps: H_Z = \partial_2 (4L x 6L), H_X = \partial_3^T (4L x 6L),
                       M_Z = \partial_1 (L x 4L),  M_X = \partial_4^T (L x 4L)
      * Orthogonalities: H_X H_Z^T = 0, M_Z H_Z = 0, M_X H_X = 0 (mod 2)
  - Depth-1 Shifted Hodge Fold-H (H^{\otimes n} o J_s) and Fold-CZ (U_{J_s}) verification
  - Complete 30/30 logical addressability via 6 F_32-lines of weights {9, 10, 10, 10, 11, 11},
    ALL having 100% simple 6-regular Williamson-Yoder gauging graphs (ov = {2: 3w})
  - Exact Surface Code (d = 5, 7, 9) <-> K186 magic-state bridge graph G_joint
  - Exact 2-merge selective CNOT_{0->1} symplectic basis & dual bridges (B1: Z_0 x Z_bus, B2: X_bus x X_1)
  - IBM Gross [[144, 12, 12]] baseline constructor
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
import re
import numpy as np
import stim

SECTORS_4D = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
SEC_IDX_4D = {pair: idx for idx, pair in enumerate(SECTORS_4D)}

TRINOMIAL_SPECS = {
    "K186": {
        "L": 31,
        "polys": [(0, 1, 18), (0, 2, 5), (0, 4, 10), (0, 8, 20)],
        "n": 186,
        "k": 30,
        "Q_tot": 434,
        "d_exact": 9,
        "d_cert_method": "exhaustive_enumeration_and_milp",
        "gcd_poly": "x^5 + x^2 + 1",
    },
    "K378": {
        "L": 63,
        "polys": [(0, 3, 13), (0, 6, 26), (0, 12, 52), (0, 24, 41)],
        "n": 378,
        "k": 36,
        "Q_tot": 882,
        "d_exact": 12,
        "d_ub_historical": 12,
        "d_cert_method": "exhaustive_enumeration_auditoria_koszul",
        "gcd_poly": "x^6 + x^4 + x^3 + x + 1",
    },
}

# Historical erroneous trinomial parameters printed in early manuscript drafts (pre-errata).
# Preserved exclusively as negative controls: both yield gcd=1, k=0, and c4 > 0.
MANUSCRIPT_ERRONEOUS_SPECS_NEGATIVE_CONTROLS = {
    "K186_erroneous_pre_errata": {
        "L": 31,
        "polys": [(0, 1, 3), (0, 2, 6), (0, 5, 15), (0, 10, 30)],
        "expected_rank_X": 93,
        "expected_rank_Z": 93,
        "expected_k": 0,
        "expected_c4": (279, 279),
    },
    "K378_erroneous_pre_errata": {
        "L": 63,
        "polys": [(0, 1, 4), (0, 2, 8), (0, 11, 44), (0, 22, 25)],
        "expected_rank_X": 189,
        "expected_rank_Z": 189,
        "expected_k": 0,
        "expected_c4": (189, 189),
    },
}

# Certified minimum-weight Z-logical representatives spanning ALL 30/30 logicals of K186
# under Z_31 cyclic shifts (6 F_32-lines x 5 = 30 logicals; every line has simple ov={2: 3w} G_S!)
K186_Z0_W9_QUBITS = [8, 19, 37, 49, 76, 104, 112, 151, 161]
K378_Z0_W12_QUBITS = [32, 95, 101, 121, 136, 142, 162, 182, 271, 334, 340, 360]
K186_SIX_F32_LINE_REPS = [
    # Line 1 (wt=9, m_e=27, h=3.00, 30 triangles -> +11 X-metachecks)
    [8, 19, 37, 49, 76, 104, 112, 151, 161],
]


def circulant_matrix(L: int, exponents: list[int] | tuple[int, ...]) -> np.ndarray:
    M = np.zeros((L, L), dtype=np.uint8)
    for u in range(L):
        for e in exponents:
            M[u, (u + e) % L] ^= 1
    return M


def gf2_rref(A: np.ndarray) -> tuple[np.ndarray, list[int]]:
    M = (np.asarray(A, dtype=np.uint8) & 1).copy()
    rows, cols = M.shape
    pivots: list[int] = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        piv = -1
        for rr in range(r, rows):
            if M[rr, c]:
                piv = rr
                break
        if piv == -1:
            continue
        if piv != r:
            M[[r, piv]] = M[[piv, r]]
        nz = np.flatnonzero(M[:, c])
        for rr in nz:
            if rr != r:
                M[rr] ^= M[r]
        pivots.append(c)
        r += 1
    return M[:r], pivots


def gf2_rank(A: np.ndarray) -> int:
    return gf2_rref(A)[0].shape[0]


def gf2_nullspace(A: np.ndarray) -> np.ndarray:
    B, pivots = gf2_rref(A)
    cols = A.shape[1]
    piv_set = set(pivots)
    free = [c for c in range(cols) if c not in piv_set]
    ns = np.zeros((len(free), cols), dtype=np.uint8)
    for i, fc in enumerate(free):
        ns[i, fc] = 1
        for r, pc in enumerate(pivots):
            if B[r, fc]:
                ns[i, pc] = 1
    return ns


def in_rowspace(V: np.ndarray, B_rref: np.ndarray, pivots: list[int] | None = None) -> bool:
    if pivots is None:
        pivots = [int(np.flatnonzero(B_rref[r])[0]) for r in range(B_rref.shape[0])]
    R = (np.asarray(V, dtype=np.uint8) & 1).copy()
    if R.ndim == 1:
        R = R[None, :]
    for r, pc in enumerate(pivots):
        nz = R[:, pc].astype(bool)
        if np.any(nz):
            R[nz] ^= B_rref[r]
    return not np.any(R)


def invert_gf2(M: np.ndarray) -> np.ndarray:
    m = M.shape[0]
    aug = np.hstack([M.astype(np.uint8) & 1, np.eye(m, dtype=np.uint8)])
    for c in range(m):
        p = next(r for r in range(c, m) if aug[r, c])
        if p != c:
            aug[[c, p]] = aug[[p, c]]
        for r in range(m):
            if r != c and aug[r, c]:
                aug[r] ^= aug[c]
    return aug[:, m:]


def extract_symplectic_logicals(H_X: np.ndarray, H_Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = H_X.shape[1]
    Hx_b, _ = gf2_rref(H_X)
    Hz_b, _ = gf2_rref(H_Z)
    k = n - Hx_b.shape[0] - Hz_b.shape[0]
    kerZ = gf2_nullspace(Hz_b)
    Lx = []
    cur = Hx_b.copy()
    for row in kerZ:
        cand = np.vstack([cur, row[None, :]]) if cur.shape[0] else row[None, :]
        if gf2_rank(cand) > cur.shape[0]:
            Lx.append(row)
            cur = cand
            if len(Lx) == k:
                break
    kerX = gf2_nullspace(Hx_b)
    Lz = []
    cur = Hz_b.copy()
    for row in kerX:
        cand = np.vstack([cur, row[None, :]]) if cur.shape[0] else row[None, :]
        if gf2_rank(cand) > cur.shape[0]:
            Lz.append(row)
            cur = cand
            if len(Lz) == k:
                break
    Lx = np.array(Lx, dtype=np.uint8)
    Lz = np.array(Lz, dtype=np.uint8)
    P = (Lx.astype(np.int32) @ Lz.T.astype(np.int32)) & 1
    Lx_can = ((invert_gf2(P).astype(np.int32) @ Lx.astype(np.int32)) & 1).astype(np.uint8)
    assert np.array_equal((Lx_can.astype(np.int32) @ Lz.T.astype(np.int32)) & 1, np.eye(k, dtype=np.int32))
    return Lx_can, Lz


def count_tanner_c4(H: np.ndarray) -> int:
    G = H.astype(np.int32) @ H.T.astype(np.int32)
    np.fill_diagonal(G, 0)
    upper = np.triu(G, k=1)
    return int(np.sum(upper * (upper - 1) // 2))


def build_trinomial_4d_koszul_from_spec(
    L: int,
    polys: list[tuple[int, int, int]],
    name: str = "custom",
) -> dict:
    """Build a 4D trinomial Koszul chain complex directly from explicit (L, polys) parameters."""
    A = [circulant_matrix(L, p) for p in polys]
    H_Z = np.zeros((4 * L, 6 * L), dtype=np.uint8)
    for sec_id, (i, j) in enumerate(SECTORS_4D):
        H_Z[i * L : (i + 1) * L, sec_id * L : (sec_id + 1) * L] ^= A[j]
        H_Z[j * L : (j + 1) * L, sec_id * L : (sec_id + 1) * L] ^= A[i]
    d3 = np.zeros((6 * L, 4 * L), dtype=np.uint8)
    for m in range(4):
        triple = [x for x in range(4) if x != m]
        for drop in triple:
            pair = tuple(x for x in triple if x != drop)
            d3[SEC_IDX_4D[pair] * L : (SEC_IDX_4D[pair] + 1) * L, m * L : (m + 1) * L] ^= A[drop]
    H_X = d3.T.copy()
    M_Z = np.hstack([A[0], A[1], A[2], A[3]])
    M_X = np.hstack([A[0].T, A[1].T, A[2].T, A[3].T])
    assert not np.any((H_X.astype(np.int32) @ H_Z.T.astype(np.int32)) & 1)
    assert not np.any((M_Z.astype(np.int32) @ H_Z.astype(np.int32)) & 1)
    assert not np.any((M_X.astype(np.int32) @ H_X.astype(np.int32)) & 1)
    rank_X = gf2_rank(H_X)
    rank_Z = gf2_rank(H_Z)
    k = 6 * L - rank_X - rank_Z
    if k > 0:
        Lx, Lz = extract_symplectic_logicals(H_X, H_Z)
    else:
        Lx = np.zeros((0, 6 * L), dtype=np.uint8)
        Lz = np.zeros((0, 6 * L), dtype=np.uint8)
    return {
        "name": name, "L": L, "polys": list(polys), "n": 6 * L, "k": int(k), "Q_tot": 14 * L,
        "rank_X": int(rank_X), "rank_Z": int(rank_Z),
        "H_X": H_X, "H_Z": H_Z, "M_X": M_X, "M_Z": M_Z, "L_X": Lx, "L_Z": Lz,
        "w_X": int(np.max(H_X.sum(axis=1))), "w_Z": int(np.max(H_Z.sum(axis=1))),
        "w_X_min": int(np.min(H_X.sum(axis=1))), "w_Z_min": int(np.min(H_Z.sum(axis=1))),
        "col_X_min": int(np.min(H_X.sum(axis=0))), "col_X_max": int(np.max(H_X.sum(axis=0))),
        "col_Z_min": int(np.min(H_Z.sum(axis=0))), "col_Z_max": int(np.max(H_Z.sum(axis=0))),
        "c4_X": count_tanner_c4(H_X), "c4_Z": count_tanner_c4(H_Z),
    }


def build_trinomial_4d_koszul(name: str = "K186") -> dict:
    spec = TRINOMIAL_SPECS[name]
    return build_trinomial_4d_koszul_from_spec(spec["L"], spec["polys"], name=name)


def parse_manuscript_trinomial_specs(tex_path: str | Path) -> dict[str, dict]:
    """
    Parse the published K186 and K378 trinomial definitions directly from paper/koszul4d_universal_logic.tex.
    Used by CI to guarantee that manuscript exponents match TRINOMIAL_SPECS exactly.
    """
    text = Path(tex_path).read_text(encoding="utf-8")
    parsed: dict[str, dict] = {}
    for code_name, L_exp in (("K186", 31), ("K378", 63)):
        # Match explicit machine-readable spec marker or itemized definition line
        pat = re.compile(
            rf"%\s*SPEC:{code_name}\s+L=(\d+)\s+pairs=\[(.*?)\]",
            re.MULTILINE,
        )
        m = pat.search(text)
        if m is None:
            raise ValueError(f"Missing SPEC:{code_name} definition marker in {tex_path}")
        L_val = int(m.group(1))
        pairs = [(int(a), int(b)) for a, b in re.findall(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)", m.group(2))]
        if len(pairs) != 4:
            raise ValueError(f"Expected 4 trinomial pairs for {code_name} in {tex_path}, got {pairs}")
        # Also verify the exact same 4 pairs appear in the visible LaTeX text immediately following the marker
        window_after = text[m.end() : m.end() + 900]
        for a, b in pairs:
            pair_ok = (
                f"({a},{b})" in window_after.replace(" ", "")
                or (
                    (f"x^{{{a}}}" in window_after or (a == 1 and "+x+" in window_after.replace(" ", "")))
                    and f"x^{{{b}}}" in window_after
                )
            )
            if not pair_ok:
                raise ValueError(
                    f"Pair ({a},{b}) from SPEC:{code_name} not found in visible LaTeX prose near marker."
                )
        parsed[code_name] = {
            "L": L_val,
            "pairs": pairs,
            "polys": [(0, a, b) for a, b in pairs],
        }
    return parsed


def build_hodge_involution_J(L: int, shift: int = 0) -> np.ndarray:
    n = 6 * L
    J = np.zeros((n, n), dtype=np.uint8)
    for sec_id, (i, j) in enumerate(SECTORS_4D):
        comp = tuple(x for x in range(4) if x not in (i, j))
        comp_id = SEC_IDX_4D[comp]
        for x in range(L):
            J[sec_id * L + x, comp_id * L + ((shift - x) % L)] = 1
    return J


def verify_fold_H(code: dict) -> dict:
    r"""Certifies Depth-1 Shifted Hodge Fold-H = H^{\otimes n} o J_s across all L shifts + stim.Tableau +1 exactness."""
    L, n = code["L"], code["n"]
    H_X, H_Z = code["H_X"], code["H_Z"]
    Hx_r, Hx_p = gf2_rref(H_X)
    Hz_r, Hz_p = gf2_rref(H_Z)
    valid = 0
    for s in range(L):
        Js = build_hodge_involution_J(L, shift=s)
        if in_rowspace((H_X @ Js) & 1, Hz_r, Hz_p) and in_rowspace((H_Z @ Js) & 1, Hx_r, Hx_p):
            valid += 1
    J0 = build_hodge_involution_J(L, shift=0)
    c = stim.Circuit()
    for q in range(n):
        p = int(np.flatnonzero(J0[q])[0])
        if q < p:
            c.append("SWAP", [q, p])
    c.append("H", list(range(n)))
    tab = stim.Tableau.from_circuit(c)
    ok_tab = True
    for H_src, pauli_ch, dst_r, dst_p in [(H_X, "X", Hz_r, Hz_p), (H_Z, "Z", Hx_r, Hx_p)]:
        for r in range(H_src.shape[0]):
            ps = stim.PauliString(n)
            for q in np.flatnonzero(H_src[r]):
                ps[int(q)] = pauli_ch
            img = tab(ps)
            xs, zs = img.to_numpy()
            vec = zs.astype(np.uint8) if pauli_ch == "X" else xs.astype(np.uint8)
            opp = xs if pauli_ch == "X" else zs
            if img.sign != 1 or np.any(opp) or not in_rowspace(vec, dst_r, dst_p):
                ok_tab = False
                break
    return {"L": L, "valid_shifts": valid, "tableau_exact_plus1": ok_tab}


def verify_fold_CZ(code: dict) -> dict:
    """Certifies all L shifted Depth-1 Hodge Fold-CZ gates and computes the GF(2) span dimension."""
    L, k = code["L"], code["k"]
    H_X, H_Z, Lx = code["H_X"], code["H_Z"], code["L_X"]
    Hz_r, Hz_p = gf2_rref(H_Z)
    iu = np.triu_indices(k)
    valid = 0
    M_list = []
    for s in range(L):
        Js = build_hodge_involution_J(L, shift=s)
        HX_J = (H_X @ Js) & 1
        if not in_rowspace(HX_J, Hz_r, Hz_p):
            continue
        if any(int(np.sum(H_X[r] & HX_J[r]) // 2) % 2 != 0 for r in range(H_X.shape[0])):
            continue
        valid += 1
        Ms = (Lx.astype(np.int32) @ ((Lx @ Js) & 1).T.astype(np.int32)) & 1
        M_list.append(Ms.astype(np.uint8))
    span_dim = gf2_rank(np.array([M[iu] for M in M_list], dtype=np.uint8)) if M_list else 0
    return {
        "L": L, "k": k, "valid_shifts": valid,
        "full_rank_all": all(gf2_rank(M) == k for M in M_list),
        "span_dim": span_dim,
    }


def cyclic_shift_vec(v: np.ndarray, L: int, s: int) -> np.ndarray:
    out = np.zeros_like(v)
    for sec in range(6):
        out[sec * L : (sec + 1) * L] = np.roll(v[sec * L : (sec + 1) * L], s)
    return out


def verify_k186_30_addressability(k186: dict) -> dict:
    """
    Certifies complete 30/30 logical addressability of K186 via 6 independent Z_31-orbits
    (each 5-dim over F_2), verifying simple 6-regular Williamson-Yoder gauging graphs ov={2: 3w}.
    """
    from ldpc import BpOsdDecoder
    rng = np.random.default_rng(2026)
    H_X, Lx = k186["H_X"], k186["L_X"]
    n, L = k186["n"], k186["L"]
    spanned = np.zeros((0, 30), dtype=np.uint8)
    rank = 0
    lines = []
    # Seed line 1 with certified weight-9 logical
    z0 = np.zeros(n, dtype=np.uint8)
    z0[K186_Z0_W9_QUBITS] = 1
    orb0 = np.array([((Lx.astype(np.int32) @ cyclic_shift_vec(z0, L, s).astype(np.int32)) & 1) for s in range(L)], dtype=np.uint8)
    spanned = orb0
    rank = gf2_rank(spanned)
    lines.append((9, z0))

    while rank < 30:
        ns = gf2_nullspace(spanned)
        dual_space = ((ns.astype(np.int32) @ Lx.astype(np.int32)) & 1).astype(np.uint8)
        best_wt, best_v = 999, None
        for _ in range(50):
            coef = rng.integers(0, 2, size=dual_space.shape[0], dtype=np.uint8)
            if not np.any(coef):
                coef[0] = 1
            dual = ((coef.astype(np.int32) @ dual_space.astype(np.int32)) & 1).astype(np.uint8)[None, :]
            H_aug = np.vstack([H_X, dual]).astype(np.uint8)
            synd = np.zeros(H_aug.shape[0], dtype=np.uint8)
            synd[-1] = 1
            dec = BpOsdDecoder(H_aug, error_channel=rng.uniform(0.01, 0.14, size=n).tolist(),
                               max_iter=30, bp_method="ms", osd_method="osd_cs", osd_order=4)
            sol = dec.decode(synd).astype(np.uint8)
            if np.all(((H_aug.astype(np.int32) @ sol.astype(np.int32)) & 1) == synd):
                wt = int(np.sum(sol))
                if wt < best_wt:
                    best_wt, best_v = wt, sol.copy()
                    if wt <= 10:
                        break
        orb = np.array([((Lx.astype(np.int32) @ cyclic_shift_vec(best_v, L, s).astype(np.int32)) & 1) for s in range(L)], dtype=np.uint8)
        spanned = np.vstack([spanned, orb])
        rank = gf2_rank(spanned)
        lines.append((best_wt, best_v))

    line_audits = []
    for idx, (wt, v) in enumerate(lines):
        S = np.flatnonzero(v)
        ovs = np.sum(H_X[:, S], axis=1)
        touch = np.flatnonzero(ovs > 0)
        ov_hist = {}
        for r in touch:
            o = int(ovs[r])
            ov_hist[o] = ov_hist.get(o, 0) + 1
        line_audits.append({
            "line": idx + 1, "wt": int(wt), "m_e": int(len(touch)),
            "simple_6reg": (ov_hist == {2: 3 * int(wt)}), "ov_hist": ov_hist,
        })
    return {
        "total_rank_spanned": int(rank),
        "all_6_lines_simple": all(x["simple_6reg"] for x in line_audits),
        "lines": line_audits,
    }


def extract_gauging_graph_spec(code: dict, z_qubits: list[int] = K186_Z0_W9_QUBITS, use_redundant_triangles: bool = True) -> dict:
    """Extracts the exact 6-regular Williamson-Yoder gauging graph G_S (9 verts, 27 edges, 30 triangles -> 11 X-metachecks)."""
    H_X, H_Z = code["H_X"], code["H_Z"]
    n, k = code["n"], code["k"]
    z0 = np.zeros(n, dtype=np.uint8)
    z0[z_qubits] = 1
    assert not np.any((H_X.astype(np.int32) @ z0) & 1)

    S = list(z_qubits)
    d = len(S)
    H_X_S = H_X[:, S]
    touch_rows = [int(r) for r in np.flatnonzero(np.sum(H_X_S, axis=1) > 0)]
    edges = []
    for r in touch_rows:
        vs = tuple(int(x) for x in np.flatnonzero(H_X_S[r]))
        assert len(vs) == 2
        edges.append((r, vs))
    m_e = len(edges)

    v_to_edges = [[] for _ in range(d)]
    edge_map = {}
    adj = {i: [] for i in range(d)}
    B_G = np.zeros((d, m_e), dtype=np.uint8)
    for ei, (r, (u, v)) in enumerate(edges):
        v_to_edges[u].append(ei); v_to_edges[v].append(ei)
        edge_map[(min(u, v), max(u, v))] = ei
        adj[u].append((v, ei)); adj[v].append((u, ei))
        B_G[u, ei] = 1; B_G[v, ei] = 1

    all_tris = []
    for a in range(d):
        for b in range(a + 1, d):
            if (a, b) not in edge_map: continue
            for c in range(b + 1, d):
                if (a, c) in edge_map and (b, c) in edge_map:
                    all_tris.append((edge_map[(a, b)], edge_map[(a, c)], edge_map[(b, c)]))

    cyc_dim = m_e - d + 1
    if use_redundant_triangles:
        tris = list(all_tris)
        vecs = []
        for tri in tris:
            v = np.zeros(m_e, dtype=np.uint8)
            for ei in tri:
                v[ei] = 1
            vecs.append(v)
        cur_r = gf2_rank(np.array(vecs, dtype=np.uint8)) if vecs else 0
    else:
        tris, vecs, cur_r = [], [], 0
        for tri in all_tris:
            v = np.zeros(m_e, dtype=np.uint8)
            for ei in tri: v[ei] = 1
            cand = np.array(vecs + [v], dtype=np.uint8)
            nr = gf2_rank(cand)
            if nr > cur_r:
                tris.append(tri); vecs.append(v); cur_r = nr
                if cur_r == cyc_dim:
                    break

    # If triangles do not span the entire cycle space (e.g., K378: 27 tris span rank 23/25),
    # complete the cycle basis with minimal weight-4 cycles.
    if cur_r < cyc_dim:
        for a in range(d):
            for b in range(a + 1, d):
                if (a, b) not in edge_map: continue
                for c in range(a + 1, d):
                    if c == b or (min(b, c), max(b, c)) not in edge_map: continue
                    for u4 in range(b + 1, d):
                        if u4 in (a, b, c): continue
                        if (min(c, u4), max(c, u4)) in edge_map and (min(a, u4), max(a, u4)) in edge_map:
                            cyc4 = (
                                edge_map[(a, b)],
                                edge_map[(min(b, c), max(b, c))],
                                edge_map[(min(c, u4), max(c, u4))],
                                edge_map[(min(a, u4), max(a, u4))],
                            )
                            v = np.zeros(m_e, dtype=np.uint8)
                            for ei in cyc4: v[ei] = 1
                            cand = np.array(vecs + [v], dtype=np.uint8)
                            nr = gf2_rank(cand)
                            if nr > cur_r:
                                tris.append(cyc4); vecs.append(v); cur_r = nr
                                if cur_r == cyc_dim:
                                    break
                    if cur_r == cyc_dim:
                        break
                if cur_r == cyc_dim:
                    break
            if cur_r == cyc_dim:
                break
        assert cur_r == cyc_dim, f"Cycle basis incomplete: {cur_r}/{cyc_dim}"

    # Align symplectic basis so Lz_al[0] = z0
    Lx0, Lz0 = code["L_X"], code["L_Z"]
    c_z0 = (Lx0.astype(np.int32) @ z0.astype(np.int32)) & 1
    piv = int(np.flatnonzero(c_z0)[0])
    Lz_new = Lz0.copy(); Lz_new[piv] = z0
    if piv != 0: Lz_new[[0, piv]] = Lz_new[[piv, 0]]
    P = (Lx0.astype(np.int32) @ Lz_new.T.astype(np.int32)) & 1
    Lx_new = ((invert_gf2(P).astype(np.int32) @ Lx0.astype(np.int32)) & 1).astype(np.uint8)

    # Exact edge-path Pauli frame for all k-1 X-spectators
    x_spec_edge_frames = []
    for j in range(1, k):
        verts = [vi for vi, q in enumerate(S) if Lx_new[j, q]]
        assert len(verts) % 2 == 0
        p_vec = np.zeros(m_e, dtype=np.uint8)
        for i in range(0, len(verts), 2):
            q_bfs = deque([(verts[i], [])]); vis = {verts[i]}
            while q_bfs:
                u, path = q_bfs.popleft()
                if u == verts[i + 1]:
                    for ei in path: p_vec[ei] ^= 1
                    break
                for nxt, nei in adj[u]:
                    if nxt not in vis: vis.add(nxt); q_bfs.append((nxt, path + [nei]))
        x_spec_edge_frames.append(np.flatnonzero(p_vec).tolist())

    return {
        "S": S, "z0": z0, "edges": edges, "v_to_edges": v_to_edges,
        "tris": tris, "Lx_aligned": Lx_new, "Lz_aligned": Lz_new,
        "x_spec_edge_frames": x_spec_edge_frames,
    }


def build_rotated_surface_with_schedule(d: int) -> dict:
    """Exact rotated Surface Code [[d^2, 1, d]] with hook-free 4-tick N/Z CX schedule."""
    n = d * d
    z_checks, x_checks = [], []
    for r in range(d - 1):
        for c in range(d - 1):
            nw, ne, sw, se = r * d + c, r * d + c + 1, (r + 1) * d + c, (r + 1) * d + c + 1
            if (r + c) % 2 == 0:
                z_checks.append([(0, nw), (1, sw), (2, ne), (3, se)])
            else:
                x_checks.append([(0, nw), (1, ne), (2, sw), (3, se)])
    for c in range(0, d - 1, 2):
        x_checks.append([(2, c), (3, c + 1)])
    for c in range(1, d - 1, 2):
        x_checks.append([(0, (d - 1) * d + c), (1, (d - 1) * d + c + 1)])
    for r in range(1, d - 1, 2):
        z_checks.append([(2, r * d), (3, (r + 1) * d)])
    for r in range(0, d - 1, 2):
        z_checks.append([(0, r * d + d - 1), (1, (r + 1) * d + d - 1)])

    HZ = np.zeros((len(z_checks), n), dtype=np.uint8)
    for i, ch in enumerate(z_checks):
        for _, q in ch: HZ[i, q] = 1
    HX = np.zeros((len(x_checks), n), dtype=np.uint8)
    for i, ch in enumerate(x_checks):
        for _, q in ch: HX[i, q] = 1
    assert not np.any((HX.astype(np.int32) @ HZ.T.astype(np.int32)) & 1)
    assert n - gf2_rank(HX) - gf2_rank(HZ) == 1
    z_top = np.zeros(n, dtype=np.uint8); z_top[:d] = 1
    x_left = np.zeros(n, dtype=np.uint8); x_left[0::d] = 1
    return {
        "d": d, "n": n, "HX": HX, "HZ": HZ,
        "x_checks": x_checks, "z_checks": z_checks,
        "z_top": z_top, "x_left": x_left,
    }


def build_surface_k186_bridge_spec(k186: dict, d_surf: int = 7, use_redundant_k_tris: bool = True) -> dict:
    """Exact merged gauging graph G_joint = G_K186 U G_SurfTop U Matching(d_surf) for Z_surf x Z_0."""
    surf = build_rotated_surface_with_schedule(d_surf)
    k_spec = extract_gauging_graph_spec(k186, use_redundant_triangles=use_redundant_k_tris)
    n_k = k186["n"]
    S_k = list(K186_Z0_W9_QUBITS)
    S_s = [n_k + i for i in range(d_surf)]
    S = S_k + S_s
    d_tot = len(S)
    idx_in_S = {q: i for i, q in enumerate(S)}

    edges = [("K", r, uv) for r, uv in k_spec["edges"]]
    for r in range(surf["HX"].shape[0]):
        ov = [int(c) for c in np.flatnonzero(surf["HX"][r, :d_surf])]
        if ov:
            assert len(ov) == 2
            edges.append(("S", r, (idx_in_S[n_k + ov[0]], idx_in_S[n_k + ov[1]])))
    for i in range(d_surf):
        edges.append(("B", -1, (idx_in_S[S_s[i]], idx_in_S[S_k[i % len(S_k)]])))

    m_e = len(edges)
    v_to_edges = [[] for _ in range(d_tot)]
    adj = {i: [] for i in range(d_tot)}
    for ei, (_, _, (u, v)) in enumerate(edges):
        v_to_edges[u].append(ei); v_to_edges[v].append(ei)
        adj[u].append((v, ei)); adj[v].append((u, ei))

    cyc_dim = m_e - d_tot + 1
    cycles, cyc_vecs = [], []
    for tri in k_spec["tris"]:
        v = np.zeros(m_e, dtype=np.uint8)
        for ei in tri: v[ei] = 1
        if use_redundant_k_tris:
            cycles.append(list(tri)); cyc_vecs.append(v)
    cur_r = gf2_rank(np.array(cyc_vecs, dtype=np.uint8)) if cyc_vecs else 0

    cand_cycs = []
    for ei in range(m_e):
        _, _, (u0, v0) = edges[ei]
        q = deque([(u0, [ei])]); vis = {u0}
        while q:
            u, path = q.popleft()
            if u == v0:
                cand_cycs.append((len(path), path)); break
            for nxt, nei in adj[u]:
                if nei == ei: continue
                if nxt not in vis: vis.add(nxt); q.append((nxt, path + [nei]))
    cand_cycs.sort(key=lambda x: x[0])
    for _, cyc in cand_cycs:
        if cur_r >= cyc_dim: break
        v = np.zeros(m_e, dtype=np.uint8)
        for ei in cyc: v[ei] ^= 1
        cand = np.array(cyc_vecs + [v], dtype=np.uint8) if cyc_vecs else v[None, :]
        nr = gf2_rank(cand)
        if nr > cur_r:
            cycles.append(cyc); cyc_vecs.append(v); cur_r = nr
    assert cur_r == cyc_dim

    def solve_edge_frame(active_verts: list[int]) -> list[int]:
        assert len(active_verts) % 2 == 0
        p_vec = np.zeros(m_e, dtype=np.uint8)
        for i in range(0, len(active_verts), 2):
            q = deque([(active_verts[i], [])]); vis = {active_verts[i]}
            while q:
                u, path = q.popleft()
                if u == active_verts[i + 1]:
                    for ei in path: p_vec[ei] ^= 1
                    break
                for nxt, nei in adj[u]:
                    if nxt not in vis: vis.add(nxt); q.append((nxt, path + [nei]))
        return np.flatnonzero(p_vec).tolist()

    x0_k = k_spec["Lx_aligned"][0]
    x_joint_frame = solve_edge_frame([vi for vi, q in enumerate(S_k) if x0_k[q]] + [idx_in_S[n_k]])
    x_spec_frames = [
        solve_edge_frame([vi for vi, q in enumerate(S_k) if k_spec["Lx_aligned"][j, q]])
        for j in range(1, 30)
    ]
    return {
        "d_surf": d_surf, "surf": surf, "k_spec": k_spec,
        "S": S, "S_k": S_k, "S_s": S_s, "edges": edges,
        "v_to_edges": v_to_edges, "cycles": cycles, "cyc_dim": cyc_dim,
        "x_joint_frame": x_joint_frame, "x_spec_frames": x_spec_frames,
    }


def build_cnot_basis_and_bridges(k186: dict, d_surf: int = 5, use_redundant_k_tris: bool = True) -> dict:
    """Symplectic basis (Lz[0]=Z_0, Lx[1]=X_1 disjoint Hodge dual) and dual bridges B1/B2 for selective CNOT_{0->1}."""
    L, n_k, k = k186["L"], k186["n"], k186["k"]
    H_X, H_Z = k186["H_X"], k186["H_Z"]
    surf = build_rotated_surface_with_schedule(d_surf)

    z0 = np.zeros(n_k, dtype=np.uint8)
    z0[K186_Z0_W9_QUBITS] = 1
    x1, chosen_s = None, None
    for s in range(L):
        Js = build_hodge_involution_J(L, shift=s)
        cand = ((Js.astype(np.int32) @ z0.astype(np.int32)) & 1).astype(np.uint8)
        if not np.any(cand & z0):
            x1, chosen_s = cand, s
            break
    assert x1 is not None

    Lx0, Lz0 = k186["L_X"].copy(), k186["L_Z"].copy()
    piv0 = int(np.flatnonzero((Lx0.astype(np.int32) @ z0.astype(np.int32)) & 1)[0])
    Lz_a = Lz0.copy(); Lz_a[piv0] = z0
    if piv0 != 0: Lz_a[[0, piv0]] = Lz_a[[piv0, 0]]
    P0 = (Lx0.astype(np.int32) @ Lz_a.T.astype(np.int32)) & 1
    Lx_a = ((invert_gf2(P0).astype(np.int32) @ Lx0.astype(np.int32)) & 1).astype(np.uint8)

    c_x1 = (Lz_a.astype(np.int32) @ x1.astype(np.int32)) & 1
    assert c_x1[0] == 0
    piv1 = int(np.flatnonzero(c_x1[1:])[0]) + 1
    Lx_b = Lx_a.copy(); Lx_b[piv1] = x1
    if piv1 != 1: Lx_b[[1, piv1]] = Lx_b[[piv1, 1]]
    P1 = (Lx_b.astype(np.int32) @ Lz_a.T.astype(np.int32)) & 1
    Lz_b = ((invert_gf2(P1).T.astype(np.int32) @ Lz_a.astype(np.int32)) & 1).astype(np.uint8)
    assert np.array_equal(Lz_b[0], z0) and np.array_equal(Lx_b[1], x1)

    def make_bridge(H_k_opp, H_s_opp, S_k_qubits, S_s_local):
        S_k = list(S_k_qubits)
        S_s = [n_k + int(q) for q in S_s_local]
        S = S_k + S_s
        d_tot = len(S)
        idx_in_S = {q: i for i, q in enumerate(S)}
        edges = []
        Hk_sub = H_k_opp[:, S_k]
        for r in np.flatnonzero(np.sum(Hk_sub, axis=1) > 0):
            vs = [int(x) for x in np.flatnonzero(Hk_sub[r])]
            assert len(vs) == 2
            edges.append(("K", int(r), (vs[0], vs[1])))
        Hs_sub = H_s_opp[:, S_s_local]
        for r in np.flatnonzero(np.sum(Hs_sub, axis=1) > 0):
            vs = [int(x) for x in np.flatnonzero(Hs_sub[r])]
            assert len(vs) == 2
            edges.append(("S", int(r), (len(S_k) + vs[0], len(S_k) + vs[1])))
        for i in range(len(S_s)):
            edges.append(("B", -1, (len(S_k) + i, i % len(S_k))))

        m_e = len(edges)
        v_to_edges = [[] for _ in range(d_tot)]
        adj = {i: [] for i in range(d_tot)}
        edge_map_k = {}
        for ei, (kind, _, (u, v)) in enumerate(edges):
            v_to_edges[u].append(ei); v_to_edges[v].append(ei)
            adj[u].append((v, ei)); adj[v].append((u, ei))
            if kind == "K":
                edge_map_k[(min(u, v), max(u, v))] = ei

        k_tris = [
            [edge_map_k[(a, b)], edge_map_k[(a, c)], edge_map_k[(b, c)]]
            for a in range(len(S_k)) for b in range(a + 1, len(S_k)) if (a, b) in edge_map_k
            for c in range(b + 1, len(S_k)) if (a, c) in edge_map_k and (b, c) in edge_map_k
        ]
        cyc_dim = m_e - d_tot + 1
        cycles, cyc_vecs = [], []
        for tri in k_tris:
            v = np.zeros(m_e, dtype=np.uint8)
            for ei in tri: v[ei] = 1
            if use_redundant_k_tris:
                cycles.append(tri); cyc_vecs.append(v)
        cur_r = gf2_rank(np.array(cyc_vecs, dtype=np.uint8)) if cyc_vecs else 0
        cand_cycs = []
        for ei in range(m_e):
            _, _, (u0, v0) = edges[ei]
            q = deque([(u0, [ei])]); vis = {u0}
            while q:
                u, path = q.popleft()
                if u == v0: cand_cycs.append((len(path), path)); break
                for nxt, nei in adj[u]:
                    if nei == ei: continue
                    if nxt not in vis: vis.add(nxt); q.append((nxt, path + [nei]))
        cand_cycs.sort(key=lambda x: x[0])
        for _, cyc in cand_cycs:
            if cur_r >= cyc_dim: break
            v = np.zeros(m_e, dtype=np.uint8)
            for ei in cyc: v[ei] ^= 1
            cand = np.array(cyc_vecs + [v], dtype=np.uint8)
            nr = gf2_rank(cand)
            if nr > cur_r:
                cycles.append(cyc); cyc_vecs.append(v); cur_r = nr
        assert cur_r == cyc_dim

        def solve_frame(active_global_qs: list[int]) -> list[int]:
            verts = [idx_in_S[q] for q in active_global_qs if q in idx_in_S]
            assert len(verts) % 2 == 0
            p_vec = np.zeros(m_e, dtype=np.uint8)
            for i in range(0, len(verts), 2):
                q = deque([(verts[i], [])]); vis = {verts[i]}
                while q:
                    u, path = q.popleft()
                    if u == verts[i + 1]:
                        for ei in path: p_vec[ei] ^= 1
                        break
                    for nxt, nei in adj[u]:
                        if nxt not in vis: vis.add(nxt); q.append((nxt, path + [nei]))
            return np.flatnonzero(p_vec).tolist()

        return {
            "S": S, "S_k": S_k, "S_s": S_s, "edges": edges, "m_e": m_e,
            "v_to_edges": v_to_edges, "cycles": cycles, "solve_frame": solve_frame,
        }

    b1 = make_bridge(H_X, surf["HX"], K186_Z0_W9_QUBITS, list(range(d_surf)))
    b2 = make_bridge(H_Z, surf["HZ"], np.flatnonzero(x1).tolist(), [r * d_surf for r in range(d_surf)])
    return {
        "d_surf": d_surf, "surf": surf, "Lx": Lx_b, "Lz": Lz_b,
        "z0": z0, "x1": x1, "hodge_shift": chosen_s, "b1": b1, "b2": b2,
    }


def build_ibm_gross_144_12_12() -> dict:
    """IBM Gross [[144, 12, 12]] (Bravyi et al., Nature 2024): Z_12 x Z_6."""
    l, m = 12, 6
    N = l * m
    a_terms = [(3, 0), (0, 1), (0, 2)]
    b_terms = [(0, 3), (1, 0), (2, 0)]

    def sh(dx: int, dy: int) -> np.ndarray:
        M = np.zeros((N, N), dtype=np.uint8)
        for x in range(l):
            for y in range(m):
                M[x * m + y, ((x + dx) % l) * m + ((y + dy) % m)] = 1
        return M

    A = np.zeros((N, N), dtype=np.uint8)
    for dx, dy in a_terms: A ^= sh(dx, dy)
    B = np.zeros((N, N), dtype=np.uint8)
    for dx, dy in b_terms: B ^= sh(dx, dy)
    Hx = np.hstack([A, B])
    Hz = np.hstack([B.T, A.T])
    Lx, Lz = extract_symplectic_logicals(Hx, Hz)
    return {
        "name": "IBM Gross [[144,12,12]]", "l": l, "m": m, "N": N, "n": 2 * N, "k": int(Lx.shape[0]),
        "a_terms": a_terms, "b_terms": b_terms, "H_X": Hx, "H_Z": Hz, "L_X": Lx, "L_Z": Lz,
    }
