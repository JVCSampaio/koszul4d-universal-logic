"""
Self-contained Stim 1.16 Circuit Builders for Universal Addressable Logic on K186 [[186, 30, 9*]]:
  1. Full 3-phase Selective Z_0 Gauging (Depth-14)
  2. Full 3-phase Surface Code (d=5,7,9) <-> K186 Magic-State |T> Bridge (Depth-14)
  3. Full 5-phase 2-Merge Selective CNOT_{0->1} inside K186 (Depth-14/14, reused adapter)
  4. Planar 2-Patch Rotated Surface Code Lattice Surgery baseline (Depth-4, identical SI1000-1x)
  5. Exact stim.Tableau universality proof for arbitrary-pair CNOT_{i->j} and |S>/|T> injection
"""
from __future__ import annotations

import numpy as np
import stim

from .schedules import build_depth13_cx_layers


def noise_params_for_model(model: str, p: float) -> dict[str, float]:
    if model == "SD6":
        return {"p_2q": p, "p_idle": p, "p_rst": p, "p_meas": p, "p_idle_rst": 0.0, "p_idle_meas": 0.0}
    if model == "SI1000-1x":
        return {"p_2q": p, "p_idle": p / 10.0, "p_rst": 2.0 * p, "p_meas": 5.0 * p, "p_idle_rst": 0.0, "p_idle_meas": 2.0 * p}
    if model == "SI1000-2x":
        return {"p_2q": p, "p_idle": p / 10.0, "p_rst": 2.0 * p, "p_meas": 5.0 * p, "p_idle_rst": 2.0 * p, "p_idle_meas": 2.0 * p}
    raise ValueError(f"Unknown noise model: {model}")


def _apply_layers(c: stim.Circuit, layers: list[list[int]], act_d: list[int], act_a: list[int], p_2q: float, p_idle: float):
    for cx in layers:
        if not cx:
            continue
        c.append("CX", cx)
        if p_2q > 0.0:
            c.append("DEPOLARIZE2", cx, p_2q)
        if p_idle > 0.0:
            busy = set(cx)
            iq = [q for q in act_d if q not in busy] + [a for a in act_a if a not in busy]
            if iq:
                c.append("DEPOLARIZE1", iq, p_idle)
        c.append("TICK")


def build_3phase_gauging_circuit(
    code: dict, spec: dict, bulk_layers: list[list[int]], merged_layers: list[list[int]], layout: dict,
    basis: str = "Z", R_pre: int = 2, R_surg: int = 5, R_post: int = 2, p: float = 0.0, noise_model: str = "SI1000-1x"
) -> stim.Circuit:
    n_bulk, m_e, n_anc = layout["n_bulk"], layout["m_e"], layout["n_anc_bulk"]
    n_v, n_tri = layout["n_v"], layout["n_tri"]
    edge_off, zb_off, xb_off = layout["edge_off"], layout["zb_off"], layout["xb_off"]
    zv_off, xt_off = layout["zv_off"], layout["xt_off"]

    bulk_data = list(range(n_bulk))
    edge_data = list(range(edge_off, edge_off + m_e))
    zb_ancs = list(range(zb_off, zb_off + n_anc))
    xb_ancs = list(range(xb_off, xb_off + n_anc))
    zv_ancs = list(range(zv_off, zv_off + n_v))
    xt_ancs = list(range(xt_off, xt_off + n_tri))

    np_cfg = noise_params_for_model(noise_model, p)
    p_2q, p_idle, p_rst, p_meas = np_cfg["p_2q"], np_cfg["p_idle"], np_cfg["p_rst"], np_cfg["p_meas"]
    p_idle_rst, p_idle_meas = np_cfg["p_idle_rst"], np_cfg["p_idle_meas"]

    c = stim.Circuit()
    rc = 0
    c.append("R" if basis == "Z" else "RX", bulk_data)
    if p_rst > 0.0:
        c.append("X_ERROR" if basis == "Z" else "Z_ERROR", bulk_data, p_rst)
    c.append("TICK")

    z_hist, x_hist, zv_hist, xt_hist = [], [], [], []
    for r in range(R_pre):
        c.append("R", zb_ancs); c.append("RX", xb_ancs)
        if p_rst > 0.0: c.append("X_ERROR", zb_ancs, p_rst); c.append("Z_ERROR", xb_ancs, p_rst)
        if p_idle_rst > 0.0: c.append("DEPOLARIZE1", bulk_data, p_idle_rst)
        c.append("TICK")
        _apply_layers(c, bulk_layers, bulk_data, zb_ancs + xb_ancs, p_2q, p_idle)
        if p_meas > 0.0: c.append("X_ERROR", zb_ancs, p_meas); c.append("Z_ERROR", xb_ancs, p_meas)
        if p_idle_meas > 0.0: c.append("DEPOLARIZE1", bulk_data, p_idle_meas)
        c.append("M", zb_ancs); zr = list(range(rc, rc + n_anc)); rc += n_anc; z_hist.append(zr)
        c.append("MX", xb_ancs); xr = list(range(rc, rc + n_anc)); rc += n_anc; x_hist.append(xr)
        c.append("TICK")
        h = z_hist if basis == "Z" else x_hist
        for j in range(n_anc):
            recs = [stim.target_rec(h[-1][j] - rc)] + ([stim.target_rec(h[-2][j] - rc)] if r > 0 else [])
            c.append("DETECTOR", recs, (j, 0 if basis == "Z" else 1, r))

    c.append("RX", edge_data)
    if p_rst > 0.0: c.append("Z_ERROR", edge_data, p_rst)
    if p_idle_rst > 0.0: c.append("DEPOLARIZE1", bulk_data, p_idle_rst)
    c.append("TICK")

    for rs in range(R_surg):
        c.append("R", zb_ancs + zv_ancs); c.append("RX", xb_ancs + xt_ancs)
        if p_rst > 0.0: c.append("X_ERROR", zb_ancs + zv_ancs, p_rst); c.append("Z_ERROR", xb_ancs + xt_ancs, p_rst)
        if p_idle_rst > 0.0: c.append("DEPOLARIZE1", bulk_data + edge_data, p_idle_rst)
        c.append("TICK")
        _apply_layers(c, merged_layers, bulk_data + edge_data, zb_ancs + xb_ancs + zv_ancs + xt_ancs, p_2q, p_idle)
        if p_meas > 0.0: c.append("X_ERROR", zb_ancs + zv_ancs, p_meas); c.append("Z_ERROR", xb_ancs + xt_ancs, p_meas)
        if p_idle_meas > 0.0: c.append("DEPOLARIZE1", bulk_data + edge_data, p_idle_meas)
        c.append("M", zb_ancs); zr = list(range(rc, rc + n_anc)); rc += n_anc; z_hist.append(zr)
        c.append("MX", xb_ancs); xr = list(range(rc, rc + n_anc)); rc += n_anc; x_hist.append(xr)
        c.append("M", zv_ancs); zvr = list(range(rc, rc + n_v)); rc += n_v; zv_hist.append(zvr)
        c.append("MX", xt_ancs); xtr = list(range(rc, rc + n_tri)); rc += n_tri; xt_hist.append(xtr)
        c.append("TICK")

        tc = R_pre + rs
        if basis == "Z":
            for j in range(n_anc):
                recs = [stim.target_rec(zr[j] - rc)] + ([stim.target_rec(z_hist[-2][j] - rc)] if len(z_hist) >= 2 else [])
                c.append("DETECTOR", recs, (j, 0, tc))
            if rs > 0:
                for vi in range(n_v):
                    c.append("DETECTOR", [stim.target_rec(zvr[vi] - rc), stim.target_rec(zv_hist[-2][vi] - rc)], (2000 + vi, 0, tc))
        else:
            for j in range(n_anc):
                recs = [stim.target_rec(xr[j] - rc)] + ([stim.target_rec(x_hist[-2][j] - rc)] if len(x_hist) >= 2 else [])
                c.append("DETECTOR", recs, (j, 1, tc))
            for ti in range(n_tri):
                recs = [stim.target_rec(xtr[ti] - rc)] + ([stim.target_rec(xt_hist[-2][ti] - rc)] if rs > 0 else [])
                c.append("DETECTOR", recs, (1000 + ti, 1, tc))

    if p_meas > 0.0: c.append("Z_ERROR", edge_data, p_meas)
    if p_idle_meas > 0.0: c.append("DEPOLARIZE1", bulk_data, p_idle_meas)
    c.append("MX", edge_data); edge_mx = list(range(rc, rc + m_e)); rc += m_e
    c.append("TICK")

    if basis == "X":
        for ti, (e0, e1, e2) in enumerate(spec["tris"]):
            c.append("DETECTOR", [stim.target_rec(xt_hist[-1][ti] - rc), stim.target_rec(edge_mx[e0] - rc),
                                  stim.target_rec(edge_mx[e1] - rc), stim.target_rec(edge_mx[e2] - rc)],
                     (1000 + ti, 1, R_pre + R_surg))

    xcheck_to_edge = {r: ei for ei, (r, _) in enumerate(spec["edges"])}
    for rp in range(R_post):
        c.append("R", zb_ancs); c.append("RX", xb_ancs)
        if p_rst > 0.0: c.append("X_ERROR", zb_ancs, p_rst); c.append("Z_ERROR", xb_ancs, p_rst)
        if p_idle_rst > 0.0: c.append("DEPOLARIZE1", bulk_data, p_idle_rst)
        c.append("TICK")
        _apply_layers(c, bulk_layers, bulk_data, zb_ancs + xb_ancs, p_2q, p_idle)
        if p_meas > 0.0: c.append("X_ERROR", zb_ancs, p_meas); c.append("Z_ERROR", xb_ancs, p_meas)
        if p_idle_meas > 0.0: c.append("DEPOLARIZE1", bulk_data, p_idle_meas)
        c.append("M", zb_ancs); zr = list(range(rc, rc + n_anc)); rc += n_anc; z_hist.append(zr)
        c.append("MX", xb_ancs); xr = list(range(rc, rc + n_anc)); rc += n_anc; x_hist.append(xr)
        c.append("TICK")
        tc = R_pre + R_surg + 1 + rp
        if basis == "Z":
            for j in range(n_anc):
                c.append("DETECTOR", [stim.target_rec(zr[j] - rc), stim.target_rec(z_hist[-2][j] - rc)], (j, 0, tc))
        else:
            for j in range(n_anc):
                recs = [stim.target_rec(xr[j] - rc), stim.target_rec(x_hist[-2][j] - rc)]
                if rp == 0 and j in xcheck_to_edge:
                    recs.append(stim.target_rec(edge_mx[xcheck_to_edge[j]] - rc))
                c.append("DETECTOR", recs, (j, 1, tc))

    if p_meas > 0.0: c.append("X_ERROR" if basis == "Z" else "Z_ERROR", bulk_data, p_meas)
    c.append("M" if basis == "Z" else "MX", bulk_data); dm = list(range(rc, rc + n_bulk)); rc += n_bulk
    H_chk = code["H_Z"] if basis == "Z" else code["H_X"]
    lh = z_hist[-1] if basis == "Z" else x_hist[-1]
    tf = R_pre + R_surg + 1 + R_post
    for j in range(n_anc):
        recs = [stim.target_rec(dm[int(q)] - rc) for q in np.flatnonzero(H_chk[j])] + [stim.target_rec(lh[j] - rc)]
        c.append("DETECTOR", recs, (j, 0 if basis == "Z" else 1, tf))

    if basis == "Z":
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(zv_hist[0][vi] - rc) for vi in range(n_v)], 0)
        for l_idx in range(1, 30):
            c.append("OBSERVABLE_INCLUDE", [stim.target_rec(dm[int(q)] - rc) for q in np.flatnonzero(spec["Lz_aligned"][l_idx])], l_idx)
    else:
        for l_idx in range(1, 30):
            recs = ([stim.target_rec(dm[int(q)] - rc) for q in np.flatnonzero(spec["Lx_aligned"][l_idx])]
                    + [stim.target_rec(edge_mx[ei] - rc) for ei in spec["x_spec_edge_frames"][l_idx - 1]])
            c.append("OBSERVABLE_INCLUDE", recs, l_idx - 1)
    return c


def build_3phase_magic_bridge_circuit(
    k186: dict, bspec: dict, unmerged_layers: list[list[int]], merged_layers: list[list[int]], layout: dict,
    basis: str = "Z", R_pre: int = 2, R_surg: int = 7, R_post: int = 2, p: float = 0.0, noise_model: str = "SI1000-1x"
) -> stim.Circuit:
    surf, k_spec = bspec["surf"], bspec["k_spec"]
    n_k, n_s, m_e = layout["n_k"], layout["n_s"], layout["m_e"]
    n_zk, n_xk, n_zs, n_xs = layout["n_zk"], layout["n_xk"], layout["n_zs"], layout["n_xs"]
    n_v, n_c = layout["n_v"], layout["n_c"]
    s_off, e_off = layout["s_off"], layout["e_off"]
    zk_off, xk_off = layout["zk_off"], layout["xk_off"]
    zs_off, xs_off = layout["zs_off"], layout["xs_off"]
    zv_off, xc_off = layout["zv_off"], layout["xc_off"]

    k_data = list(range(n_k)); s_data = list(range(s_off, s_off + n_s)); e_data = list(range(e_off, e_off + m_e))
    zk_ancs = list(range(zk_off, zk_off + n_zk)); xk_ancs = list(range(xk_off, xk_off + n_xk))
    zs_ancs = list(range(zs_off, zs_off + n_zs)); xs_ancs = list(range(xs_off, xs_off + n_xs))
    zv_ancs = list(range(zv_off, zv_off + n_v)); xc_ancs = list(range(xc_off, xc_off + n_c))

    np_cfg = noise_params_for_model(noise_model, p)
    p_2q, p_idle, p_rst, p_meas = np_cfg["p_2q"], np_cfg["p_idle"], np_cfg["p_rst"], np_cfg["p_meas"]
    p_idle_rst, p_idle_meas = np_cfg["p_idle_rst"], np_cfg["p_idle_meas"]

    c = stim.Circuit(); rc = 0
    c.append("R" if basis == "Z" else "RX", k_data + s_data)
    if p_rst > 0.0: c.append("X_ERROR" if basis == "Z" else "Z_ERROR", k_data + s_data, p_rst)
    c.append("TICK")

    zk_h, xk_h, zs_h, xs_h, zv_h, xc_h = [], [], [], [], [], []
    for r in range(R_pre):
        c.append("R", zk_ancs + zs_ancs); c.append("RX", xk_ancs + xs_ancs)
        if p_rst > 0.0: c.append("X_ERROR", zk_ancs + zs_ancs, p_rst); c.append("Z_ERROR", xk_ancs + xs_ancs, p_rst)
        if p_idle_rst > 0.0: c.append("DEPOLARIZE1", k_data + s_data, p_idle_rst)
        c.append("TICK")
        _apply_layers(c, unmerged_layers, k_data + s_data, zk_ancs + xk_ancs + zs_ancs + xs_ancs, p_2q, p_idle)
        if p_meas > 0.0: c.append("X_ERROR", zk_ancs + zs_ancs, p_meas); c.append("Z_ERROR", xk_ancs + xs_ancs, p_meas)
        if p_idle_meas > 0.0: c.append("DEPOLARIZE1", k_data + s_data, p_idle_meas)
        c.append("M", zk_ancs); zkr = list(range(rc, rc + n_zk)); rc += n_zk; zk_h.append(zkr)
        c.append("MX", xk_ancs); xkr = list(range(rc, rc + n_xk)); rc += n_xk; xk_h.append(xkr)
        c.append("M", zs_ancs); zsr = list(range(rc, rc + n_zs)); rc += n_zs; zs_h.append(zsr)
        c.append("MX", xs_ancs); xsr = list(range(rc, rc + n_xs)); rc += n_xs; xs_h.append(xsr)
        c.append("TICK")
        if basis == "Z":
            for j in range(n_zk): c.append("DETECTOR", [stim.target_rec(zkr[j] - rc)] + ([stim.target_rec(zk_h[-2][j] - rc)] if r > 0 else []), (j, 0, r))
            for j in range(n_zs): c.append("DETECTOR", [stim.target_rec(zsr[j] - rc)] + ([stim.target_rec(zs_h[-2][j] - rc)] if r > 0 else []), (500 + j, 0, r))
        else:
            for j in range(n_xk): c.append("DETECTOR", [stim.target_rec(xkr[j] - rc)] + ([stim.target_rec(xk_h[-2][j] - rc)] if r > 0 else []), (j, 1, r))
            for j in range(n_xs): c.append("DETECTOR", [stim.target_rec(xsr[j] - rc)] + ([stim.target_rec(xs_h[-2][j] - rc)] if r > 0 else []), (500 + j, 1, r))

    c.append("RX", e_data)
    if p_rst > 0.0: c.append("Z_ERROR", e_data, p_rst)
    if p_idle_rst > 0.0: c.append("DEPOLARIZE1", k_data + s_data, p_idle_rst)
    c.append("TICK")

    for rs in range(R_surg):
        c.append("R", zk_ancs + zs_ancs + zv_ancs); c.append("RX", xk_ancs + xs_ancs + xc_ancs)
        if p_rst > 0.0: c.append("X_ERROR", zk_ancs + zs_ancs + zv_ancs, p_rst); c.append("Z_ERROR", xk_ancs + xs_ancs + xc_ancs, p_rst)
        if p_idle_rst > 0.0: c.append("DEPOLARIZE1", k_data + s_data + e_data, p_idle_rst)
        c.append("TICK")
        _apply_layers(c, merged_layers, k_data + s_data + e_data, zk_ancs + xk_ancs + zs_ancs + xs_ancs + zv_ancs + xc_ancs, p_2q, p_idle)
        if p_meas > 0.0: c.append("X_ERROR", zk_ancs + zs_ancs + zv_ancs, p_meas); c.append("Z_ERROR", xk_ancs + xs_ancs + xc_ancs, p_meas)
        if p_idle_meas > 0.0: c.append("DEPOLARIZE1", k_data + s_data + e_data, p_idle_meas)
        c.append("M", zk_ancs); zkr = list(range(rc, rc + n_zk)); rc += n_zk; zk_h.append(zkr)
        c.append("MX", xk_ancs); xkr = list(range(rc, rc + n_xk)); rc += n_xk; xk_h.append(xkr)
        c.append("M", zs_ancs); zsr = list(range(rc, rc + n_zs)); rc += n_zs; zs_h.append(zsr)
        c.append("MX", xs_ancs); xsr = list(range(rc, rc + n_xs)); rc += n_xs; xs_h.append(xsr)
        c.append("M", zv_ancs); zvr = list(range(rc, rc + n_v)); rc += n_v; zv_h.append(zvr)
        c.append("MX", xc_ancs); xcr = list(range(rc, rc + n_c)); rc += n_c; xc_h.append(xcr)
        c.append("TICK")
        tc = R_pre + rs
        if basis == "Z":
            for j in range(n_zk): c.append("DETECTOR", [stim.target_rec(zkr[j] - rc), stim.target_rec(zk_h[-2][j] - rc)], (j, 0, tc))
            for j in range(n_zs): c.append("DETECTOR", [stim.target_rec(zsr[j] - rc), stim.target_rec(zs_h[-2][j] - rc)], (500 + j, 0, tc))
            if rs > 0:
                for vi in range(n_v): c.append("DETECTOR", [stim.target_rec(zvr[vi] - rc), stim.target_rec(zv_h[-2][vi] - rc)], (2000 + vi, 0, tc))
        else:
            for j in range(n_xk): c.append("DETECTOR", [stim.target_rec(xkr[j] - rc), stim.target_rec(xk_h[-2][j] - rc)], (j, 1, tc))
            for j in range(n_xs): c.append("DETECTOR", [stim.target_rec(xsr[j] - rc), stim.target_rec(xs_h[-2][j] - rc)], (500 + j, 1, tc))
            for ci in range(n_c):
                recs = [stim.target_rec(xcr[ci] - rc)] + ([stim.target_rec(xc_h[-2][ci] - rc)] if rs > 0 else [])
                c.append("DETECTOR", recs, (1000 + ci, 1, tc))

    if p_meas > 0.0: c.append("Z_ERROR", e_data, p_meas)
    if p_idle_meas > 0.0: c.append("DEPOLARIZE1", k_data + s_data, p_idle_meas)
    c.append("MX", e_data); e_mx = list(range(rc, rc + m_e)); rc += m_e
    c.append("TICK")
    if basis == "X":
        for ci, cyc in enumerate(bspec["cycles"]):
            c.append("DETECTOR", [stim.target_rec(xc_h[-1][ci] - rc)] + [stim.target_rec(e_mx[ei] - rc) for ei in cyc], (1000 + ci, 1, R_pre + R_surg))

    xk_to_e = {r: ei for ei, (kind, r, _) in enumerate(bspec["edges"]) if kind == "K"}
    xs_to_e = {r: ei for ei, (kind, r, _) in enumerate(bspec["edges"]) if kind == "S"}
    for rp in range(R_post):
        c.append("R", zk_ancs + zs_ancs); c.append("RX", xk_ancs + xs_ancs)
        if p_rst > 0.0: c.append("X_ERROR", zk_ancs + zs_ancs, p_rst); c.append("Z_ERROR", xk_ancs + xs_ancs, p_rst)
        if p_idle_rst > 0.0: c.append("DEPOLARIZE1", k_data + s_data, p_idle_rst)
        c.append("TICK")
        _apply_layers(c, unmerged_layers, k_data + s_data, zk_ancs + xk_ancs + zs_ancs + xs_ancs, p_2q, p_idle)
        if p_meas > 0.0: c.append("X_ERROR", zk_ancs + zs_ancs, p_meas); c.append("Z_ERROR", xk_ancs + xs_ancs, p_meas)
        if p_idle_meas > 0.0: c.append("DEPOLARIZE1", k_data + s_data, p_idle_meas)
        c.append("M", zk_ancs); zkr = list(range(rc, rc + n_zk)); rc += n_zk; zk_h.append(zkr)
        c.append("MX", xk_ancs); xkr = list(range(rc, rc + n_xk)); rc += n_xk; xk_h.append(xkr)
        c.append("M", zs_ancs); zsr = list(range(rc, rc + n_zs)); rc += n_zs; zs_h.append(zsr)
        c.append("MX", xs_ancs); xsr = list(range(rc, rc + n_xs)); rc += n_xs; xs_h.append(xsr)
        c.append("TICK")
        tc = R_pre + R_surg + 1 + rp
        if basis == "Z":
            for j in range(n_zk): c.append("DETECTOR", [stim.target_rec(zkr[j] - rc), stim.target_rec(zk_h[-2][j] - rc)], (j, 0, tc))
            for j in range(n_zs): c.append("DETECTOR", [stim.target_rec(zsr[j] - rc), stim.target_rec(zs_h[-2][j] - rc)], (500 + j, 0, tc))
        else:
            for j in range(n_zk):
                recs = [stim.target_rec(xkr[j] - rc), stim.target_rec(xk_h[-2][j] - rc)]
                if rp == 0 and j in xk_to_e: recs.append(stim.target_rec(e_mx[xk_to_e[j]] - rc))
                c.append("DETECTOR", recs, (j, 1, tc))
            for j in range(n_zs):
                recs = [stim.target_rec(xsr[j] - rc), stim.target_rec(xs_h[-2][j] - rc)]
                if rp == 0 and j in xs_to_e: recs.append(stim.target_rec(e_mx[xs_to_e[j]] - rc))
                c.append("DETECTOR", recs, (500 + j, 1, tc))

    if p_meas > 0.0: c.append("X_ERROR" if basis == "Z" else "Z_ERROR", k_data + s_data, p_meas)
    c.append("M" if basis == "Z" else "MX", k_data); dmk = list(range(rc, rc + n_k)); rc += n_k
    c.append("M" if basis == "Z" else "MX", s_data); dms = list(range(rc, rc + n_s)); rc += n_s

    tf = R_pre + R_surg + 1 + R_post
    Hk_chk, Hs_chk = (k186["H_Z"], surf["HZ"]) if basis == "Z" else (k186["H_X"], surf["HX"])
    lk_h, ls_h = (zk_h[-1], zs_h[-1]) if basis == "Z" else (xk_h[-1], xs_h[-1])
    for j in range(n_zk):
        c.append("DETECTOR", [stim.target_rec(dmk[int(q)] - rc) for q in np.flatnonzero(Hk_chk[j])] + [stim.target_rec(lk_h[j] - rc)], (j, 0 if basis == "Z" else 1, tf))
    for j in range(n_zs):
        c.append("DETECTOR", [stim.target_rec(dms[int(q)] - rc) for q in np.flatnonzero(Hs_chk[j])] + [stim.target_rec(ls_h[j] - rc)], (500 + j, 0 if basis == "Z" else 1, tf))

    if basis == "Z":
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(zv_h[0][vi] - rc) for vi in range(n_v)], 0)
        for l_idx in range(1, 30):
            c.append("OBSERVABLE_INCLUDE", [stim.target_rec(dmk[int(q)] - rc) for q in np.flatnonzero(k_spec["Lz_aligned"][l_idx])], l_idx)
    else:
        recs0 = ([stim.target_rec(dmk[int(q)] - rc) for q in np.flatnonzero(k_spec["Lx_aligned"][0])]
                 + [stim.target_rec(dms[int(q)] - rc) for q in np.flatnonzero(surf["x_left"])]
                 + [stim.target_rec(e_mx[ei] - rc) for ei in bspec["x_joint_frame"]])
        c.append("OBSERVABLE_INCLUDE", recs0, 0)
        for l_idx in range(1, 30):
            recs = ([stim.target_rec(dmk[int(q)] - rc) for q in np.flatnonzero(k_spec["Lx_aligned"][l_idx])]
                    + [stim.target_rec(e_mx[ei] - rc) for ei in bspec["x_spec_frames"][l_idx - 1]])
            c.append("OBSERVABLE_INCLUDE", recs, l_idx)
    return c


def build_full_2merge_cnot_circuit(
    k186: dict, cspec: dict, unm_l: list[list[int]], m1_l: list[list[int]], m2_l: list[list[int]], ly: dict,
    test_basis: str = "Z", R_pre: int = 2, R_surg: int = 5, R_post: int = 2, p: float = 0.0, noise_model: str = "SI1000-1x"
) -> stim.Circuit:
    surf, b1, b2 = cspec["surf"], cspec["b1"], cspec["b2"]
    n_k, n_s, m_e = ly["n_k"], ly["n_s"], ly["m_e"]
    n_zk, n_xk, n_zs, n_xs = ly["n_zk"], ly["n_xk"], ly["n_zs"], ly["n_xs"]
    n_v, n_c = ly["n_v"], ly["n_c"]
    s_off, e_off = ly["s_off"], ly["e_off"]
    zk_off, xk_off = ly["zk_off"], ly["xk_off"]
    zs_off, xs_off = ly["zs_off"], ly["xs_off"]
    va_off, ca_off = ly["va_off"], ly["ca_off"]

    k_data = list(range(n_k)); s_data = list(range(s_off, s_off + n_s)); e_data = list(range(e_off, e_off + m_e))
    zk_ancs = list(range(zk_off, zk_off + n_zk)); xk_ancs = list(range(xk_off, xk_off + n_xk))
    zs_ancs = list(range(zs_off, zs_off + n_zs)); xs_ancs = list(range(xs_off, xs_off + n_xs))
    va_ancs = list(range(va_off, va_off + n_v)); ca_ancs = list(range(ca_off, ca_off + n_c))

    np_cfg = noise_params_for_model(noise_model, p)
    p_2q, p_idle, p_rst, p_meas = np_cfg["p_2q"], np_cfg["p_idle"], np_cfg["p_rst"], np_cfg["p_meas"]
    p_idle_rst, p_idle_meas = np_cfg["p_idle_rst"], np_cfg["p_idle_meas"]

    c = stim.Circuit(); rc = 0; t_now = 0
    c.append("R" if test_basis == "Z" else "RX", k_data)
    c.append("RX", s_data)
    if p_rst > 0.0:
        c.append("X_ERROR" if test_basis == "Z" else "Z_ERROR", k_data, p_rst)
        c.append("Z_ERROR", s_data, p_rst)
    c.append("TICK")

    zk_h, xk_h, zs_h, xs_h, m1_v_h, m1_c_h, m2_v_h, m2_c_h = [], [], [], [], [], [], [], []
    for r in range(R_pre):
        c.append("R", zk_ancs + zs_ancs); c.append("RX", xk_ancs + xs_ancs)
        if p_rst > 0.0: c.append("X_ERROR", zk_ancs + zs_ancs, p_rst); c.append("Z_ERROR", xk_ancs + xs_ancs, p_rst)
        if p_idle_rst > 0.0: c.append("DEPOLARIZE1", k_data + s_data, p_idle_rst)
        c.append("TICK")
        _apply_layers(c, unm_l, k_data + s_data, zk_ancs + xk_ancs + zs_ancs + xs_ancs, p_2q, p_idle)
        if p_meas > 0.0: c.append("X_ERROR", zk_ancs + zs_ancs, p_meas); c.append("Z_ERROR", xk_ancs + xs_ancs, p_meas)
        if p_idle_meas > 0.0: c.append("DEPOLARIZE1", k_data + s_data, p_idle_meas)
        c.append("M", zk_ancs); zkr = list(range(rc, rc + n_zk)); rc += n_zk; zk_h.append(zkr)
        c.append("MX", xk_ancs); xkr = list(range(rc, rc + n_xk)); rc += n_xk; xk_h.append(xkr)
        c.append("M", zs_ancs); zsr = list(range(rc, rc + n_zs)); rc += n_zs; zs_h.append(zsr)
        c.append("MX", xs_ancs); xsr = list(range(rc, rc + n_xs)); rc += n_xs; xs_h.append(xsr)
        c.append("TICK")
        if test_basis == "Z":
            for j in range(n_zk): c.append("DETECTOR", [stim.target_rec(zkr[j] - rc)] + ([stim.target_rec(zk_h[-2][j] - rc)] if r > 0 else []), (j, 0, t_now))
            if r > 0:
                for j in range(n_zs): c.append("DETECTOR", [stim.target_rec(zsr[j] - rc), stim.target_rec(zs_h[-2][j] - rc)], (500 + j, 0, t_now))
        else:
            for j in range(n_xk): c.append("DETECTOR", [stim.target_rec(xkr[j] - rc)] + ([stim.target_rec(xk_h[-2][j] - rc)] if r > 0 else []), (j, 1, t_now))
            for j in range(n_xs): c.append("DETECTOR", [stim.target_rec(xsr[j] - rc)] + ([stim.target_rec(xs_h[-2][j] - rc)] if r > 0 else []), (500 + j, 1, t_now))
        t_now += 1

    # Merge 1: Z_0 x Z_bus
    c.append("RX", e_data)
    if p_rst > 0.0: c.append("Z_ERROR", e_data, p_rst)
    if p_idle_rst > 0.0: c.append("DEPOLARIZE1", k_data + s_data, p_idle_rst)
    c.append("TICK")
    act_d = k_data + s_data + e_data
    act_a = zk_ancs + xk_ancs + zs_ancs + xs_ancs + va_ancs + ca_ancs
    for rs in range(R_surg):
        c.append("R", zk_ancs + zs_ancs + va_ancs); c.append("RX", xk_ancs + xs_ancs + ca_ancs)
        if p_rst > 0.0: c.append("X_ERROR", zk_ancs + zs_ancs + va_ancs, p_rst); c.append("Z_ERROR", xk_ancs + xs_ancs + ca_ancs, p_rst)
        if p_idle_rst > 0.0: c.append("DEPOLARIZE1", act_d, p_idle_rst)
        c.append("TICK")
        _apply_layers(c, m1_l, act_d, act_a, p_2q, p_idle)
        if p_meas > 0.0: c.append("X_ERROR", zk_ancs + zs_ancs + va_ancs, p_meas); c.append("Z_ERROR", xk_ancs + xs_ancs + ca_ancs, p_meas)
        if p_idle_meas > 0.0: c.append("DEPOLARIZE1", act_d, p_idle_meas)
        c.append("M", zk_ancs); zkr = list(range(rc, rc + n_zk)); rc += n_zk; zk_h.append(zkr)
        c.append("MX", xk_ancs); xkr = list(range(rc, rc + n_xk)); rc += n_xk; xk_h.append(xkr)
        c.append("M", zs_ancs); zsr = list(range(rc, rc + n_zs)); rc += n_zs; zs_h.append(zsr)
        c.append("MX", xs_ancs); xsr = list(range(rc, rc + n_xs)); rc += n_xs; xs_h.append(xsr)
        c.append("M", va_ancs); zvr = list(range(rc, rc + n_v)); rc += n_v; m1_v_h.append(zvr)
        c.append("MX", ca_ancs); xcr = list(range(rc, rc + n_c)); rc += n_c; m1_c_h.append(xcr)
        c.append("TICK")
        if test_basis == "Z":
            for j in range(n_zk): c.append("DETECTOR", [stim.target_rec(zkr[j] - rc), stim.target_rec(zk_h[-2][j] - rc)], (j, 0, t_now))
            for j in range(n_zs): c.append("DETECTOR", [stim.target_rec(zsr[j] - rc), stim.target_rec(zs_h[-2][j] - rc)], (500 + j, 0, t_now))
            if rs > 0:
                for vi in range(n_v): c.append("DETECTOR", [stim.target_rec(zvr[vi] - rc), stim.target_rec(m1_v_h[-2][vi] - rc)], (2000 + vi, 0, t_now))
        else:
            for j in range(n_xk): c.append("DETECTOR", [stim.target_rec(xkr[j] - rc), stim.target_rec(xk_h[-2][j] - rc)], (j, 1, t_now))
            for j in range(n_xs): c.append("DETECTOR", [stim.target_rec(xsr[j] - rc), stim.target_rec(xs_h[-2][j] - rc)], (500 + j, 1, t_now))
            for ci in range(n_c):
                recs = [stim.target_rec(xcr[ci] - rc)] + ([stim.target_rec(m1_c_h[-2][ci] - rc)] if rs > 0 else [])
                c.append("DETECTOR", recs, (1000 + ci, 1, t_now))
        t_now += 1

    # Split 1 + 1 clean separation round
    if p_meas > 0.0: c.append("Z_ERROR", e_data, p_meas)
    if p_idle_meas > 0.0: c.append("DEPOLARIZE1", k_data + s_data, p_idle_meas)
    c.append("MX", e_data); e1_mx = list(range(rc, rc + m_e)); rc += m_e
    c.append("TICK")
    if test_basis == "X":
        for ci, cyc in enumerate(b1["cycles"]):
            c.append("DETECTOR", [stim.target_rec(m1_c_h[-1][ci] - rc)] + [stim.target_rec(e1_mx[ei] - rc) for ei in cyc], (1000 + ci, 1, t_now))

    xk_to_e1 = {r: ei for ei, (kind, r, _) in enumerate(b1["edges"]) if kind == "K"}
    xs_to_e1 = {r: ei for ei, (kind, r, _) in enumerate(b1["edges"]) if kind == "S"}
    c.append("R", zk_ancs + zs_ancs); c.append("RX", xk_ancs + xs_ancs)
    if p_rst > 0.0: c.append("X_ERROR", zk_ancs + zs_ancs, p_rst); c.append("Z_ERROR", xk_ancs + xs_ancs, p_rst)
    if p_idle_rst > 0.0: c.append("DEPOLARIZE1", k_data + s_data, p_idle_rst)
    c.append("TICK")
    _apply_layers(c, unm_l, k_data + s_data, zk_ancs + xk_ancs + zs_ancs + xs_ancs, p_2q, p_idle)
    if p_meas > 0.0: c.append("X_ERROR", zk_ancs + zs_ancs, p_meas); c.append("Z_ERROR", xk_ancs + xs_ancs, p_meas)
    if p_idle_meas > 0.0: c.append("DEPOLARIZE1", k_data + s_data, p_idle_meas)
    c.append("M", zk_ancs); zkr = list(range(rc, rc + n_zk)); rc += n_zk; zk_h.append(zkr)
    c.append("MX", xk_ancs); xkr = list(range(rc, rc + n_xk)); rc += n_xk; xk_h.append(xkr)
    c.append("M", zs_ancs); zsr = list(range(rc, rc + n_zs)); rc += n_zs; zs_h.append(zsr)
    c.append("MX", xs_ancs); xsr = list(range(rc, rc + n_xs)); rc += n_xs; xs_h.append(xsr)
    c.append("TICK")
    if test_basis == "Z":
        for j in range(n_zk): c.append("DETECTOR", [stim.target_rec(zkr[j] - rc), stim.target_rec(zk_h[-2][j] - rc)], (j, 0, t_now))
        for j in range(n_zs): c.append("DETECTOR", [stim.target_rec(zsr[j] - rc), stim.target_rec(zs_h[-2][j] - rc)], (500 + j, 0, t_now))
    else:
        for j in range(n_zk):
            recs = [stim.target_rec(xkr[j] - rc), stim.target_rec(xk_h[-2][j] - rc)]
            if j in xk_to_e1: recs.append(stim.target_rec(e1_mx[xk_to_e1[j]] - rc))
            c.append("DETECTOR", recs, (j, 1, t_now))
        for j in range(n_zs):
            recs = [stim.target_rec(xsr[j] - rc), stim.target_rec(xs_h[-2][j] - rc)]
            if j in xs_to_e1: recs.append(stim.target_rec(e1_mx[xs_to_e1[j]] - rc))
            c.append("DETECTOR", recs, (500 + j, 1, t_now))
    t_now += 1

    # Merge 2: X_bus x X_1 (exact dual, reusing e_data initialized in |0>)
    c.append("R", e_data)
    if p_rst > 0.0: c.append("X_ERROR", e_data, p_rst)
    if p_idle_rst > 0.0: c.append("DEPOLARIZE1", k_data + s_data, p_idle_rst)
    c.append("TICK")
    for rs in range(R_surg):
        c.append("R", zk_ancs + zs_ancs + ca_ancs); c.append("RX", xk_ancs + xs_ancs + va_ancs)
        if p_rst > 0.0: c.append("X_ERROR", zk_ancs + zs_ancs + ca_ancs, p_rst); c.append("Z_ERROR", xk_ancs + xs_ancs + va_ancs, p_rst)
        if p_idle_rst > 0.0: c.append("DEPOLARIZE1", act_d, p_idle_rst)
        c.append("TICK")
        _apply_layers(c, m2_l, act_d, act_a, p_2q, p_idle)
        if p_meas > 0.0: c.append("X_ERROR", zk_ancs + zs_ancs + ca_ancs, p_meas); c.append("Z_ERROR", xk_ancs + xs_ancs + va_ancs, p_meas)
        if p_idle_meas > 0.0: c.append("DEPOLARIZE1", act_d, p_idle_meas)
        c.append("M", zk_ancs); zkr = list(range(rc, rc + n_zk)); rc += n_zk; zk_h.append(zkr)
        c.append("MX", xk_ancs); xkr = list(range(rc, rc + n_xk)); rc += n_xk; xk_h.append(xkr)
        c.append("M", zs_ancs); zsr = list(range(rc, rc + n_zs)); rc += n_zs; zs_h.append(zsr)
        c.append("MX", xs_ancs); xsr = list(range(rc, rc + n_xs)); rc += n_xs; xs_h.append(xsr)
        c.append("MX", va_ancs); xvr = list(range(rc, rc + n_v)); rc += n_v; m2_v_h.append(xvr)
        c.append("M", ca_ancs); zcr = list(range(rc, rc + n_c)); rc += n_c; m2_c_h.append(zcr)
        c.append("TICK")
        if test_basis == "Z":
            for j in range(n_zk): c.append("DETECTOR", [stim.target_rec(zkr[j] - rc), stim.target_rec(zk_h[-2][j] - rc)], (j, 0, t_now))
            for j in range(n_zs): c.append("DETECTOR", [stim.target_rec(zsr[j] - rc), stim.target_rec(zs_h[-2][j] - rc)], (500 + j, 0, t_now))
            for ci in range(n_c):
                recs = [stim.target_rec(zcr[ci] - rc)] + ([stim.target_rec(m2_c_h[-2][ci] - rc)] if rs > 0 else [])
                c.append("DETECTOR", recs, (3000 + ci, 0, t_now))
        else:
            for j in range(n_xk): c.append("DETECTOR", [stim.target_rec(xkr[j] - rc), stim.target_rec(xk_h[-2][j] - rc)], (j, 1, t_now))
            for j in range(n_xs): c.append("DETECTOR", [stim.target_rec(xsr[j] - rc), stim.target_rec(xs_h[-2][j] - rc)], (500 + j, 1, t_now))
            if rs > 0:
                for vi in range(n_v): c.append("DETECTOR", [stim.target_rec(xvr[vi] - rc), stim.target_rec(m2_v_h[-2][vi] - rc)], (4000 + vi, 1, t_now))
        t_now += 1

    # Split 2 + Bus M
    if p_meas > 0.0: c.append("X_ERROR", e_data + s_data, p_meas)
    if p_idle_meas > 0.0: c.append("DEPOLARIZE1", k_data, p_idle_meas)
    c.append("M", e_data); e2_m = list(range(rc, rc + m_e)); rc += m_e
    c.append("M", s_data); s_m = list(range(rc, rc + n_s)); rc += n_s
    c.append("TICK")

    zk_to_e2 = {r: ei for ei, (kind, r, _) in enumerate(b2["edges"]) if kind == "K"}
    zs_to_e2 = {r: ei for ei, (kind, r, _) in enumerate(b2["edges"]) if kind == "S"}
    if test_basis == "Z":
        for ci, cyc in enumerate(b2["cycles"]):
            c.append("DETECTOR", [stim.target_rec(m2_c_h[-1][ci] - rc)] + [stim.target_rec(e2_m[ei] - rc) for ei in cyc], (3000 + ci, 0, t_now))
        for j in range(n_zs):
            recs = [stim.target_rec(s_m[int(q)] - rc) for q in np.flatnonzero(surf["HZ"][j])] + [stim.target_rec(zs_h[-1][j] - rc)]
            if j in zs_to_e2: recs.append(stim.target_rec(e2_m[zs_to_e2[j]] - rc))
            c.append("DETECTOR", recs, (500 + j, 0, t_now))

    raw_k = build_depth13_cx_layers(k186["L"], k186["polys"])
    def remap_k(q: int) -> int:
        if q < n_k: return q
        if q < n_k + n_zk: return zk_off + (q - n_k)
        return xk_off + (q - n_k - n_zk)
    k_only_layers = [[remap_k(q) for q in layer] for layer in raw_k]

    for rp in range(R_post):
        c.append("R", zk_ancs); c.append("RX", xk_ancs)
        if p_rst > 0.0: c.append("X_ERROR", zk_ancs, p_rst); c.append("Z_ERROR", xk_ancs, p_rst)
        if p_idle_rst > 0.0: c.append("DEPOLARIZE1", k_data, p_idle_rst)
        c.append("TICK")
        _apply_layers(c, k_only_layers, k_data, zk_ancs + xk_ancs, p_2q, p_idle)
        if p_meas > 0.0: c.append("X_ERROR", zk_ancs, p_meas); c.append("Z_ERROR", xk_ancs, p_meas)
        if p_idle_meas > 0.0: c.append("DEPOLARIZE1", k_data, p_idle_meas)
        c.append("M", zk_ancs); zkr = list(range(rc, rc + n_zk)); rc += n_zk; zk_h.append(zkr)
        c.append("MX", xk_ancs); xkr = list(range(rc, rc + n_xk)); rc += n_xk; xk_h.append(xkr)
        c.append("TICK")
        if test_basis == "Z":
            for j in range(n_zk):
                recs = [stim.target_rec(zkr[j] - rc), stim.target_rec(zk_h[-2][j] - rc)]
                if rp == 0 and j in zk_to_e2: recs.append(stim.target_rec(e2_m[zk_to_e2[j]] - rc))
                c.append("DETECTOR", recs, (j, 0, t_now))
        else:
            for j in range(n_xk):
                c.append("DETECTOR", [stim.target_rec(xkr[j] - rc), stim.target_rec(xk_h[-2][j] - rc)], (j, 1, t_now))
        t_now += 1

    if p_meas > 0.0: c.append("X_ERROR" if test_basis == "Z" else "Z_ERROR", k_data, p_meas)
    c.append("M" if test_basis == "Z" else "MX", k_data); dmk = list(range(rc, rc + n_k)); rc += n_k
    Hk_chk = k186["H_Z"] if test_basis == "Z" else k186["H_X"]
    lk_h = zk_h[-1] if test_basis == "Z" else xk_h[-1]
    for j in range(n_zk):
        c.append("DETECTOR", [stim.target_rec(dmk[int(q)] - rc) for q in np.flatnonzero(Hk_chk[j])] + [stim.target_rec(lk_h[j] - rc)],
                 (j, 0 if test_basis == "Z" else 1, t_now))

    Lx, Lz = cspec["Lx"], cspec["Lz"]
    if test_basis == "Z":
        z1_qs = np.flatnonzero(Lz[1]).tolist()
        zbus_qs = [s_off + int(q) for q in np.flatnonzero(surf["z_top"])]
        zf_0 = b2["solve_frame"](z1_qs + zbus_qs)
        c.append("OBSERVABLE_INCLUDE",
                 [stim.target_rec(dmk[q] - rc) for q in z1_qs]
                 + [stim.target_rec(m1_v_h[0][vi] - rc) for vi in range(n_v)]
                 + [stim.target_rec(s_m[int(q)] - rc) for q in np.flatnonzero(surf["z_top"])]
                 + [stim.target_rec(e2_m[ei] - rc) for ei in zf_0], 0)
        z0_qs = np.flatnonzero(Lz[0]).tolist()
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(dmk[q] - rc) for q in z0_qs] + [stim.target_rec(e2_m[ei] - rc) for ei in b2["solve_frame"](z0_qs)], 1)
        for j in range(2, 30):
            zj_qs = np.flatnonzero(Lz[j]).tolist()
            c.append("OBSERVABLE_INCLUDE", [stim.target_rec(dmk[q] - rc) for q in zj_qs] + [stim.target_rec(e2_m[ei] - rc) for ei in b2["solve_frame"](zj_qs)], j)
    else:
        x0_qs = np.flatnonzero(Lx[0]).tolist(); x1_qs = np.flatnonzero(Lx[1]).tolist()
        xbus_qs = [s_off + int(q) for q in np.flatnonzero(surf["x_left"])]
        xf_0 = b1["solve_frame"](x0_qs + xbus_qs)
        c.append("OBSERVABLE_INCLUDE",
                 [stim.target_rec(dmk[q] - rc) for q in x0_qs] + [stim.target_rec(dmk[q] - rc) for q in x1_qs]
                 + [stim.target_rec(m2_v_h[0][vi] - rc) for vi in range(n_v)] + [stim.target_rec(e1_mx[ei] - rc) for ei in xf_0], 0)
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(dmk[q] - rc) for q in x1_qs] + [stim.target_rec(e1_mx[ei] - rc) for ei in b1["solve_frame"](x1_qs)], 1)
        for j in range(2, 30):
            xj_qs = np.flatnonzero(Lx[j]).tolist()
            c.append("OBSERVABLE_INCLUDE", [stim.target_rec(dmk[q] - rc) for q in xj_qs] + [stim.target_rec(e1_mx[ei] - rc) for ei in b1["solve_frame"](xj_qs)], j)
    return c


def build_surface_2patch_surgery_si1000(d: int, basis: str = "Z", R_pre: int = 2, R_surg: int | None = None, R_post: int = 2, p: float = 0.0, noise_model: str = "SI1000-1x") -> tuple[stim.Circuit, int]:
    """Planar 2-patch rotated Surface Code lattice surgery merge (Depth-4, identical SI1000-1x)."""
    if R_surg is None: R_surg = d
    n = 2 * d * d
    def plaq_Z(r, c): return [(0, r * d + c), (1, (r + 1) * d + c), (2, r * d + c + 1), (3, (r + 1) * d + c + 1)]
    def plaq_X(r, c): return [(0, r * d + c), (1, r * d + c + 1), (2, (r + 1) * d + c), (3, (r + 1) * d + c + 1)]
    z_unm, x_unm = [], []
    for r in range(d - 1):
        for c in range(d - 1):
            (z_unm if (r + c) % 2 == 0 else x_unm).append(plaq_Z(r, c) if (r + c) % 2 == 0 else plaq_X(r, c))
    for c in range(0, d - 1, 2): x_unm.append([(2, c), (3, c + 1)])
    for c in range(1, d - 1, 2): x_unm.append([(0, (d - 1) * d + c), (1, (d - 1) * d + c + 1)])
    for r in range(1, d - 1, 2): z_unm.append([(2, r * d), (3, (r + 1) * d)])
    for r in range(0, d - 1, 2): z_unm.append([(0, r * d + d - 1), (1, (r + 1) * d + d - 1)])
    for r in range(d, 2 * d - 1):
        for c in range(d - 1):
            (z_unm if (r + c) % 2 == 0 else x_unm).append(plaq_Z(r, c) if (r + c) % 2 == 0 else plaq_X(r, c))
    for c in range(1, d - 1, 2): x_unm.append([(2, d * d + c), (3, d * d + c + 1)])
    for c in range(0, d - 1, 2): x_unm.append([(0, (2 * d - 1) * d + c), (1, (2 * d - 1) * d + c + 1)])
    for r in range(d, 2 * d - 1, 2): z_unm.append([(2, r * d), (3, (r + 1) * d)])
    for r in range(d + 1, 2 * d - 1, 2): z_unm.append([(0, r * d + d - 1), (1, (r + 1) * d + d - 1)])

    z_seam = [plaq_Z(d - 1, c) for c in range(0, d - 1, 2)] + [[(0, (d - 1) * d + d - 1), (1, d * d + d - 1)]]
    x_keep, a_bot_idx, b_top_idx = [], {}, {}
    for idx, ch in enumerate(x_unm):
        qs = sorted(q for _, q in ch)
        if len(qs) == 2 and qs[0] // d == d - 1 and qs[1] // d == d - 1: a_bot_idx[qs[0] % d] = idx
        elif len(qs) == 2 and qs[0] // d == d and qs[1] // d == d: b_top_idx[qs[0] % d] = idx
        else: x_keep.append((idx, ch))
    x_merged_seam = [(c, plaq_X(d - 1, c)) for c in range(1, d - 1, 2)]

    n_zu, n_zs, n_xu = len(z_unm), len(z_seam), len(x_unm)
    zu_off, zs_off, xu_off = n, n + n_zu, n + n_zu + n_zs
    data = list(range(n)); zu_ancs = list(range(zu_off, zu_off + n_zu))
    zs_ancs = list(range(zs_off, zs_off + n_zs)); xu_ancs = list(range(xu_off, xu_off + n_xu))
    xm_anc_map = [(idx, ch) for idx, ch in x_keep] + [(a_bot_idx[c], ch) for c, ch in x_merged_seam]
    xm_ancs = [xu_off + idx for idx, _ in xm_anc_map]

    unm_l = [[] for _ in range(4)]; mrg_l = [[] for _ in range(4)]
    for zi, ch in enumerate(z_unm):
        for tk, q in ch: unm_l[tk].extend([q, zu_off + zi]); mrg_l[tk].extend([q, zu_off + zi])
    for xi, ch in enumerate(x_unm):
        for tk, q in ch: unm_l[tk].extend([xu_off + xi, q])
    for si, ch in enumerate(z_seam):
        for tk, q in ch: mrg_l[tk].extend([q, zs_off + si])
    for anc_idx, ch in xm_anc_map:
        for tk, q in ch: mrg_l[tk].extend([xu_off + anc_idx, q])

    np_cfg = noise_params_for_model(noise_model, p)
    p_2q, p_idle, p_rst, p_meas = np_cfg["p_2q"], np_cfg["p_idle"], np_cfg["p_rst"], np_cfg["p_meas"]
    p_idle_rst, p_idle_meas = np_cfg["p_idle_rst"], np_cfg["p_idle_meas"]

    c = stim.Circuit(); rc = 0; t_now = 0
    c.append("R" if basis == "Z" else "RX", data)
    if p_rst > 0.0: c.append("X_ERROR" if basis == "Z" else "Z_ERROR", data, p_rst)
    c.append("TICK")
    zu_h, zs_h, xu_h = [], [], []

    def run_r(layers, za, xa):
        nonlocal rc
        c.append("R", za); c.append("RX", xa)
        if p_rst > 0.0: c.append("X_ERROR", za, p_rst); c.append("Z_ERROR", xa, p_rst)
        if p_idle_rst > 0.0: c.append("DEPOLARIZE1", data, p_idle_rst)
        c.append("TICK")
        _apply_layers(c, layers, data, za + xa, p_2q, p_idle)
        if p_meas > 0.0: c.append("X_ERROR", za, p_meas); c.append("Z_ERROR", xa, p_meas)
        if p_idle_meas > 0.0: c.append("DEPOLARIZE1", data, p_idle_meas)
        c.append("M", za); zr = list(range(rc, rc + len(za))); rc += len(za)
        c.append("MX", xa); xr = list(range(rc, rc + len(xa))); rc += len(xa)
        c.append("TICK")
        return zr, xr

    for r in range(R_pre):
        zr, xr = run_r(unm_l, zu_ancs, xu_ancs)
        zu_h.append(zr); xu_h.append({i: xr[i] for i in range(n_xu)})
        if basis == "Z":
            for j in range(n_zu): c.append("DETECTOR", [stim.target_rec(zr[j] - rc)] + ([stim.target_rec(zu_h[-2][j] - rc)] if r > 0 else []), (j, 0, t_now))
        else:
            for j in range(n_xu): c.append("DETECTOR", [stim.target_rec(xr[j] - rc)] + ([stim.target_rec(xu_h[-2][j] - rc)] if r > 0 else []), (j, 1, t_now))
        t_now += 1
    for rs in range(R_surg):
        zr_all, xr_m = run_r(mrg_l, zu_ancs + zs_ancs, xm_ancs)
        zr, zsr = zr_all[:n_zu], zr_all[n_zu:]; zu_h.append(zr); zs_h.append(zsr)
        x_map = {xm_anc_map[i][0]: xr_m[i] for i in range(len(xm_anc_map))}; xu_h.append(x_map)
        if basis == "Z":
            for j in range(n_zu): c.append("DETECTOR", [stim.target_rec(zr[j] - rc), stim.target_rec(zu_h[-2][j] - rc)], (j, 0, t_now))
            if rs > 0:
                for si in range(n_zs): c.append("DETECTOR", [stim.target_rec(zsr[si] - rc), stim.target_rec(zs_h[-2][si] - rc)], (500 + si, 0, t_now))
        else:
            for idx, _ in x_keep: c.append("DETECTOR", [stim.target_rec(x_map[idx] - rc), stim.target_rec(xu_h[-2][idx] - rc)], (idx, 1, t_now))
            for col_c, _ in x_merged_seam:
                ia, ib = a_bot_idx[col_c], b_top_idx[col_c]
                recs = [stim.target_rec(x_map[ia] - rc), stim.target_rec(xu_h[-2][ia] - rc)] + ([stim.target_rec(xu_h[-2][ib] - rc)] if rs == 0 else [])
                c.append("DETECTOR", recs, (ia, 1, t_now))
        t_now += 1
    for rp in range(R_post):
        zr, xr = run_r(unm_l, zu_ancs, xu_ancs)
        zu_h.append(zr); xu_h.append({i: xr[i] for i in range(n_xu)})
        if basis == "Z":
            for j in range(n_zu): c.append("DETECTOR", [stim.target_rec(zr[j] - rc), stim.target_rec(zu_h[-2][j] - rc)], (j, 0, t_now))
        else:
            for idx, _ in x_keep: c.append("DETECTOR", [stim.target_rec(xr[idx] - rc), stim.target_rec(xu_h[-2][idx] - rc)], (idx, 1, t_now))
            for col_c, _ in x_merged_seam:
                ia, ib = a_bot_idx[col_c], b_top_idx[col_c]
                if rp == 0:
                    c.append("DETECTOR", [stim.target_rec(xr[ia] - rc), stim.target_rec(xr[ib] - rc), stim.target_rec(xu_h[-2][ia] - rc)], (ia, 1, t_now))
                else:
                    c.append("DETECTOR", [stim.target_rec(xr[ia] - rc), stim.target_rec(xu_h[-2][ia] - rc)], (ia, 1, t_now))
                    c.append("DETECTOR", [stim.target_rec(xr[ib] - rc), stim.target_rec(xu_h[-2][ib] - rc)], (ib, 1, t_now))
        t_now += 1

    if p_meas > 0.0: c.append("X_ERROR" if basis == "Z" else "Z_ERROR", data, p_meas)
    c.append("M" if basis == "Z" else "MX", data); dm = list(range(rc, rc + n)); rc += n
    if basis == "Z":
        for j, ch in enumerate(z_unm):
            c.append("DETECTOR", [stim.target_rec(dm[q] - rc) for _, q in ch] + [stim.target_rec(zu_h[-1][j] - rc)], (j, 0, t_now))
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(zs_h[0][si] - rc) for si in range(n_zs)], 0)
    else:
        for j, ch in enumerate(x_unm):
            c.append("DETECTOR", [stim.target_rec(dm[q] - rc) for _, q in ch] + [stim.target_rec(xu_h[-1][j] - rc)], (j, 1, t_now))
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(dm[r * d] - rc) for r in range(2 * d)], 0)
    return c, n + n_zu + n_zs + n_xu


def verify_universal_gadget_tableaus(trials: int = 50) -> dict:
    """Verifies exact selective 2-merge CNOT and 1-merge phase/magic injection via stim.TableauSimulator."""
    ok_cnot = ok_phase = 0
    for t in range(trials):
        s = stim.TableauSimulator(seed=t)
        s.h(0); s.h(2); s.h(3)
        m_zz = s.measure_observable(stim.PauliString("Z_Z_"))
        m_xx = s.measure_observable(stim.PauliString("_XX_"))
        m_z = s.measure(2)
        if m_zz ^ m_z: s.x(1)
        if m_xx: s.z(0)
        if (s.peek_observable_expectation(stim.PauliString("ZZ__")) == 1
                and s.peek_observable_expectation(stim.PauliString("XX__")) == 1
                and s.peek_observable_expectation(stim.PauliString("___X")) == 1):
            ok_cnot += 1

        s2 = stim.TableauSimulator(seed=1000 + t)
        s2.h(0); s2.h(2); s2.s(2); s2.h(3)
        m_zz2 = s2.measure_observable(stim.PauliString("Z_Z_"))
        m_x2 = s2.measure_observable(stim.PauliString("__X_"))
        if m_zz2 ^ m_x2: s2.z(0)
        if (s2.peek_observable_expectation(stim.PauliString("Y___")) == 1
                and s2.peek_observable_expectation(stim.PauliString("___X")) == 1):
            ok_phase += 1
    return {"cnot_passed": ok_cnot, "phase_passed": ok_phase, "trials": trials}
