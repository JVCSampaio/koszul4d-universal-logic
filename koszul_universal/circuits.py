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
        for ti, cyc in enumerate(spec["tris"]):
            recs = [stim.target_rec(xt_hist[-1][ti] - rc)] + [stim.target_rec(edge_mx[ei] - rc) for ei in cyc]
            c.append("DETECTOR", recs, (1000 + ti, 1, R_pre + R_surg))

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

    k_log = code["k"]
    if basis == "Z":
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(zv_hist[0][vi] - rc) for vi in range(n_v)], 0)
        for l_idx in range(1, k_log):
            c.append("OBSERVABLE_INCLUDE", [stim.target_rec(dm[int(q)] - rc) for q in np.flatnonzero(spec["Lz_aligned"][l_idx])], l_idx)
    else:
        for l_idx in range(1, k_log):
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
    """
    Verifies Clifford stabilizer-tableau gadgets via stim.TableauSimulator:
      1. 2-merge CNOT gadget on (|+0>, ancilla |+>, spectator |+>) across `trials` random seeds.
      2. 1-merge Clifford S-gate injection (ancilla H -> S = |+i>, correction Z^(m_zz XOR m_x))
         on input |+> -> |+i> (+1 eigenstate of Y).
    NOTE: This Tableau check tests the Clifford S gate (theta = pi/2), NOT the non-Clifford T gate.
    For exact complex-matrix verification of BOTH S (theta = pi/2) and T (theta = pi/4) across all
    4 measurement branches (z, m) and negative-control testing of the old Clifford correction on T,
    use `verify_phase_injection_exact_matrices()`. For full Pauli-generator & Choi fidelity
    verification of the 2-merge CNOT including spectators, use `verify_cnot_pauli_generators_and_choi()`.
    """
    ok_cnot = ok_s_gate = 0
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

        # Clifford S-gate injection test (ancilla |+i> = S|+>, theta = pi/2, correction Z^(z XOR m))
        s2 = stim.TableauSimulator(seed=1000 + t)
        s2.h(0); s2.h(2); s2.s(2); s2.h(3)
        m_zz2 = s2.measure_observable(stim.PauliString("Z_Z_"))
        m_x2 = s2.measure_observable(stim.PauliString("__X_"))
        if m_zz2 ^ m_x2: s2.z(0)
        if (s2.peek_observable_expectation(stim.PauliString("Y___")) == 1
                and s2.peek_observable_expectation(stim.PauliString("___X")) == 1):
            ok_s_gate += 1
    return {
        "cnot_passed": ok_cnot,
        "s_gate_passed": ok_s_gate,
        "phase_passed": ok_s_gate,  # backward-compatible alias (Clifford S gate only)
        "phase_gate_tested": "Clifford_S_only",
        "trials": trials,
    }


def _operator_distance_up_to_global_phase(U: np.ndarray, V: np.ndarray) -> float:
    """Frobenius distance min_{phi} ||U - e^{i phi} V||_F for square complex matrices."""
    overlap = np.vdot(V, U)
    phase = 1.0 + 0.0j if abs(overlap) < 1e-15 else overlap / abs(overlap)
    return float(np.linalg.norm(U - phase * V))


def verify_phase_injection_exact_matrices() -> dict:
    """
    Independent exact complex-matrix verification of 1-merge phase injection over ALL 4
    measurement branches (z, m) in {0, 1}^2, for both Clifford S (theta=pi/2) and
    non-Clifford T (theta=pi/4), plus an explicit negative control applying the old
    Clifford correction Z^(m XOR z) to T.

    Conventions (data qubit 0, ancilla qubit 1):
      - Ancilla state: |A_theta> = (|0> + exp(i*theta)|1>) / sqrt(2)
      - z in {0, 1}: Z_0 Z_1 measurement outcome (0 -> +1, 1 -> -1)
      - m in {0, 1}: X_1 measurement outcome (0 -> +1, 1 -> -1)
      - Normalized conditional data operator:
            D(z, m) = diag( (-1)^(z*m) * exp(i*theta*z), (-1)^((1-z)*m) * exp(i*theta*(1-z)) )
      - Exact conditional correction:
            C(z, m) = Z^m diag(1, exp(2*i*theta*z))
        giving C(z, m) @ D(z, m) = e^{i*phi} diag(1, exp(i*theta)).
        * For S (theta = pi/2): C(z, m) = Z^(m XOR z) (pure Pauli frame update).
        * For T (theta = pi/4): C(z, m) = Z^m S^z (requires conditional Clifford S^z!).
    """
    ket0 = np.array([1.0, 0.0], dtype=np.complex128)
    ket1 = np.array([0.0, 1.0], dtype=np.complex128)
    ket_plus = (ket0 + ket1) / np.sqrt(2.0)
    ket_minus = (ket0 - ket1) / np.sqrt(2.0)
    I2 = np.eye(2, dtype=np.complex128)
    Z2 = np.diag([1.0, -1.0]).astype(np.complex128)
    ZZ = np.kron(Z2, Z2)
    P_ZZ = {0: 0.5 * (np.eye(4) + ZZ), 1: 0.5 * (np.eye(4) - ZZ)}
    bra_X = {0: ket_plus.conj(), 1: ket_minus.conj()}

    def run_gate(theta: float, corr_fn) -> dict:
        target = np.diag([1.0, np.exp(1j * theta)]).astype(np.complex128)
        anc = (ket0 + np.exp(1j * theta) * ket1) / np.sqrt(2.0)
        branches = {}
        max_err = 0.0
        for z in (0, 1):
            for m in (0, 1):
                # Construct actual 2x2 Kraus operator directly from projective measurement on C^2 (x) C^2
                K = np.zeros((2, 2), dtype=np.complex128)
                for col_idx, basis_vec in enumerate((ket0, ket1)):
                    psi_in = np.kron(basis_vec, anc)
                    psi_post_zz = P_ZZ[z] @ psi_in
                    # Project ancilla onto <+| or <-|
                    out_vec = np.kron(I2, bra_X[m][None, :]) @ psi_post_zz
                    K[:, col_idx] = out_vec
                # Branch probability is 1/4 for every (z, m), so normalized operator is 2*K
                D_actual = 2.0 * K
                D_formula = np.diag([
                    ((-1) ** (z * m)) * np.exp(1j * theta * z),
                    ((-1) ** ((1 - z) * m)) * np.exp(1j * theta * (1 - z)),
                ])
                formula_err = float(np.linalg.norm(D_actual - D_formula))
                C = corr_fn(z, m)
                op_err = _operator_distance_up_to_global_phase(C @ D_actual, target)
                max_err = max(max_err, op_err)
                branches[f"z{z}_m{m}"] = {
                    "formula_err": formula_err,
                    "op_err": op_err,
                    "passed": bool(formula_err < 1e-12 and op_err < 1e-12),
                }
        return {
            "branches": branches,
            "max_op_err": max_err,
            "all_passed": all(v["passed"] for v in branches.values()),
        }

    s_corr = lambda z, m: Z2 if (m ^ z) else I2
    t_corr = lambda z, m: (Z2 if m else I2) @ np.diag([1.0, (1j) ** z])
    old_clifford_corr = s_corr

    res_S = run_gate(np.pi / 2.0, s_corr)
    res_T = run_gate(np.pi / 4.0, t_corr)
    res_T_neg_control = run_gate(np.pi / 4.0, old_clifford_corr)

    # Verify negative control explicitly fails on both z=1 branches and passes on z=0 branches
    neg_control_caught_z1_failure = (
        res_T_neg_control["branches"]["z0_m0"]["passed"]
        and res_T_neg_control["branches"]["z0_m1"]["passed"]
        and (not res_T_neg_control["branches"]["z1_m0"]["passed"])
        and (not res_T_neg_control["branches"]["z1_m1"]["passed"])
        and res_T_neg_control["branches"]["z1_m0"]["op_err"] > 0.7
        and res_T_neg_control["branches"]["z1_m1"]["op_err"] > 0.7
    )
    return {
        "S_gate": res_S,
        "T_gate": res_T,
        "T_gate_old_Z_m_xor_z_negative_control": res_T_neg_control,
        "negative_control_caught_z1_failure": bool(neg_control_caught_z1_failure),
    }


def verify_cnot_pauli_generators_and_choi() -> dict:
    """
    Independent exact complex-matrix verification of the 2-merge selective CNOT_{0->1} gadget
    on 4 qubits: control (0), target (1), ancilla bus (2, initialized in |+>), spectator (3).

    Checks ALL 8 measurement outcome branches (m_ZZ, m_XX, m_Z) in {0, 1}^3:
      1. Exact 8x8 effective unitary on (control, target, spectator) equals CNOT_{0->1} (x) I_spec
         up to global phase (Choi / entanglement fidelity F_e = 1.000000).
      2. Exact Heisenberg action on the complete 6-element Pauli generating set:
           X_0 I_1 I_s -> X_0 X_1 I_s
           Z_0 I_1 I_s -> Z_0 I_1 I_s
           I_0 X_1 I_s -> I_0 X_1 I_s
           I_0 Z_1 I_s -> Z_0 Z_1 I_s
           I_0 I_1 X_s -> I_0 I_1 X_s
           I_0 I_1 Z_s -> I_0 I_1 Z_s
    """
    I2 = np.eye(2, dtype=np.complex128)
    X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    Z2 = np.diag([1.0, -1.0]).astype(np.complex128)
    ket0 = np.array([1.0, 0.0], dtype=np.complex128)
    ket1 = np.array([0.0, 1.0], dtype=np.complex128)
    ket_plus = (ket0 + ket1) / np.sqrt(2.0)

    def kron_all(*mats: np.ndarray) -> np.ndarray:
        out = mats[0]
        for m in mats[1:]:
            out = np.kron(out, m)
        return out

    # Target unitary on 3 logical qubits (0:ctrl, 1:tgt, 2:spec)
    P0 = np.diag([1.0, 0.0]).astype(np.complex128)
    P1 = np.diag([0.0, 1.0]).astype(np.complex128)
    U_target = kron_all(P0, I2, I2) + kron_all(P1, X2, I2)

    # 4-qubit projectors: ordering (0:ctrl, 1:tgt, 2:bus, 3:spec)
    I16 = np.eye(16, dtype=np.complex128)
    ZZ_02 = kron_all(Z2, I2, Z2, I2)
    XX_12 = kron_all(I2, X2, X2, I2)
    P_ZZ = {0: 0.5 * (I16 + ZZ_02), 1: 0.5 * (I16 - ZZ_02)}
    P_XX = {0: 0.5 * (I16 + XX_12), 1: 0.5 * (I16 - XX_12)}
    bra_Z = {0: ket0.conj(), 1: ket1.conj()}

    # Complete Pauli generating set on (ctrl, tgt, spec) and expected images under CNOT_{0->1} (x) I_s
    pauli_gens = {
        "XII": (kron_all(X2, I2, I2), kron_all(X2, X2, I2)),
        "ZII": (kron_all(Z2, I2, I2), kron_all(Z2, I2, I2)),
        "IXI": (kron_all(I2, X2, I2), kron_all(I2, X2, I2)),
        "IZI": (kron_all(I2, Z2, I2), kron_all(Z2, Z2, I2)),
        "IIX": (kron_all(I2, I2, X2), kron_all(I2, I2, X2)),
        "IIZ": (kron_all(I2, I2, Z2), kron_all(I2, I2, Z2)),
    }

    max_unitary_err = 0.0
    max_pauli_err = 0.0
    min_choi_fidelity = 1.0
    n_branches_passed = 0

    for m_zz in (0, 1):
        for m_xx in (0, 1):
            for m_z in (0, 1):
                # Build 8x8 Kraus operator on (ctrl, tgt, spec)
                K = np.zeros((8, 8), dtype=np.complex128)
                proj_bus = kron_all(I2, I2, bra_Z[m_z][None, :], I2)
                for col in range(8):
                    e_col = np.zeros(8, dtype=np.complex128)
                    e_col[col] = 1.0
                    # Embed (ctrl, tgt, spec) -> (ctrl, tgt, bus=|+>, spec)
                    b0 = (col >> 2) & 1
                    b1 = (col >> 1) & 1
                    bs = col & 1
                    psi4 = kron_all(
                        ket1 if b0 else ket0,
                        ket1 if b1 else ket0,
                        ket_plus,
                        ket1 if bs else ket0,
                    )
                    psi4 = P_XX[m_xx] @ (P_ZZ[m_zz] @ psi4)
                    K[:, col] = proj_bus @ psi4

                # Each of the 8 branches has exact probability 1/8 -> normalize by sqrt(8)
                U_raw = np.sqrt(8.0) * K
                corr = kron_all(
                    Z2 if m_xx else I2,
                    X2 if (m_zz ^ m_z) else I2,
                    I2,
                )
                U_eff = corr @ U_raw
                u_err = _operator_distance_up_to_global_phase(U_eff, U_target)
                choi_fid = float((abs(np.trace(U_target.conj().T @ U_eff)) / 8.0) ** 2)
                max_unitary_err = max(max_unitary_err, u_err)
                min_choi_fidelity = min(min_choi_fidelity, choi_fid)

                p_ok = True
                for _, (P_in, P_exp) in pauli_gens.items():
                    P_out = U_eff @ P_in @ U_eff.conj().T
                    pe = float(np.linalg.norm(P_out - P_exp))
                    max_pauli_err = max(max_pauli_err, pe)
                    if pe > 1e-12:
                        p_ok = False
                if u_err < 1e-12 and abs(choi_fid - 1.0) < 1e-12 and p_ok:
                    n_branches_passed += 1

    return {
        "branches_tested": 8,
        "branches_passed": n_branches_passed,
        "min_choi_fidelity": min_choi_fidelity,
        "max_unitary_err": max_unitary_err,
        "max_pauli_generator_err": max_pauli_err,
        "all_passed": bool(n_branches_passed == 8),
    }


_STIM_NOISE_GATES = frozenset({
    "X_ERROR", "Y_ERROR", "Z_ERROR",
    "DEPOLARIZE1", "DEPOLARIZE2",
    "PAULI_CHANNEL_1", "PAULI_CHANNEL_2",
    "CORRELATED_ERROR", "ELSE_CORRELATED_ERROR",
    "E", "ELSE_CORRELATED_ERROR",
    "HERALDED_ERASE", "HERALDED_PAULI_CHANNEL_1",
})


def validate_witness_on_circuit(c: stim.Circuit, explained_errs: list) -> dict:
    """
    Validate an explained Stim error witness in two independent ways:
      1. DEM algebraic check: XOR of all dem_error_terms has zero detector syndrome
         and flips >= 1 logical observable.
      2. Deterministic physical fault reinjection: strip all noise from the original
         flattened circuit, deterministically inject the exact Pauli faults from each
         ExplainedError's CircuitErrorLocation at its exact instruction index, compile
         a noiseless detector sampler, and assert zero triggered detectors and exact
         observable-flip agreement with the DEM check.
    """
    c_flat = c.flattened()
    dem_det_xor: set[int] = set()
    dem_obs_xor: set[int] = set()
    inject_at: dict[int, list[list[tuple[str, int]]]] = {}
    all_locations_resolved = True

    for ee in explained_errs:
        for t in ee.dem_error_terms:
            dt = t.dem_target
            if dt.is_relative_detector_id():
                dem_det_xor.symmetric_difference_update({dt.val})
            elif dt.is_logical_observable_id():
                dem_obs_xor.symmetric_difference_update({dt.val})
        if not ee.circuit_error_locations:
            all_locations_resolved = False
            continue
        loc = ee.circuit_error_locations[0]
        if not loc.stack_frames or not loc.flipped_pauli_product:
            all_locations_resolved = False
            continue
        inst_idx = int(loc.stack_frames[0].instruction_offset)
        paulis = [
            (str(gt.gate_target.pauli_type), int(gt.gate_target.qubit_value))
            for gt in loc.flipped_pauli_product
        ]
        inject_at.setdefault(inst_idx, []).append(paulis)

    dem_obs_sorted = sorted(dem_obs_xor)
    dem_zero_syn = (len(dem_det_xor) == 0)

    # Physical reinjection into a noiseless copy of c_flat using deterministic p=1.0 CORRELATED_ERROR faults
    # (so Stim's detector sampler evaluates deviations against the exact noiseless reference circuit!)
    phys_zero_syn = False
    phys_flipped_obs: list[int] = []
    phys_verified = False
    if all_locations_resolved and len(explained_errs) > 0:
        c_inj = stim.Circuit()
        for idx, inst in enumerate(c_flat):
            if inst.name not in _STIM_NOISE_GATES:
                if inst.name in ("M", "MX", "MY", "MZ", "MR", "MRX", "MRY", "MRZ") and inst.gate_args_copy():
                    c_inj.append(inst.name, inst.targets_copy())
                else:
                    c_inj.append(inst)
            if idx in inject_at:
                for pauli_prod in inject_at[idx]:
                    targets = [getattr(stim, f"target_{pt.lower()}")(q) for pt, q in pauli_prod]
                    c_inj.append("CORRELATED_ERROR", targets, 1.0)
        d_samp, o_samp = c_inj.compile_detector_sampler(seed=0).sample(1, separate_observables=True)
        phys_zero_syn = bool(not np.any(d_samp))
        phys_flipped_obs = [int(i) for i in np.flatnonzero(o_samp[0])]
        phys_verified = bool(phys_zero_syn and len(phys_flipped_obs) > 0 and phys_flipped_obs == dem_obs_sorted)

    return {
        "weight_physical_faults": len(explained_errs),
        "zero_detector_syndrome": dem_zero_syn,
        "flipped_observables": dem_obs_sorted,
        "physical_reinjection_zero_detectors": phys_zero_syn,
        "physical_reinjection_flipped_observables": phys_flipped_obs,
        "physical_reinjection_verified": phys_verified,
        "valid_logical_witness": bool(dem_zero_syn and len(dem_obs_sorted) > 0 and phys_verified),
    }
