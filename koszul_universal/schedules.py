"""
Exact Conflict-Free, Commutation-Preserving Depth-13 Bulk & Depth-14 Merged CX Schedules
for K186 Selective Gauging, Surface Code <-> K186 Magic-State |T> Bridge, and
Dual-Merge Selective CNOT_{0->1} (+1 single CX tick above pure bulk Depth-13!).
"""
from __future__ import annotations

import numpy as np
from .algebra import SECTORS_4D

DEPTH13_UNIVERSAL_SCHEDULE = np.array([
    [3, 6, 8, 11, 2, 5, 1, 12, 0, 4, 7, 10],
    [10, 7, 2, 9, 1, 3, 6, 11, 4, 12, 8, 5],
    [9, 0, 11, 7, 5, 6, 1, 2, 12, 3, 8, 4],
    [10, 8, 3, 0, 5, 6, 2, 12, 7, 1, 11, 9],
    [12, 0, 9, 8, 4, 10, 3, 1, 11, 6, 7, 5],
    [7, 2, 4, 12, 11, 0, 9, 6, 5, 3, 10, 8],
], dtype=np.int32)


def _sector_specs() -> list[list[tuple[str, int, int, int]]]:
    specs_all = []
    for a, b in SECTORS_4D:
        c_idx, d_idx = [x for x in range(4) if x not in (a, b)]
        specs = (
            [("Z", a, b, t) for t in range(3)]
            + [("Z", b, a, t) for t in range(3)]
            + [("X", c_idx, d_idx, t) for t in range(3)]
            + [("X", d_idx, c_idx, t) for t in range(3)]
        )
        specs_all.append(specs)
    return specs_all


def build_depth13_cx_layers(L: int, polys: list[tuple[int, int, int]]) -> list[list[int]]:
    n_data, n_anc = 6 * L, 4 * L
    z_off, x_off = n_data, n_data + n_anc
    D = int(DEPTH13_UNIVERSAL_SCHEDULE.max()) + 1
    cx_layers: list[list[int]] = [[] for _ in range(D)]
    specs_all = _sector_specs()
    for pi in range(6):
        for sl, (kind, chk, partner, t_idx) in enumerate(specs_all[pi]):
            tk = int(DEPTH13_UNIVERSAL_SCHEDULE[pi, sl])
            s_val = polys[partner][t_idx]
            for u in range(L):
                anc_l = chk * L + u
                if kind == "Z":
                    dq = pi * L + ((u + s_val) % L)
                    cx_layers[tk].extend([dq, z_off + anc_l])
                else:
                    dq = pi * L + ((u - s_val) % L)
                    cx_layers[tk].extend([x_off + anc_l, dq])
    return cx_layers


def build_compressed_gauging_schedule(code: dict, spec: dict) -> tuple[list[list[int]], list[list[int]], dict]:
    """Depth-14 compressed merged schedule (+1 tick above Depth-13 bulk) for K186 selective Z_0 gauging."""
    L = code["L"]
    n_bulk, n_anc_bulk = code["n"], 4 * L
    m_e, n_v, n_tri = len(spec["edges"]), len(spec["S"]), len(spec["tris"])
    edge_off = n_bulk
    zb_off = edge_off + m_e
    xb_off = zb_off + n_anc_bulk
    zv_off = xb_off + n_anc_bulk
    xt_off = zv_off + n_v
    n_total_q = xt_off + n_tri

    raw_bulk = build_depth13_cx_layers(L, code["polys"])
    def remap(q: int) -> int:
        if q < n_bulk: return q
        if q < n_bulk + n_anc_bulk: return zb_off + (q - n_bulk)
        return xb_off + (q - n_bulk - n_anc_bulk)

    bulk_layers = [[remap(q) for q in layer] for layer in raw_bulk]
    merged_layers = [list(layer) for layer in bulk_layers]
    busy = [set(layer) for layer in merged_layers]

    t_ext = {}
    for ei, (r, _) in enumerate(spec["edges"]):
        ctrl, targ = xb_off + r, edge_off + ei
        for tk in range(13):
            if ctrl not in busy[tk] and targ not in busy[tk]:
                merged_layers[tk].extend([ctrl, targ]); busy[tk].add(ctrl); busy[tk].add(targ)
                t_ext[ei] = tk; break
        assert ei in t_ext

    max_x_on_edge = {ei: t_ext[ei] for ei in range(m_e)}
    for ti, tri in enumerate(spec["tris"]):
        anc = xt_off + ti
        for ei in tri:
            targ = edge_off + ei
            placed = False
            for tk in range(len(merged_layers)):
                if anc not in busy[tk] and targ not in busy[tk]:
                    merged_layers[tk].extend([anc, targ]); busy[tk].add(anc); busy[tk].add(targ)
                    max_x_on_edge[ei] = max(max_x_on_edge[ei], tk); placed = True; break
            if not placed:
                tk = len(merged_layers); merged_layers.append([anc, targ]); busy.append({anc, targ})
                max_x_on_edge[ei] = max(max_x_on_edge[ei], tk)

    while len(merged_layers) < 14:
        merged_layers.append([]); busy.append(set())
    for vi, q_data in enumerate(spec["S"]):
        merged_layers[13].extend([q_data, zv_off + vi]); busy[13].add(q_data); busy[13].add(zv_off + vi)

    ev_gates = sorted((max_x_on_edge[ei] + 1, edge_off + ei, zv_off + vi) for vi in range(n_v) for ei in spec["v_to_edges"][vi])
    for min_tk, ctrl, targ in ev_gates:
        placed = False
        for tk in range(min_tk, len(merged_layers)):
            if ctrl not in busy[tk] and targ not in busy[tk]:
                merged_layers[tk].extend([ctrl, targ]); busy[tk].add(ctrl); busy[tk].add(targ)
                placed = True; break
        if not placed:
            while len(merged_layers) < min_tk:
                merged_layers.append([]); busy.append(set())
            merged_layers.append([ctrl, targ]); busy.append({ctrl, targ})

    layout = {
        "n_bulk": n_bulk, "m_e": m_e, "n_anc_bulk": n_anc_bulk, "n_v": n_v, "n_tri": n_tri, "n_total_q": n_total_q,
        "edge_off": edge_off, "zb_off": zb_off, "xb_off": xb_off, "zv_off": zv_off, "xt_off": xt_off,
        "depth_bulk": len(bulk_layers), "depth_merged": len(merged_layers),
    }
    return bulk_layers, merged_layers, layout


def build_compressed_surface_k186_schedule(k186: dict, bspec: dict) -> tuple[list[list[int]], list[list[int]], dict]:
    """Depth-14 compressed schedule for Surface Code (d=5,7,9) <-> K186 magic-state |T> bridge."""
    L, n_k = k186["L"], k186["n"]
    surf = bspec["surf"]
    n_s, m_e = surf["n"], len(bspec["edges"])
    n_zk = n_xk = 4 * L
    n_zs, n_xs = len(surf["z_checks"]), len(surf["x_checks"])
    n_v, n_c = len(bspec["S"]), len(bspec["cycles"])
    s_off = n_k; e_off = s_off + n_s; zk_off = e_off + m_e; xk_off = zk_off + n_zk
    zs_off = xk_off + n_xk; xs_off = zs_off + n_zs; zv_off = xs_off + n_xs; xc_off = zv_off + n_v
    n_tot = xc_off + n_c

    raw_k = build_depth13_cx_layers(L, k186["polys"])
    def remap_k(q: int) -> int:
        if q < n_k: return q
        if q < n_k + n_zk: return zk_off + (q - n_k)
        return xk_off + (q - n_k - n_zk)

    unmerged_layers = [[remap_k(q) for q in layer] for layer in raw_k]
    for zi, ch in enumerate(surf["z_checks"]):
        for tk, q in ch: unmerged_layers[tk].extend([s_off + q, zs_off + zi])
    for xi, ch in enumerate(surf["x_checks"]):
        for tk, q in ch: unmerged_layers[tk].extend([xs_off + xi, s_off + q])

    merged_layers = [list(layer) for layer in unmerged_layers]
    busy = [set(layer) for layer in merged_layers]
    max_x_on_edge = {ei: -1 for ei in range(m_e)}

    for ei, (kind, r, _) in enumerate(bspec["edges"]):
        if kind == "B": continue
        ctrl = (xk_off + r) if kind == "K" else (xs_off + r)
        targ = e_off + ei
        for tk in range(13):
            if ctrl not in busy[tk] and targ not in busy[tk]:
                merged_layers[tk].extend([ctrl, targ]); busy[tk].add(ctrl); busy[tk].add(targ)
                max_x_on_edge[ei] = max(max_x_on_edge[ei], tk); break
        assert max_x_on_edge[ei] >= 0

    for ci, cyc in enumerate(bspec["cycles"]):
        anc = xc_off + ci
        for ei in cyc:
            targ = e_off + ei
            placed = False
            for tk in range(len(merged_layers)):
                if anc not in busy[tk] and targ not in busy[tk]:
                    merged_layers[tk].extend([anc, targ]); busy[tk].add(anc); busy[tk].add(targ)
                    max_x_on_edge[ei] = max(max_x_on_edge[ei], tk); placed = True; break
            if not placed:
                tk = len(merged_layers); merged_layers.append([anc, targ]); busy.append({anc, targ})
                max_x_on_edge[ei] = max(max_x_on_edge[ei], tk)

    while len(merged_layers) < 14:
        merged_layers.append([]); busy.append(set())
    for vi, q_global in enumerate(bspec["S"]):
        merged_layers[13].extend([q_global, zv_off + vi]); busy[13].add(q_global); busy[13].add(zv_off + vi)

    ev_gates = sorted((max_x_on_edge[ei] + 1, e_off + ei, zv_off + vi) for vi in range(n_v) for ei in bspec["v_to_edges"][vi])
    for min_tk, ctrl, targ in ev_gates:
        placed = False
        for tk in range(min_tk, len(merged_layers)):
            if ctrl not in busy[tk] and targ not in busy[tk]:
                merged_layers[tk].extend([ctrl, targ]); busy[tk].add(ctrl); busy[tk].add(targ)
                placed = True; break
        if not placed:
            while len(merged_layers) < min_tk:
                merged_layers.append([]); busy.append(set())
            merged_layers.append([ctrl, targ]); busy.append({ctrl, targ})

    layout = {
        "n_k": n_k, "n_s": n_s, "m_e": m_e, "n_zk": n_zk, "n_xk": n_xk,
        "n_zs": n_zs, "n_xs": n_xs, "n_v": n_v, "n_c": n_c, "n_tot": n_tot,
        "s_off": s_off, "e_off": e_off, "zk_off": zk_off, "xk_off": xk_off,
        "zs_off": zs_off, "xs_off": xs_off, "zv_off": zv_off, "xc_off": xc_off,
        "depth_unmerged": len(unmerged_layers), "depth_merged": len(merged_layers),
    }
    return unmerged_layers, merged_layers, layout


def build_cnot_depth14_schedules(k186: dict, cspec: dict):
    """Unified Depth-13 / Depth-14 / Depth-14 schedules reusing adapter qubits across Merge 1 and Merge 2."""
    L, n_k = k186["L"], k186["n"]
    surf, b1, b2 = cspec["surf"], cspec["b1"], cspec["b2"]
    n_s, m_e = surf["n"], b1["m_e"]
    n_zk = n_xk = 4 * L
    n_zs, n_xs = len(surf["z_checks"]), len(surf["x_checks"])
    n_v, n_c = len(b1["S"]), len(b1["cycles"])
    s_off = n_k; e_off = s_off + n_s; zk_off = e_off + m_e; xk_off = zk_off + n_zk
    zs_off = xk_off + n_xk; xs_off = zs_off + n_zs; va_off = xs_off + n_xs; ca_off = va_off + n_v
    n_tot = ca_off + n_c

    raw_k = build_depth13_cx_layers(L, k186["polys"])
    def remap_k(q: int) -> int:
        if q < n_k: return q
        if q < n_k + n_zk: return zk_off + (q - n_k)
        return xk_off + (q - n_k - n_zk)

    unmerged_layers = [[remap_k(q) for q in layer] for layer in raw_k]
    for zi, ch in enumerate(surf["z_checks"]):
        for tk, q in ch: unmerged_layers[tk].extend([s_off + q, zs_off + zi])
    for xi, ch in enumerate(surf["x_checks"]):
        for tk, q in ch: unmerged_layers[tk].extend([xs_off + xi, s_off + q])

    def build_merge_layers(bridge: dict, is_z_merge: bool) -> list[list[int]]:
        ml = [list(layer) for layer in unmerged_layers]
        busy = [set(layer) for layer in ml]
        max_opp = {ei: -1 for ei in range(m_e)}
        for ei, (kind, r, _) in enumerate(bridge["edges"]):
            if kind == "B": continue
            if is_z_merge:
                ctrl, targ = ((xk_off + r) if kind == "K" else (xs_off + r)), e_off + ei
            else:
                ctrl, targ = e_off + ei, ((zk_off + r) if kind == "K" else (zs_off + r))
            for tk in range(13):
                if ctrl not in busy[tk] and targ not in busy[tk]:
                    ml[tk].extend([ctrl, targ]); busy[tk].add(ctrl); busy[tk].add(targ)
                    max_opp[ei] = max(max_opp[ei], tk); break
            assert max_opp[ei] >= 0

        for ci, cyc in enumerate(bridge["cycles"]):
            anc = ca_off + ci
            for ei in cyc:
                ctrl, targ = (anc, e_off + ei) if is_z_merge else (e_off + ei, anc)
                placed = False
                for tk in range(len(ml)):
                    if ctrl not in busy[tk] and targ not in busy[tk]:
                        ml[tk].extend([ctrl, targ]); busy[tk].add(ctrl); busy[tk].add(targ)
                        max_opp[ei] = max(max_opp[ei], tk); placed = True; break
                if not placed:
                    tk = len(ml); ml.append([ctrl, targ]); busy.append({ctrl, targ})
                    max_opp[ei] = max(max_opp[ei], tk)

        while len(ml) < 14:
            ml.append([]); busy.append(set())
        for vi, q_g in enumerate(bridge["S"]):
            anc = va_off + vi
            ctrl, targ = (q_g, anc) if is_z_merge else (anc, q_g)
            ml[13].extend([ctrl, targ]); busy[13].add(ctrl); busy[13].add(targ)

        ev_gates = []
        for vi in range(n_v):
            for ei in bridge["v_to_edges"][vi]:
                anc = va_off + vi
                ctrl, targ = (e_off + ei, anc) if is_z_merge else (anc, e_off + ei)
                ev_gates.append((max_opp[ei] + 1, ctrl, targ))
        ev_gates.sort()
        for min_tk, ctrl, targ in ev_gates:
            placed = False
            for tk in range(min_tk, len(ml)):
                if ctrl not in busy[tk] and targ not in busy[tk]:
                    ml[tk].extend([ctrl, targ]); busy[tk].add(ctrl); busy[tk].add(targ)
                    placed = True; break
            if not placed:
                while len(ml) < min_tk:
                    ml.append([]); busy.append(set())
                ml.append([ctrl, targ]); busy.append({ctrl, targ})
        return ml

    m1_layers = build_merge_layers(b1, True)
    m2_layers = build_merge_layers(b2, False)
    layout = {
        "n_k": n_k, "n_s": n_s, "m_e": m_e, "n_zk": n_zk, "n_xk": n_xk,
        "n_zs": n_zs, "n_xs": n_xs, "n_v": n_v, "n_c": n_c, "n_tot": n_tot,
        "s_off": s_off, "e_off": e_off, "zk_off": zk_off, "xk_off": xk_off,
        "zs_off": zs_off, "xs_off": xs_off, "va_off": va_off, "ca_off": ca_off,
        "depth_unm": len(unmerged_layers), "depth_m1": len(m1_layers), "depth_m2": len(m2_layers),
    }
    return unmerged_layers, m1_layers, m2_layers, layout
