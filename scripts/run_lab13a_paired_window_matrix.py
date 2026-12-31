#!/usr/bin/env python3
"""
Complete Paired 12-Cell Sliding-Window Decoding Matrix (Section 5 of QEC Audit).

Preserves the original `data/lab13a_window_theorem.json` untouched and runs a complete,
within-basis, same-shot paired comparison of sliding-window widths W=3 vs W=d+1 across
ALL 6 configurations: d in {5, 7, 9} x basis in {Z, X} (12 cells total), using the
identical frozen Depth-14 Surface d <-> K186 magic-bridge circuits (SI1000-1x, p=1e-3)
and the standalone public open-source `ldpc.BpLsdDecoder`.

Outputs:
  data/lab13a_paired_window_matrix.json
  (includes exact circuit SHA-256, seeds, per-config block & logical spectator counts,
   paired discordant tables (b, c), exact McNemar p-values, Wilson CIs, exact 0-failure
   one-sided 95% upper bounds, and p50/p99 per-shot decode latencies).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from scipy.sparse import csc_matrix
from scipy.stats import binomtest
import stim
import ldpc
from ldpc.bplsd_decoder import BpLsdDecoder

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from koszul_universal import (
    __version__,
    build_trinomial_4d_koszul,
    build_surface_k186_bridge_spec,
    build_compressed_surface_k186_schedule,
    build_3phase_magic_bridge_circuit,
    exact_zero_upper_bound,
    wilson_ci,
)


def extract_dem_matrices(circuit: stim.Circuit):
    """Extract dense/sparse (H, L, priors, det_times) from an undecomposed Stim DEM."""
    dem = circuit.detector_error_model(decompose_errors=False)
    coords = circuit.get_detector_coordinates()
    n_det = dem.num_detectors
    n_obs = dem.num_observables
    det_times = np.array([int(round(coords[i][2])) for i in range(n_det)], dtype=np.int32)

    h_rows, h_cols = [], []
    l_rows, l_cols = [], []
    priors = []
    col = 0
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        dets = set()
        obs = set()
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                v = t.val
                if v in dets:
                    dets.remove(v)
                else:
                    dets.add(v)
            elif t.is_logical_observable_id():
                v = t.val
                if v in obs:
                    obs.remove(v)
                else:
                    obs.add(v)
        if not dets and not obs:
            continue
        for d in dets:
            h_rows.append(d)
            h_cols.append(col)
        for o in obs:
            l_rows.append(o)
            l_cols.append(col)
        priors.append(p)
        col += 1

    n_err = col
    H = csc_matrix(
        (np.ones(len(h_rows), dtype=np.uint8), (h_rows, h_cols)),
        shape=(n_det, n_err),
        dtype=np.uint8,
    )
    L = csc_matrix(
        (np.ones(len(l_rows), dtype=np.uint8), (l_rows, l_cols)),
        shape=(n_obs, n_err),
        dtype=np.uint8,
    )
    priors_arr = np.array(priors, dtype=np.float64)
    return H, L, priors_arr, det_times


def build_window_schedule(H: csc_matrix, det_times: np.ndarray, W: int, stride: int = 1):
    """Precompute overlapping sliding-window slices (W rounds, stride S) and commit columns."""
    t_min_all = int(det_times.min())
    t_max_all = int(det_times.max())
    n_err = H.shape[1]

    # Minimum detector time for each error column
    col_tmin = np.full(n_err, t_max_all + 1, dtype=np.int32)
    indptr = H.indptr
    indices = H.indices
    for c in range(n_err):
        ds = indices[indptr[c] : indptr[c + 1]]
        if len(ds):
            col_tmin[c] = int(det_times[ds].min())

    committed = np.zeros(n_err, dtype=bool)
    windows = []
    t0 = t_min_all
    while True:
        is_last = (t0 + W - 1) >= t_max_all
        t_hi = t_max_all if is_last else (t0 + W - 1)
        det_idx = np.flatnonzero((det_times >= t0) & (det_times <= t_hi))
        H_d = H[det_idx, :]
        # Active columns: uncommitted columns touching at least one detector in this window
        touched = np.asarray(H_d.sum(axis=0)).ravel() > 0
        col_idx = np.flatnonzero(touched & (~committed))
        if len(col_idx) > 0:
            if is_last:
                commit_local = np.arange(len(col_idx), dtype=np.int32)
            else:
                commit_local = np.flatnonzero(col_tmin[col_idx] < (t0 + stride)).astype(np.int32)
            commit_global = col_idx[commit_local]
            committed[commit_global] = True
            windows.append((det_idx, col_idx, commit_local, commit_global))
        if is_last:
            break
        t0 += stride

    return windows


def _decode_chunk(args: dict) -> dict:
    """Worker: decode a chunk of pre-sampled shots with BOTH W=3 and W=d+1 (exact same shots!)."""
    circuit = stim.Circuit(args["circuit_str"])
    d_s = args["d"]
    shots_det = args["shots_det"]
    shots_obs = args["shots_obs"]
    bp_max_iter = args["bp_max_iter"]
    lsd_order = args["lsd_order"]

    H, L, priors, det_times = extract_dem_matrices(circuit)
    H_csr = H.tocsr()
    L_csc = L.tocsc()
    n_shots, n_obs = shots_obs.shape

    results = {}
    for w_label, W in (("W3", 3), ("Wd", d_s + 1)):
        windows = build_window_schedule(H, det_times, W=W, stride=1)
        # Pre-instantiate decoders for each window
        win_objs = []
        for det_idx, col_idx, commit_local, commit_global in windows:
            H_sub = H_csr[det_idx, :][:, col_idx].tocsc()
            p_sub = np.clip(priors[col_idx], 1e-12, 0.499999)
            dec = BpLsdDecoder(
                H_sub,
                error_channel=p_sub.tolist(),
                bp_method="minimum_sum",
                max_iter=bp_max_iter,
                ms_scaling_factor=0.625,
                lsd_method="lsd_0",
                lsd_order=lsd_order,
            )
            H_commit = H[:, commit_global].tocsc()
            L_commit = L_csc[:, commit_global].tocsc()
            win_objs.append((det_idx, commit_local, dec, H_commit, L_commit))

        pred_obs = np.zeros((n_shots, n_obs), dtype=np.uint8)
        lat_us = np.zeros(n_shots, dtype=np.float64)

        for s in range(n_shots):
            t_start = time.perf_counter()
            syn = shots_det[s].copy()
            obs_acc = np.zeros(n_obs, dtype=np.uint8)
            for det_idx, commit_local, dec, H_commit, L_commit in win_objs:
                sub_syn = syn[det_idx]
                if not np.any(sub_syn):
                    continue
                corr = dec.decode(sub_syn)
                c_vec = corr[commit_local].astype(np.uint8)
                if np.any(c_vec):
                    syn ^= (H_commit @ c_vec).astype(np.uint8) & 1
                    obs_acc ^= (L_commit @ c_vec).astype(np.uint8) & 1
            pred_obs[s] = obs_acc
            lat_us[s] = (time.perf_counter() - t_start) * 1e6

        err_mat = (pred_obs ^ shots_obs).astype(np.uint8)
        results[w_label] = {
            "primary_err": err_mat[:, 0],
            "spec_blk_err": (err_mat[:, 1:].sum(axis=1) > 0).astype(np.uint8),
            "spec_log_sum": err_mat[:, 1:].sum(axis=1).astype(np.int32),
            "lat_us": lat_us,
        }
    return results


def run_config(k186: dict, d_s: int, basis: str, shots: int, workers: int, seed: int, bp_max_iter: int, lsd_order: int) -> dict:
    bspec = build_surface_k186_bridge_spec(k186, d_surf=d_s, use_redundant_k_tris=True)
    unm, mrg, ly = build_compressed_surface_k186_schedule(k186, bspec)
    c = build_3phase_magic_bridge_circuit(
        k186, bspec, unm, mrg, ly, basis=basis, R_pre=2, R_surg=d_s, R_post=2, p=1e-3, noise_model="SI1000-1x"
    )
    c_str = str(c)
    sha_full = hashlib.sha256(c_str.encode("utf-8")).hexdigest()
    dem = c.detector_error_model(decompose_errors=False)

    t0 = time.perf_counter()
    sampler = c.compile_detector_sampler(seed=seed)
    dets, obs = sampler.sample(shots, separate_observables=True)
    dets = dets.astype(np.uint8)
    obs = obs.astype(np.uint8)

    # Split shots into chunks across workers
    n_chunks = max(1, min(workers, shots // 50))
    splits = np.array_split(np.arange(shots), n_chunks)
    jobs = [
        {
            "circuit_str": c_str,
            "d": d_s,
            "shots_det": dets[idx],
            "shots_obs": obs[idx],
            "bp_max_iter": bp_max_iter,
            "lsd_order": lsd_order,
        }
        for idx in splits
    ]

    if n_chunks > 1:
        with ProcessPoolExecutor(max_workers=n_chunks) as ex:
            parts = list(ex.map(_decode_chunk, jobs))
    else:
        parts = [_decode_chunk(jobs[0])]

    out = {
        "d": d_s,
        "basis": basis,
        "Q_tot": int(ly["n_tot"]),
        "R_pre": 2,
        "R_surg": d_s,
        "R_post": 2,
        "noise_model": "SI1000-1x",
        "p": 1e-3,
        "shots": int(shots),
        "seed": int(seed),
        "circuit_sha256": sha_full,
        "circuit_sha256_16": sha_full[:16],
        "n_detectors": int(dem.num_detectors),
        "n_dem_errors": int(dem.num_errors),
        "n_spectators": int(obs.shape[1] - 1),
        "decoder": {
            "name": "ldpc.BpLsdDecoder",
            "ldpc_version": getattr(ldpc, "__version__", "unknown"),
            "bp_method": "minimum_sum",
            "max_iter": bp_max_iter,
            "ms_scaling_factor": 0.625,
            "lsd_method": "lsd_0",
            "lsd_order": lsd_order,
            "stride": 1,
        },
        "windows": {},
    }

    prim = {}
    for w_label, W in (("W3", 3), ("Wd", d_s + 1)):
        p_err = np.concatenate([pt[w_label]["primary_err"] for pt in parts])
        sb_err = np.concatenate([pt[w_label]["spec_blk_err"] for pt in parts])
        sl_sum = np.concatenate([pt[w_label]["spec_log_sum"] for pt in parts])
        lats = np.concatenate([pt[w_label]["lat_us"] for pt in parts])
        prim[w_label] = p_err

        pf = int(p_err.sum())
        sf_blk = int(sb_err.sum())
        sf_log = int(sl_sum.sum())
        pr, plo, phi = wilson_ci(pf, shots)
        sr, slo, shi = wilson_ci(sf_blk, shots)
        out["windows"][w_label] = {
            "W": W,
            "primary_fail": pf,
            "primary_rate": pr,
            "primary_wilson_ci95": [plo, phi],
            "primary_onesided_95_ub": exact_zero_upper_bound(shots) if pf == 0 else None,
            "spec29_failed_blocks": sf_blk,
            "spec29_block_rate": sr,
            "spec29_block_wilson_ci95": [slo, shi],
            "spec29_block_onesided_95_ub": exact_zero_upper_bound(shots) if sf_blk == 0 else None,
            "spec29_failed_logicals_sum": sf_log,
            "p50_us": float(np.percentile(lats, 50)),
            "p99_us": float(np.percentile(lats, 99)),
        }

    # Exact paired McNemar analysis (same shots decoded by W=3 and W=d+1)
    e3 = prim["W3"]
    ed = prim["Wd"]
    both_ok = int(np.sum((e3 == 0) & (ed == 0)))
    only_w3_fail = int(np.sum((e3 == 1) & (ed == 0)))
    only_wd_fail = int(np.sum((e3 == 0) & (ed == 1)))
    both_fail = int(np.sum((e3 == 1) & (ed == 1)))
    disc = only_w3_fail + only_wd_fail
    mcnemar_p = float(binomtest(only_w3_fail, disc, 0.5).pvalue) if disc > 0 else 1.0
    out["paired_mcnemar_W3_vs_Wd"] = {
        "both_ok": both_ok,
        "only_W3_fail_b": only_w3_fail,
        "only_Wd_fail_c": only_wd_fail,
        "both_fail": both_fail,
        "mcnemar_p_two_sided": mcnemar_p,
        "rate_diff_W3_minus_Wd": (int(e3.sum()) - int(ed.sum())) / float(shots),
    }
    out["wall_s"] = round(time.perf_counter() - t0, 2)
    print(
        f"  [d={d_s} {basis}] shots={shots} | "
        f"W=3: {out['windows']['W3']['primary_fail']}/{shots} (spec_blk={out['windows']['W3']['spec29_failed_blocks']}, p50={out['windows']['W3']['p50_us']/1e3:.1f}ms) | "
        f"W={d_s+1}: {out['windows']['Wd']['primary_fail']}/{shots} (spec_blk={out['windows']['Wd']['spec29_failed_blocks']}, p50={out['windows']['Wd']['p50_us']/1e3:.1f}ms) | "
        f"paired (b={only_w3_fail}, c={only_wd_fail}, p={mcnemar_p:.4g}) | {out['wall_s']}s",
        flush=True,
    )
    return out


def main():
    parser = argparse.ArgumentParser(description="Paired 12-cell sliding-window audit for Lab 13A.")
    parser.add_argument("--shots", type=int, default=2000, help="Paired shots per (d, basis) configuration.")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--bp-max-iter", type=int, default=30)
    parser.add_argument("--lsd-order", type=int, default=0)
    parser.add_argument("--base-seed", type=int, default=20261230)
    parser.add_argument(
        "--out",
        type=str,
        default=str(ROOT / "data" / "lab13a_paired_window_matrix.json"),
    )
    args = parser.parse_args()

    k186 = build_trinomial_4d_koszul("K186")
    print("=" * 96, flush=True)
    print(
        f"PAIRED 12-CELL SLIDING-WINDOW AUDIT (shots={args.shots}/cfg, workers={args.workers}, "
        f"open ldpc.BpLsdDecoder, SI1000-1x p=1e-3)",
        flush=True,
    )
    print("=" * 96, flush=True)

    t_all = time.perf_counter()
    results = {}
    for d_s in (5, 7, 9):
        for b_idx, basis in enumerate(("Z", "X")):
            key = f"d{d_s}_{basis}"
            seed = args.base_seed + d_s * 100 + b_idx
            results[key] = run_config(
                k186, d_s, basis, args.shots, args.workers, seed, args.bp_max_iter, args.lsd_order
            )

    payload = {
        "metadata": {
            "package": "koszul4d-universal-logic",
            "version": __version__,
            "stim_version": stim.__version__,
            "ldpc_version": getattr(ldpc, "__version__", "unknown"),
            "description": (
                "Complete 12-cell paired same-shot sliding-window decoding matrix (d in {5,7,9}, "
                "basis in {Z,X}, W in {3, d+1}) isolating window width within each fixed basis and distance. "
                "Preserves original data/lab13a_window_theorem.json untouched."
            ),
            "total_wall_s": round(time.perf_counter() - t_all, 2),
        },
        "configs": results,
    }
    out_p = Path(args.out)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved paired 12-cell matrix to {out_p} in {payload['metadata']['total_wall_s']}s!", flush=True)


if __name__ == "__main__":
    main()
