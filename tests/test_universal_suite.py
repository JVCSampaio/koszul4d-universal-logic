"""Pytest verification suite for koszul4d-universal-logic."""
from __future__ import annotations

from itertools import combinations
import json
import math
from pathlib import Path
import re
import numpy as np
import pytest

from koszul_universal import (
    __version__,
    TRINOMIAL_SPECS,
    MANUSCRIPT_ERRONEOUS_SPECS_NEGATIVE_CONTROLS,
    K186_Z0_W9_QUBITS,
    K378_Z0_W12_QUBITS,
    build_trinomial_4d_koszul,
    build_trinomial_4d_koszul_from_spec,
    parse_manuscript_trinomial_specs,
    verify_fold_H,
    verify_fold_CZ,
    verify_k186_30_addressability,
    extract_gauging_graph_spec,
    build_surface_k186_bridge_spec,
    build_cnot_basis_and_bridges,
    build_compressed_gauging_schedule,
    build_compressed_surface_k186_schedule,
    build_cnot_depth14_schedules,
    build_3phase_gauging_circuit,
    build_3phase_magic_bridge_circuit,
    build_full_2merge_cnot_circuit,
    build_surface_2patch_surgery_si1000,
    verify_universal_gadget_tableaus,
    verify_phase_injection_exact_matrices,
    verify_cnot_pauli_generators_and_choi,
    validate_witness_on_circuit,
    verify_sheared_6x6_zero_ghosts,
    compute_neutral_atom_shuttling_budget,
    exact_zero_upper_bound,
    wilson_ci,
    risk_difference_ci,
    summarize_spectator_record,
)

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def k186():
    return build_trinomial_4d_koszul("K186")


@pytest.fixture(scope="module")
def k378():
    return build_trinomial_4d_koszul("K378")


def test_package_version_centralized():
    cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    m = re.search(r'^version:\s*"([^"]+)"', cff, re.MULTILINE)
    assert m is not None
    assert __version__ == m.group(1)


def test_trinomial_codes_c4_free_and_weights(k186, k378):
    assert (k186["n"], k186["k"], k186["rank_X"], k186["rank_Z"], k186["c4_X"], k186["c4_Z"]) == (186, 30, 78, 78, 0, 0)
    assert (k378["n"], k378["k"], k378["rank_X"], k378["rank_Z"], k378["c4_X"], k378["c4_Z"]) == (378, 36, 171, 171, 0, 0)
    for code in (k186, k378):
        assert code["w_X_min"] == 9 and code["w_X"] == 9
        assert code["w_Z_min"] == 9 and code["w_Z"] == 9
        assert code["col_X_min"] == 6 and code["col_X_max"] == 6
        assert code["col_Z_min"] == 6 and code["col_Z_max"] == 6
        assert not np.any((code["H_X"].astype(np.int32) @ code["H_Z"].T.astype(np.int32)) & 1)
        assert not np.any((code["M_Z"].astype(np.int32) @ code["H_Z"].astype(np.int32)) & 1)
        assert not np.any((code["M_X"].astype(np.int32) @ code["H_X"].astype(np.int32)) & 1)


def test_manuscript_latex_specs_and_negative_controls():
    tex_path = ROOT / "paper" / "koszul4d_universal_logic.tex"
    parsed = parse_manuscript_trinomial_specs(tex_path)
    for code_name in ("K186", "K378"):
        spec = TRINOMIAL_SPECS[code_name]
        assert parsed[code_name]["L"] == spec["L"]
        assert parsed[code_name]["polys"] == spec["polys"]
        rebuilt = build_trinomial_4d_koszul_from_spec(parsed[code_name]["L"], parsed[code_name]["polys"], code_name)
        assert rebuilt["k"] == spec["k"]
        assert rebuilt["c4_X"] == 0 and rebuilt["c4_Z"] == 0

    # Negative controls: pre-errata erroneous exponents MUST give k=0 and c4 > 0
    for neg_name, neg in MANUSCRIPT_ERRONEOUS_SPECS_NEGATIVE_CONTROLS.items():
        bad = build_trinomial_4d_koszul_from_spec(neg["L"], neg["polys"], neg_name)
        assert bad["rank_X"] == neg["expected_rank_X"]
        assert bad["rank_Z"] == neg["expected_rank_Z"]
        assert bad["k"] == 0
        assert (bad["c4_X"], bad["c4_Z"]) == neg["expected_c4"]

    # Swapping even a single K186 exponent tuple to the erroneous one must fail consistency
    tampered_polys = list(TRINOMIAL_SPECS["K186"]["polys"])
    tampered_polys[0] = (0, 1, 3)
    tampered = build_trinomial_4d_koszul_from_spec(31, tampered_polys, "K186_tampered")
    assert tampered["k"] != 30 or tampered["c4_X"] != 0


def test_auditoria_koszul_matrix_equivalence_bruteforce_and_tampered_witness(k186, k378):
    # 1. Independently reconstruct H_X and H_Z with the exact integer-bitmask formula from scripts/auditoria_koszul.py
    def build_bitmask_hz_hx(L: int, ex: list[tuple[int, int]]):
        pairs = list(combinations(range(4), 2))
        mats = []
        for flip in (0, 1):
            rows = [0] * (4 * L)
            for s, ij in enumerate(pairs):
                i, j = sorted(set(range(4)) - set(ij)) if flip else ij
                for a, b in [(i, j), (j, i)]:
                    for t in range(L):
                        for h in (0, *ex[b]):
                            rows[a * L + t] ^= 1 << (s * L + (t + (-h if flip else h)) % L)
            M = np.zeros((4 * L, 6 * L), dtype=np.uint8)
            for r_idx, rv in enumerate(rows):
                for c_idx in range(6 * L):
                    if (rv >> c_idx) & 1:
                        M[r_idx, c_idx] = 1
            mats.append(M)
        return mats[0], mats[1]  # (H_Z, H_X)

    for code in (k186, k378):
        ex = [(p[1], p[2]) for p in code["polys"]]
        hz_ind, hx_ind = build_bitmask_hz_hx(code["L"], ex)
        assert np.array_equal(hz_ind, code["H_Z"])
        assert np.array_equal(hx_ind, code["H_X"])

    # 2. Tampered witness test: flipping one bit breaks zero-syndrome; stabilizer fails rank increase
    for code, wit in ((k186, K186_Z0_W9_QUBITS), (k378, K378_Z0_W12_QUBITS)):
        v_good = np.zeros(code["n"], dtype=np.uint8)
        v_good[wit] = 1
        assert not np.any((code["H_X"].astype(np.int32) @ v_good) & 1)
        v_tamp = v_good.copy()
        v_tamp[wit[0]] ^= 1
        assert np.any((code["H_X"].astype(np.int32) @ v_tamp) & 1)

    # 3. Verify DFS pruning completeness against exact brute force on Steane [[7,1,3]]
    H_steane = [
        0b1010101,
        0b0110011,
        0b0001111,
    ]
    n_st = 7
    def gf2_rank_int(rows: list[int]) -> int:
        b: dict[int, int] = {}
        for a in rows:
            while a:
                j = a.bit_length()
                if j not in b:
                    b[j] = a
                    break
                a ^= b[j]
        return len(b)

    # Exact brute force distance on Steane [[7,1,3]]
    r_base = gf2_rank_int(H_steane)
    bf_min = n_st + 1
    for mask in range(1, 1 << n_st):
        if all((row & mask).bit_count() % 2 == 0 for row in H_steane):
            if gf2_rank_int(H_steane + [mask]) > r_base:
                bf_min = min(bf_min, mask.bit_count())
    assert bf_min == 3

    # Same branch-and-bound pruning logic as auditoria_koszul.py (max col degree = 3 for Steane)
    cols = [sum(1 << j for j, a in enumerate(H_steane) if (a >> i) & 1) for i in range(n_st)]
    max_col_deg = max(c.bit_count() for c in cols)
    neigh = [[i for i in range(n_st) if (a >> i) & 1] for a in H_steane]
    found_logicals = []

    def dfs_small(s: int, used: int, r: int, chosen: int):
        if not s:
            if gf2_rank_int(H_steane + [chosen]) > r_base:
                found_logicals.append(chosen)
            return
        if s.bit_count() > max_col_deg * r:
            return
        choices = neigh[(s & -s).bit_length() - 1]
        for i in choices:
            if not (used >> i) & 1:
                dfs_small(s ^ cols[i], used | (1 << i), r - 1, chosen | (1 << i))
                used |= 1 << i

    # Must find ZERO logicals through weight 2 and MUST find weight-3 logicals at budget 3
    for i in range(n_st):
        dfs_small(cols[i], (1 << (i + 1)) - 1, 1, 1 << i)
    assert len(found_logicals) == 0
    for i in range(n_st):
        dfs_small(cols[i], (1 << (i + 1)) - 1, 2, 1 << i)
    assert len(found_logicals) > 0 and min(x.bit_count() for x in found_logicals) == bf_min


def test_depth1_fold_H_and_fold_CZ(k186, k378):
    fh186 = verify_fold_H(k186)
    fc186 = verify_fold_CZ(k186)
    assert fh186["valid_shifts"] == 31 and fh186["tableau_exact_plus1"]
    assert fc186["valid_shifts"] == 31 and fc186["full_rank_all"] and fc186["span_dim"] == 5

    fh378 = verify_fold_H(k378)
    fc378 = verify_fold_CZ(k378)
    assert fh378["valid_shifts"] == 63 and fh378["tableau_exact_plus1"]
    assert fc378["valid_shifts"] == 63 and fc378["full_rank_all"] and fc378["span_dim"] == 6


def test_k186_complete_30_addressability(k186):
    addr = verify_k186_30_addressability(k186)
    assert addr["total_rank_spanned"] == 30
    assert addr["all_6_lines_simple"]


def test_depth14_selective_gauging_p0(k186):
    spec = extract_gauging_graph_spec(k186, use_redundant_triangles=True)
    assert len(spec["edges"]) == 27 and len(spec["tris"]) == 30
    bl, ml, ly = build_compressed_gauging_schedule(k186, spec)
    assert ly["depth_bulk"] == 13 and ly["depth_merged"] == 14 and ly["n_total_q"] == 500
    for basis in ("Z", "X"):
        c = build_3phase_gauging_circuit(k186, spec, bl, ml, ly, basis=basis, R_pre=2, R_surg=5, R_post=2, p=0.0)
        d0, o0 = c.compile_detector_sampler(seed=1).sample(16, separate_observables=True)
        assert not np.any(d0) and not np.any(o0)


@pytest.mark.parametrize("d_s,q_exp", [(5, 567), (7, 623), (9, 695)])
def test_depth14_surface_magic_bridge_p0(k186, d_s, q_exp):
    bspec = build_surface_k186_bridge_spec(k186, d_surf=d_s, use_redundant_k_tris=True)
    unm, mrg, ly = build_compressed_surface_k186_schedule(k186, bspec)
    assert ly["depth_unmerged"] == 13 and ly["depth_merged"] == 14 and ly["n_tot"] == q_exp
    for basis in ("Z", "X"):
        c = build_3phase_magic_bridge_circuit(k186, bspec, unm, mrg, ly, basis=basis, R_pre=2, R_surg=d_s, R_post=2, p=0.0)
        d0, o0 = c.compile_detector_sampler(seed=1).sample(16, separate_observables=True)
        assert not np.any(d0) and not np.any(o0)


@pytest.mark.parametrize("d_s,q_exp", [(5, 567), (7, 623)])
def test_depth14_full_2merge_cnot_p0(k186, d_s, q_exp):
    cspec = build_cnot_basis_and_bridges(k186, d_surf=d_s, use_redundant_k_tris=True)
    unm, m1, m2, ly = build_cnot_depth14_schedules(k186, cspec)
    assert ly["depth_m1"] == 14 and ly["depth_m2"] == 14 and ly["n_tot"] == q_exp
    for tb in ("Z", "X"):
        c = build_full_2merge_cnot_circuit(k186, cspec, unm, m1, m2, ly, test_basis=tb, R_pre=2, R_surg=d_s, R_post=2, p=0.0)
        d0, o0 = c.compile_detector_sampler(seed=1).sample(16, separate_observables=True)
        assert not np.any(d0) and not np.any(o0)


def test_surface_2patch_baseline_p0():
    for d_s in (5, 7, 9):
        for basis in ("Z", "X"):
            c, _ = build_surface_2patch_surgery_si1000(d_s, basis=basis, R_pre=2, R_surg=d_s, R_post=2, p=0.0)
            d0, o0 = c.compile_detector_sampler(seed=1).sample(16, separate_observables=True)
            assert not np.any(d0) and not np.any(o0)


def test_depth14_k378_selective_gauging_p0(k378):
    spec = extract_gauging_graph_spec(k378, z_qubits=K378_Z0_W12_QUBITS, use_redundant_triangles=True)
    assert len(spec["edges"]) == 36 and len(spec["tris"]) == 29
    bl, ml, ly = build_compressed_gauging_schedule(k378, spec)
    assert ly["depth_bulk"] == 13 and ly["depth_merged"] == 14 and ly["n_total_q"] == 959
    for basis, n_obs_exp in (("Z", 36), ("X", 35)):
        c = build_3phase_gauging_circuit(k378, spec, bl, ml, ly, basis=basis, R_pre=2, R_surg=5, R_post=2, p=0.0)
        d0, o0 = c.compile_detector_sampler(seed=1).sample(16, separate_observables=True)
        assert o0.shape[1] == n_obs_exp and not np.any(d0) and not np.any(o0)


def test_phase_injection_S_and_T_exact_matrices_and_negative_control():
    tab = verify_universal_gadget_tableaus(trials=50)
    assert tab["cnot_passed"] == 50 and tab["s_gate_passed"] == 50 and tab["phase_gate_tested"] == "Clifford_S_only"

    res = verify_phase_injection_exact_matrices()
    assert res["S_gate"]["all_passed"] and res["S_gate"]["max_op_err"] < 1e-12
    assert res["T_gate"]["all_passed"] and res["T_gate"]["max_op_err"] < 1e-12
    assert res["negative_control_caught_z1_failure"]


def test_cnot_pauli_generators_and_choi_with_spectator():
    res = verify_cnot_pauli_generators_and_choi()
    assert res["all_passed"]
    assert res["branches_passed"] == 8
    assert abs(res["min_choi_fidelity"] - 1.0) < 1e-12
    assert res["max_pauli_generator_err"] < 1e-12


def test_spectator_statistical_unit_and_controls():
    # 1. Exact one-sided 95% binomial upper bounds for 0 failures
    assert math.isclose(exact_zero_upper_bound(10_000, 0.05), 2.9952837e-4, rel_tol=1e-4)
    assert math.isclose(exact_zero_upper_bound(30_000, 0.05), 9.985277e-5, rel_tol=1e-4)
    # Two-sided Wilson upper bound for 0/10k differs cleanly from one-sided exact UB
    _, w_lo, w_hi = wilson_ci(0, 10_000)
    assert w_lo == 0.0 and w_hi > exact_zero_upper_bound(10_000, 0.05)

    # 2. Multi-failure burst blocks in Lab 14 isolated bulk controls (R=11 & R=13)
    d14 = json.loads((ROOT / "data" / "lab14_prx_blindagem.json").read_text(encoding="utf-8"))
    r11x = d14["k186_isolated_bulk_50k"]["R11_X"]
    r13x = d14["k186_isolated_bulk_50k"]["R13_X"]
    assert r11x["blk29_hybrid"] == 2 and r11x["sum29_hybrid"] == 21
    assert r13x["blk29_hybrid"] == 2 and r13x["sum30_hybrid"] == 27 and r13x["sum29_hybrid"] == 26
    s11 = summarize_spectator_record("R11_X_bulk", 50_000, r11x["blk29_hybrid"], 29, r11x["sum29_hybrid"], basis="X")
    assert s11["mean_logicals_per_failed_block"] == 10.5
    s13 = summarize_spectator_record("R13_X_bulk", 50_000, r13x["blk29_hybrid"], 29, r13x["sum29_hybrid"], basis="X")
    assert s13["mean_logicals_per_failed_block"] == 13.0

    # 3. Risk-difference CI for surgery vs isolated bulk (R=13 Z: 2/50k vs 0/50k)
    rd = risk_difference_ci(2, 50_000, 0, 50_000)
    assert math.isclose(rd["risk_diff"], 4e-5, rel_tol=1e-9)
    assert rd["ci95_newcombe"][0] < 0.0 < rd["ci95_newcombe"][1]
    assert rd["fisher_p_two_sided"] > 0.4

    # 4. Lab 13A explicit check: d5/Z_Wd/spec == 1 (must NOT be swept into 0-failure claims!)
    d13a = json.loads((ROOT / "data" / "lab13a_window_theorem.json").read_text(encoding="utf-8"))
    assert d13a["d5"]["Z_Wd"]["spec"] == 1
    assert d13a["d5"]["X_W3"]["spec"] == 0
    assert d13a["d7"]["X_W3"]["spec"] == 0
    assert d13a["d9"]["X_W3"]["spec"] == 0

    # 5. Complete 12-cell paired same-shot within-basis sliding-window matrix check
    paired_p = ROOT / "data" / "lab13a_paired_window_matrix.json"
    assert paired_p.exists()
    dp = json.loads(paired_p.read_text(encoding="utf-8"))["configs"]
    assert set(dp.keys()) == {"d5_Z", "d5_X", "d7_Z", "d7_X", "d9_Z", "d9_X"}
    for cfg in dp.values():
        mc = cfg["paired_mcnemar_W3_vs_Wd"]
        assert mc["both_ok"] + mc["only_W3_fail_b"] + mc["only_Wd_fail_c"] + mc["both_fail"] == cfg["shots"]
        assert mc["only_W3_fail_b"] + mc["both_fail"] == cfg["windows"]["W3"]["primary_fail"]
        assert mc["only_Wd_fail_c"] + mc["both_fail"] == cfg["windows"]["Wd"]["primary_fail"]


def test_physical_fault_witness_reinjection(k186):
    """Verify deterministic physical Pauli fault reinjection on noiseless copies of representative circuits."""
    # 1. K186 Depth-14 Z0 Gauging (R_surg=3)
    spec = extract_gauging_graph_spec(k186, use_redundant_triangles=True)
    bl, ml, ly = build_compressed_gauging_schedule(k186, spec)
    c_g = build_3phase_gauging_circuit(k186, spec, bl, ml, ly, basis="Z", R_pre=2, R_surg=3, R_post=2, p=1e-3)
    e_g = c_g.search_for_undetectable_logical_errors(
        dont_explore_detection_event_sets_with_size_above=2,
        dont_explore_edges_with_degree_above=4,
        dont_explore_edges_increasing_symptom_degree=True,
        canonicalize_circuit_errors=True,
    )
    v_g = validate_witness_on_circuit(c_g, e_g)
    assert v_g["valid_logical_witness"] and v_g["physical_reinjection_verified"]
    assert v_g["weight_physical_faults"] == 3 and v_g["flipped_observables"] == [0]

    # 2. Magic Bridge d=5 Z & X
    bspec = build_surface_k186_bridge_spec(k186, d_surf=5, use_redundant_k_tris=True)
    unm, mrg, lym = build_compressed_surface_k186_schedule(k186, bspec)
    for b in ("Z", "X"):
        c_b = build_3phase_magic_bridge_circuit(k186, bspec, unm, mrg, lym, basis=b, R_pre=2, R_surg=5, R_post=2, p=1e-3)
        e_b = c_b.search_for_undetectable_logical_errors(
            dont_explore_detection_event_sets_with_size_above=2,
            dont_explore_edges_with_degree_above=4,
            dont_explore_edges_increasing_symptom_degree=True,
            canonicalize_circuit_errors=True,
        )
        v_b = validate_witness_on_circuit(c_b, e_b)
        assert v_b["valid_logical_witness"] and v_b["physical_reinjection_verified"]
        assert v_b["weight_physical_faults"] == 5 and v_b["flipped_observables"] == [0]

    # 3. Planar 2-Patch Surface Code d=5 Z (exact graphlike)
    c_s, _ = build_surface_2patch_surgery_si1000(5, basis="Z", R_pre=2, R_surg=5, R_post=2, p=1e-3)
    e_s = c_s.shortest_graphlike_error(ignore_ungraphlike_errors=False, canonicalize_circuit_errors=True)
    v_s = validate_witness_on_circuit(c_s, e_s)
    assert v_s["valid_logical_witness"] and v_s["physical_reinjection_verified"]
    assert v_s["weight_physical_faults"] == 5 and v_s["flipped_observables"] == [0]


def test_sheared_aod_and_shuttling():
    aod = verify_sheared_6x6_zero_ghosts(n_random_subsets=100, subset_size=9)
    assert aod["sheared_max_ghost_hits"] == 0 and aod["square_mean_ghost_hits"] > 5.0
    shut = compute_neutral_atom_shuttling_budget()
    assert shut["K186_Depth14_Surgery"]["p_T2_round"] < 1.0e-3
    assert shut["K378_Depth14_Gauging"]["p_T2_round"] < 1.0e-3
