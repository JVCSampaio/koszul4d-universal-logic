"""Pytest verification suite for koszul4d-universal-logic v0.1.0."""
import numpy as np
import pytest

from koszul_universal import (
    K186_Z0_W9_QUBITS,
    K378_Z0_W12_QUBITS,
    build_trinomial_4d_koszul,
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
    verify_sheared_6x6_zero_ghosts,
    compute_neutral_atom_shuttling_budget,
)


@pytest.fixture(scope="module")
def k186():
    return build_trinomial_4d_koszul("K186")


@pytest.fixture(scope="module")
def k378():
    return build_trinomial_4d_koszul("K378")


def test_trinomial_codes_c4_free(k186, k378):
    assert (k186["n"], k186["k"], k186["w_X"], k186["w_Z"], k186["c4_X"], k186["c4_Z"]) == (186, 30, 9, 9, 0, 0)
    assert (k378["n"], k378["k"], k378["w_X"], k378["w_Z"], k378["c4_X"], k378["c4_Z"]) == (378, 36, 9, 9, 0, 0)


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


def test_universal_tableaus_and_sheared_aod():
    res = verify_universal_gadget_tableaus(trials=50)
    assert res["cnot_passed"] == 50 and res["phase_passed"] == 50
    aod = verify_sheared_6x6_zero_ghosts(n_random_subsets=100, subset_size=9)
    assert aod["sheared_max_ghost_hits"] == 0 and aod["square_mean_ghost_hits"] > 5.0
    shut = compute_neutral_atom_shuttling_budget()
    assert shut["K186_Depth14_Surgery"]["p_T2_round"] < 1.0e-3
    assert shut["K378_Depth14_Gauging"]["p_T2_round"] < 1.0e-3
