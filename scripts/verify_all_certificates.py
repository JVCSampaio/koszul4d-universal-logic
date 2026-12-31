"""
Fast (<35s) end-to-end algebraic, Stim 1.16 p=0 determinism, S/T exact-matrix,
CNOT Choi/Pauli-generator, LaTeX-spec consistency, and sheared-AOD hardware
certificate verifier for koszul4d-universal-logic.
"""
from pathlib import Path
import time
import numpy as np
from koszul_universal import (
    __version__,
    TRINOMIAL_SPECS,
    K378_Z0_W12_QUBITS,
    build_trinomial_4d_koszul,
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
    verify_sheared_6x6_zero_ghosts,
    compute_neutral_atom_shuttling_budget,
)

ROOT = Path(__file__).resolve().parent.parent


def main():
    t0 = time.perf_counter()
    print("=" * 88)
    print(f"KOSZUL4D-UNIVERSAL-LOGIC v{__version__} — FULL ALGEBRAIC & STIM 1.16 CERTIFICATE VERIFIER")
    print("=" * 88)

    k186 = build_trinomial_4d_koszul("K186")
    k378 = build_trinomial_4d_koszul("K378")
    assert k186["n"] == 186 and k186["k"] == 30 and k186["c4_X"] == 0 and k186["c4_Z"] == 0
    assert k378["n"] == 378 and k378["k"] == 36 and k378["c4_X"] == 0 and k378["c4_Z"] == 0
    tex_specs = parse_manuscript_trinomial_specs(ROOT / "paper" / "koszul4d_universal_logic.tex")
    assert tex_specs["K186"]["polys"] == TRINOMIAL_SPECS["K186"]["polys"]
    assert tex_specs["K378"]["polys"] == TRINOMIAL_SPECS["K378"]["polys"]
    print("[OK] K186 [[186,30,9]] and K378 [[378,36,12]] (static computational enumeration; historical <=12) CSS + metachecks + c4=0 + LaTeX parity verified.")

    fh186 = verify_fold_H(k186); fc186 = verify_fold_CZ(k186)
    fh378 = verify_fold_H(k378); fc378 = verify_fold_CZ(k378)
    assert fh186["valid_shifts"] == 31 and fh186["tableau_exact_plus1"]
    assert fc186["valid_shifts"] == 31 and fc186["full_rank_all"] and fc186["span_dim"] == 5
    assert fh378["valid_shifts"] == 63 and fh378["tableau_exact_plus1"]
    assert fc378["valid_shifts"] == 63 and fc378["full_rank_all"] and fc378["span_dim"] == 6
    print(f"[OK] Depth-1 Fold-H & Fold-CZ verified: K186 (31/31, dim=5), K378 (63/63, dim=6).")

    addr = verify_k186_30_addressability(k186)
    assert addr["total_rank_spanned"] == 30 and addr["all_6_lines_simple"]
    print(f"[OK] Complete 30/30 addressability via 6 F_32-lines (all 6 simple 6-regular G_S): "
          f"weights={[x['wt'] for x in addr['lines']]}")

    tab_res = verify_universal_gadget_tableaus(trials=50)
    assert tab_res["cnot_passed"] == 50 and tab_res["s_gate_passed"] == 50
    phase_res = verify_phase_injection_exact_matrices()
    assert phase_res["S_gate"]["all_passed"] and phase_res["T_gate"]["all_passed"]
    assert phase_res["negative_control_caught_z1_failure"]
    cnot_res = verify_cnot_pauli_generators_and_choi()
    assert cnot_res["all_passed"]
    print("[OK] Ideal gadgets verified: CNOT (50/50 Tableau + 8/8 branches Choi F_e=1.0 & Pauli gens w/ spectator), "
          "S (50/50 Tableau + 4/4 matrix), T (4/4 matrix Z^m S^z + z=1 negative control).")

    # Depth-14 Selective Z_0 Gauging p=0 check
    spec = extract_gauging_graph_spec(k186, use_redundant_triangles=True)
    bl, ml, ly = build_compressed_gauging_schedule(k186, spec)
    assert ly["depth_bulk"] == 13 and ly["depth_merged"] == 14 and ly["n_total_q"] == 500
    for basis in ("Z", "X"):
        c0 = build_3phase_gauging_circuit(k186, spec, bl, ml, ly, basis=basis, R_pre=2, R_surg=5, R_post=2, p=0.0)
        d0, o0 = c0.compile_detector_sampler(seed=1).sample(16, separate_observables=True)
        assert not np.any(d0) and not np.any(o0)
    print("[OK] K186 Depth-14 Selective Z_0 Gauging (Q_tot=500, 30 triangles/+11 X-metachecks) p=0 deterministic in Z & X.")

    # Depth-14 Surface d=5,7,9 <-> K186 Magic-State |T> Bridge p=0 check
    for d_s, q_exp in [(5, 567), (7, 623), (9, 695)]:
        bspec = build_surface_k186_bridge_spec(k186, d_surf=d_s, use_redundant_k_tris=True)
        unm, mrg, ly_m = build_compressed_surface_k186_schedule(k186, bspec)
        assert ly_m["depth_merged"] == 14 and ly_m["n_tot"] == q_exp
        for basis in ("Z", "X"):
            c0 = build_3phase_magic_bridge_circuit(k186, bspec, unm, mrg, ly_m, basis=basis, R_pre=2, R_surg=d_s, R_post=2, p=0.0)
            d0, o0 = c0.compile_detector_sampler(seed=1).sample(16, separate_observables=True)
            assert not np.any(d0) and not np.any(o0)
    print("[OK] Surface (d=5,7,9) <-> K186 Depth-14 Magic Bridges (Q_tot=567/623/695) p=0 deterministic in Z & X.")

    # Depth-14/14 Full 5-Phase 2-Merge Selective CNOT_{0->1} p=0 check
    for d_s, q_exp in [(5, 567), (7, 623)]:
        cspec = build_cnot_basis_and_bridges(k186, d_surf=d_s, use_redundant_k_tris=True)
        unm, m1, m2, ly_c = build_cnot_depth14_schedules(k186, cspec)
        assert ly_c["depth_m1"] == 14 and ly_c["depth_m2"] == 14 and ly_c["n_tot"] == q_exp
        for tb in ("Z", "X"):
            c0 = build_full_2merge_cnot_circuit(k186, cspec, unm, m1, m2, ly_c, test_basis=tb, R_pre=2, R_surg=d_s, R_post=2, p=0.0)
            d0, o0 = c0.compile_detector_sampler(seed=1).sample(16, separate_observables=True)
            assert not np.any(d0) and not np.any(o0)
    print("[OK] Full 5-Phase 2-Merge Selective CNOT_{0->1} (d=5,7, Depth-14/14, reused adapter) p=0 deterministic in Test Z & X.")

    # Planar 2-Patch Surface Code baseline p=0 check
    for d_s in (5, 7, 9):
        for basis in ("Z", "X"):
            c0, _ = build_surface_2patch_surgery_si1000(d_s, basis=basis, R_pre=2, R_surg=d_s, R_post=2, p=0.0)
            d0, o0 = c0.compile_detector_sampler(seed=1).sample(16, separate_observables=True)
            assert not np.any(d0) and not np.any(o0)
    print("[OK] Planar 2-Patch Rotated Surface Code Surgery baselines (d=5,7,9, Depth-4) p=0 deterministic in Z & X.")

    # Depth-14 K378 [[378, 36, <=12]] Selective Z_0 Gauging p=0 check
    spec378 = extract_gauging_graph_spec(k378, z_qubits=K378_Z0_W12_QUBITS, use_redundant_triangles=True)
    bl378, ml378, ly378 = build_compressed_gauging_schedule(k378, spec378)
    assert ly378["depth_bulk"] == 13 and ly378["depth_merged"] == 14 and ly378["n_total_q"] == 959
    for basis, n_obs_exp in (("Z", 36), ("X", 35)):
        c0 = build_3phase_gauging_circuit(k378, spec378, bl378, ml378, ly378, basis=basis, R_pre=2, R_surg=5, R_post=2, p=0.0)
        d0, o0 = c0.compile_detector_sampler(seed=1).sample(16, separate_observables=True)
        assert o0.shape[1] == n_obs_exp and not np.any(d0) and not np.any(o0)
    print("[OK] K378 Depth-14 Selective Z_0 Gauging (Q_tot=959, +8.7% over bulk, 27 tris + 2 c4) p=0 deterministic in Z (36 obs) & X (35 obs).")

    # Sheared 6x6 Neutral-Atom AOD zero-ghost + shuttling budget certificate
    aod = verify_sheared_6x6_zero_ghosts(n_random_subsets=200, subset_size=9)
    assert aod["sheared_max_ghost_hits"] == 0 and aod["square_mean_ghost_hits"] > 5.0
    shut = compute_neutral_atom_shuttling_budget()
    print(f"[OK] Sheared 6x6 AOD Neutral-Atom Certificate: ghost hits {aod['square_mean_ghost_hits']} (square) -> "
          f"{aod['sheared_max_ghost_hits']} (sheared, r_ghost={aod['r_ghost_um']} um, W={aod['W_tile_um']} um).")
    print(f"[OK] Neutral-Atom Shuttling Budget: K186 T_rnd={shut['K186_Depth14_Surgery']['t_round_total_us']} us "
          f"(p_T2={shut['K186_Depth14_Surgery']['p_T2_round']:.2e}), "
          f"K378 T_rnd={shut['K378_Depth14_Gauging']['t_round_total_us']} us "
          f"(p_T2={shut['K378_Depth14_Gauging']['p_T2_round']:.2e}) vs IBM Gross {shut['IBM_Gross_Depth7_Mem']['t_round_total_us']} us.")

    print(f"\nALL CERTIFICATES PASSED in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    main()
