"""
Audit script for Section 1 (Campaign Provenance) & Section 2.2 (Circuit-Level Distance Bounds).
Verifies structural DEM dimensions against archived Lab JSONs, validates physical-fault witnesses
BOTH via DEM-term XOR AND via deterministic physical Pauli fault reinjection on a noiseless copy
of the original Stim circuit, records full 64-character SHA-256 circuit digests, logs all expected
search exceptions explicitly (no bare except/pass), and separates proven upper bounds from open
lower bounds.
"""
from __future__ import annotations
import hashlib, json, pathlib, sys
import numpy as np
import stim

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from koszul_universal import (
    K378_Z0_W12_QUBITS,
    build_trinomial_4d_koszul,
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
    validate_witness_on_circuit,
)


def inspect_case(proto: str, basis: str, obs_desc: str, d_patch: int | None, rounds_tup: tuple, c: stim.Circuit) -> dict:
    c_flat = c.flattened()
    sha_full = hashlib.sha256(str(c_flat).encode("utf-8")).hexdigest()
    dem = c_flat.detector_error_model(decompose_errors=False)
    wit_info = None
    search_method = "none"
    search_notes: list[str] = []

    # 1. Exact graphlike shortest error (exact for strictly graphlike DEMs such as 2-patch Surface Code)
    try:
        g_errs = c_flat.shortest_graphlike_error(ignore_ungraphlike_errors=False, canonicalize_circuit_errors=True)
        v = validate_witness_on_circuit(c_flat, g_errs)
        if not v["valid_logical_witness"]:
            raise RuntimeError(f"Graphlike witness failed physical reinjection verification on {proto} {basis}: {v}")
        wit_info = v
        search_method = "shortest_graphlike_error_exact_graphlike"
    except ValueError as exc:
        # Expected for hypergraph 4D circuits (error mechanisms touching >2 detectors)
        search_notes.append(f"shortest_graphlike_error ValueError: {exc}")

    # 2. Fast heuristic undetectable logical error search (upper bound only!)
    if wit_info is None:
        search_params = [(2, 4), (3, 4)] if proto != "K378_Gauging" or basis == "Z" else [(2, 4)]
        for max_sz, max_deg in search_params:
            try:
                errs = c_flat.search_for_undetectable_logical_errors(
                    dont_explore_detection_event_sets_with_size_above=max_sz,
                    dont_explore_edges_with_degree_above=max_deg,
                    dont_explore_edges_increasing_symptom_degree=True,
                    canonicalize_circuit_errors=True,
                )
                v = validate_witness_on_circuit(c_flat, errs)
                if not v["valid_logical_witness"]:
                    raise RuntimeError(
                        f"Heuristic witness failed physical reinjection verification on {proto} {basis}: {v}"
                    )
                if wit_info is None or v["weight_physical_faults"] < wit_info["weight_physical_faults"]:
                    wit_info = v
                    search_method = f"stim_heuristic(max_sz={max_sz},max_deg={max_deg})"
            except ValueError as exc:
                # Expected when heuristic cutoff does not reach a logical error (e.g. X-gauging spectators)
                search_notes.append(f"stim_heuristic(max_sz={max_sz},max_deg={max_deg}) ValueError: {exc}")

    w_ub = wit_info["weight_physical_faults"] if wit_info else None
    fl_obs = wit_info["flipped_observables"] if wit_info else []
    phys_ok = bool(wit_info["physical_reinjection_verified"]) if wit_info else False
    lb_status = (
        "graphlike_exact_lower_bound (DEM has only <=2-detector error mechanisms)"
        if search_method == "shortest_graphlike_error_exact_graphlike"
        else "open (heuristic upper bound only; exact circuit-level SAT/MILP lower bound not proven)"
    )
    print(
        f"  {proto:13s} {basis:5s} d_patch={str(d_patch):4s} R={rounds_tup} sha={sha_full[:12]} "
        f"dets={dem.num_detectors:4d} errs={dem.num_errors:6d} obs={dem.num_observables:2d} | "
        f"d_circ_ub={str(w_ub):4s} phys_reinj={str(phys_ok):5s} flipped_obs={fl_obs[:4]} [{search_method}]",
        flush=True,
    )
    return {
        "protocol": proto,
        "basis": basis,
        "observable_set": obs_desc,
        "d_patch": d_patch,
        "rounds_pre_surg_post": list(rounds_tup),
        "noise_model": "SI1000-1x",
        "p_ref": 1e-3,
        "circuit_sha256": sha_full,
        "circuit_sha256_12": sha_full[:12],
        "n_detectors": int(dem.num_detectors),
        "n_dem_errors": int(dem.num_errors),
        "n_observables": int(dem.num_observables),
        "d_circ_upper_bound": w_ub,
        "witness_verified_on_circuit": bool(wit_info["valid_logical_witness"]) if wit_info else False,
        "physical_reinjection_verified": phys_ok,
        "witness_flipped_observables": fl_obs,
        "search_method": search_method,
        "search_notes": search_notes,
        "d_circ_lower_bound_status": lb_status,
    }


def main():
    d12 = json.loads((ROOT / "data" / "lab12f_gauging_showdown.json").read_text(encoding="utf-8"))
    d15 = json.loads((ROOT / "data" / "lab15_k378_and_bridge_erasure.json").read_text(encoding="utf-8"))
    k186 = build_trinomial_4d_koszul("K186")
    k378 = build_trinomial_4d_koszul("K378")

    spec186 = extract_gauging_graph_spec(k186, use_redundant_triangles=True)
    bl186, ml186, ly186 = build_compressed_gauging_schedule(k186, spec186)
    spec378 = extract_gauging_graph_spec(k378, z_qubits=K378_Z0_W12_QUBITS, use_redundant_triangles=True)
    bl378, ml378, ly378 = build_compressed_gauging_schedule(k378, spec378)

    print("=== 1. STRUCTURAL DEM CONSISTENCY CHECK: Lab 12F & Lab 15 vs Implemented TRINOMIAL_SPECS ===", flush=True)
    prov_rows = []
    dcirc_rows = []

    for rs in [1, 3, 5, 7, 9]:
        for b in ["Z", "X"]:
            c = build_3phase_gauging_circuit(k186, spec186, bl186, ml186, ly186, basis=b, R_pre=2, R_surg=rs, R_post=2, p=1e-3)
            dem = c.detector_error_model(decompose_errors=False)
            rec = d12["k186_gauging"][f"30Tri_Meta_Rs{rs}_p0.001"][b]
            ok = (dem.num_detectors == rec["n_det"] and dem.num_errors == rec["n_err"])
            prov_rows.append({"item": f"K186_Gauging_Rs{rs}_{b}", "built_det": dem.num_detectors, "json_det": rec["n_det"],
                              "built_err": dem.num_errors, "json_err": rec["n_err"], "exact_match": ok})
            print(f"  [PROV] K186 Rs={rs} {b}: built=({dem.num_detectors},{dem.num_errors}) vs json=({rec['n_det']},{rec['n_err']}) EXACT={ok}", flush=True)
            dcirc_rows.append(inspect_case("K186_Gauging", b, "Z0+29spec" if b == "Z" else "29spec", None, (2, rs, 2), c))

    for rs in [5, 7, 9]:
        for b in ["Z", "X"]:
            c = build_3phase_gauging_circuit(k378, spec378, bl378, ml378, ly378, basis=b, R_pre=2, R_surg=rs, R_post=2, p=1e-3)
            dem = c.detector_error_model(decompose_errors=False)
            rec = d15["k378_depth14_gauging_si1000"][f"Rs{rs}"][b]
            ok = (dem.num_detectors == rec["n_det"] and dem.num_errors == rec["n_err"])
            prov_rows.append({"item": f"K378_Gauging_Rs{rs}_{b}", "built_det": dem.num_detectors, "json_det": rec["n_det"],
                              "built_err": dem.num_errors, "json_err": rec["n_err"], "exact_match": ok})
            print(f"  [PROV] K378 Rs={rs} {b}: built=({dem.num_detectors},{dem.num_errors}) vs json=({rec['n_det']},{rec['n_err']}) EXACT={ok}", flush=True)
            dcirc_rows.append(inspect_case("K378_Gauging", b, "Z0+35spec" if b == "Z" else "35spec", None, (2, rs, 2), c))

    for d_s in [5, 7, 9]:
        bspec = build_surface_k186_bridge_spec(k186, d_surf=d_s, use_redundant_k_tris=True)
        unm, mrg, lym = build_compressed_surface_k186_schedule(k186, bspec)
        key = f"Surf_d{d_s}_Rs{d_s}_p0.001"
        for b in ["Z", "X"]:
            c = build_3phase_magic_bridge_circuit(k186, bspec, unm, mrg, lym, basis=b, R_pre=2, R_surg=d_s, R_post=2, p=1e-3)
            dem = c.detector_error_model(decompose_errors=False)
            if key in d12.get("surface_k186_magic", {}):
                rec = d12["surface_k186_magic"][key][b]
                ok = (dem.num_detectors == rec["n_det"] and dem.num_errors == rec["n_err"])
                prov_rows.append({"item": f"MagicBridge_d{d_s}_{b}", "built_det": dem.num_detectors, "json_det": rec["n_det"],
                                  "built_err": dem.num_errors, "json_err": rec["n_err"], "exact_match": ok})
                print(f"  [PROV] Bridge d={d_s} {b}: built=({dem.num_detectors},{dem.num_errors}) vs json=({rec['n_det']},{rec['n_err']}) EXACT={ok}", flush=True)
            dcirc_rows.append(inspect_case("MagicBridge", b, "ZZ_meas+29spec" if b == "Z" else "XX_xfer+29spec", d_s, (2, d_s, 2), c))

    for d_s in [5, 7]:
        cspec = build_cnot_basis_and_bridges(k186, d_surf=d_s, use_redundant_k_tris=True)
        unm, m1, m2, lyc = build_cnot_depth14_schedules(k186, cspec)
        for tb in ["Z", "X"]:
            c = build_full_2merge_cnot_circuit(k186, cspec, unm, m1, m2, lyc, test_basis=tb, R_pre=2, R_surg=d_s, R_post=2, p=1e-3)
            dcirc_rows.append(inspect_case("CNOT_2Merge", f"Test{tb}", "Z1->Z0Z1+Z0+28spec" if tb == "Z" else "X0->X0X1+X1+28spec", d_s, (2, d_s, 2), c))

    for d_s in [5, 7, 9]:
        for b in ["Z", "X"]:
            c, _ = build_surface_2patch_surgery_si1000(d_s, basis=b, R_pre=2, R_surg=d_s, R_post=2, p=1e-3)
            dcirc_rows.append(inspect_case("Surf_2Patch", b, "ZZ_meas" if b == "Z" else "XX_xfer", d_s, (2, d_s, 2), c))

    n_phys_ok = sum(1 for r in dcirc_rows if r["physical_reinjection_verified"])
    out = {
        "provenance_note": "Structural DEM dimension consistency (n_det, n_err); original Lab 12F/15 JSONs did not archive circuit hashes.",
        "provenance_lab12f_lab15_vs_code": prov_rows,
        "physical_reinjection_summary": {
            "total_circuits": len(dcirc_rows),
            "witnesses_physically_reinjected_and_verified": n_phys_ok,
            "circuits_without_heuristic_witness": len(dcirc_rows) - n_phys_ok,
        },
        "circuit_distance_audit": dcirc_rows,
    }
    out_p = ROOT / "data" / "audit_provenance_and_circuit_distances.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\nSaved {out_p} ({len(prov_rows)} structural DEM checks, {n_phys_ok}/{len(dcirc_rows)} physical-reinjection witnesses verified)!", flush=True)


if __name__ == "__main__":
    main()
