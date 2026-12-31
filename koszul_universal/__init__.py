"""
koszul_universal: Universal Addressable Fault-Tolerant Logic on 4D Single-Shot Koszul qLDPC Codes.
"""
from ._version import __version__
from .algebra import (
    TRINOMIAL_SPECS,
    MANUSCRIPT_ERRONEOUS_SPECS_NEGATIVE_CONTROLS,
    K186_Z0_W9_QUBITS,
    K378_Z0_W12_QUBITS,
    K186_SIX_F32_LINE_REPS,
    build_trinomial_4d_koszul_from_spec,
    build_trinomial_4d_koszul,
    parse_manuscript_trinomial_specs,
    build_hodge_involution_J,
    verify_fold_H,
    verify_fold_CZ,
    verify_k186_30_addressability,
    extract_gauging_graph_spec,
    build_rotated_surface_with_schedule,
    build_surface_k186_bridge_spec,
    build_cnot_basis_and_bridges,
    build_ibm_gross_144_12_12,
)
from .schedules import (
    DEPTH13_UNIVERSAL_SCHEDULE,
    build_depth13_cx_layers,
    build_compressed_gauging_schedule,
    build_compressed_surface_k186_schedule,
    build_cnot_depth14_schedules,
)
from .circuits import (
    noise_params_for_model,
    build_3phase_gauging_circuit,
    build_3phase_magic_bridge_circuit,
    build_full_2merge_cnot_circuit,
    build_surface_2patch_surgery_si1000,
    verify_universal_gadget_tableaus,
    verify_phase_injection_exact_matrices,
    verify_cnot_pauli_generators_and_choi,
    validate_witness_on_circuit,
)
from .hardware_aod import (
    build_orthogonal_sheared_lattice,
    verify_sheared_6x6_zero_ghosts,
    compute_neutral_atom_shuttling_budget,
)
from .stats import (
    exact_zero_upper_bound,
    wilson_ci,
    clopper_pearson_ci,
    risk_difference_ci,
    summarize_spectator_record,
)
