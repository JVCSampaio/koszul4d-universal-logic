# `koszul4d-universal-logic` (`v0.2.1`)

[![CI](https://github.com/JVCSampaio/koszul4d-universal-logic/actions/workflows/ci.yml/badge.svg)](https://github.com/JVCSampaio/koszul4d-universal-logic/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25738183.svg)](https://doi.org/10.5281/zenodo.25738183)

**Addressable Fault-Tolerant Logic on 4D Single-Shot Trinomial Koszul qLDPC Codes (`K186-Trinomial [[186, 30, 9]]` & `K378 [[378, 36, 12]]`)**

*(Naming note: `K186-Trinomial` (`[[186, 30, 9]]`) is the rate-optimal trinomial code from `koszul4d-trinomial`, distinct from the earlier $k=6$ binomial code `K186-Binomial` (`[[186, 6, d_T ∈ [7, 11]]]`) in `koszul4d-singleshot-escape`. Static data distances $d_X = d_Z = 9$ and $12$ are computationally certified by exhaustive enumeration in `scripts/auditoria_koszul.py`; prior releases reported $d \le 12$ for `K378`.)*

This repository provides the self-contained algebraic constructors, `Depth-14` per-round circuit compilers, exact `Stim 1.16` verification suite, standalone static-distance enumerator (`scripts/auditoria_koszul.py`), ideal `S`/`T` complex-matrix & `CNOT` Choi verifiers, neutral-atom sheared-AOD hardware audits, audited Monte Carlo datasets (`SI1000-1x`), publication figures, and `revtex4-2` LaTeX manuscript for addressable fault-tolerant logic on high-rate 4D single-shot Koszul qLDPC codes.

> **Architectural Scope & Honest Boundaries**
> - **Code convention (`koszul_universal/algebra.py`):** $H_Z = \partial_2$, $H_X = \partial_3^T$, $M_Z = \partial_1$, $M_X = \partial_4^T$; sectors `[(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]`; circulants $M_{u,(u+e)\bmod L}=1$. Exact trinomial shifts: `K186` ($L=31$): `(1,18),(2,5),(4,10),(8,20)`; `K378` ($L=63$): `(3,13),(6,26),(12,52),(24,41)`. Pre-errata manuscript typos are preserved as negative controls in CI; `data/audit_provenance_and_circuit_distances.json` verifies 22/22 structural `(n_det, n_err)` matches between archived Lab 12F/15 DEMs and `TRINOMIAL_SPECS` (original JSONs did not store circuit/DEM hashes; SHA-256 circuit hashes are recorded in all new audit datasets).
> - **Static distance vs. circuit distance (`d_circ`):** Static data distances are `d = 9` (`K186`) and `d = 12` (`K378`) via computational enumeration. For hypergraph 4D `Depth-14` surgery circuits, validated physical-fault witnesses establish **upper bounds** `d_circ <= R_surg` (`5, 7, 9` for Magic Bridge Z/X and Z-gauging; `5, 7` for `CNOT_{0->1}`); circuit-level **lower bounds remain open** pending SAT/MILP certification (no claim of exact equality or zero hook degradation). Planar 2-patch Surface Code baselines have exact graphlike `d_circ = 5, 7, 9`.
> - **Scope of universality & gates:** Depth-1 `Fold-H`/`Fold-CZ` act globally; `30/30` rank addressability is proven algebraically in the $Z$-basis; `CNOT_{0->1}` is compiled and simulated for logical pair `(0 -> 1)` (ideal 8-branch Pauli-generator & Choi $F_e=1$ verified including spectator). Ideal complex-matrix tests separate Clifford $S$ ($Z^{m\oplus z}$) from non-Clifford $T$ ($Z^m S^z$, with negative control confirming $Z^{m\oplus z}$ fails on $T$ when $z=1$). Circuit-level noisy simulations evaluate the Pauli $ZZ_{\mathrm{meas}}/XX_{\mathrm{xfer}}$ bridge transfer channel; external $|T\rangle$ cultivation/distillation and noisy conditional $S^z$ execution remain future work.
> - **Primary hardware target:** Reconfigurable neutral-atom arrays, trapped ions, or modular non-local architectures (weight-9/10 checks). Parametrized superconducting cycle times ($t_{\mathrm{cyc}} = 0.80 + 0.04\,D\;\mu\text{s}$) are included solely as a non-local timing reference; $|T\rangle$ cultivation/distillation cost is excluded equally across all baselines.

---

## Key Verified Results (`SI1000-1x`, $p = 10^{-3}$)

### 1. Algebraic, Static-Distance & Compiler Certificates (`scripts/verify_all_certificates.py`, `scripts/auditoria_koszul.py`)
| Certificate | Verified Metric |
| :--- | :--- |
| **4D Trinomial Koszul Codes** | `K186 [[186, 30, 9]]` ($L=31$, `[(1,18),(2,5),(4,10),(8,20)]`, $c_4=0/0$, $w_S=9$, `434` mem q) and `K378 [[378, 36, 12]]` ($L=63$, `[(3,13),(6,26),(12,52),(24,41)]`, $c_4=0/0$, `882` mem q, `+36` gauge data q = `9.5%`). Static distances certified by `scripts/auditoria_koszul.py` (`default`, `--reverse`, `--all-roots`; prior drafts reported $d \le 12$ for `K378`). |
| **Depth-1 Shifted Hodge `Fold-H` & `Fold-CZ`** | `31/31` valid shifts on `K186` (rank 5) & `63/63` on `K378` (rank 6); `stim.Tableau` `+1` exact; `15` / `18` simultaneous logical `CZ` pairs in Depth-1 |
| **Complete 30/30 $Z$-Addressability (`K186`)** | 6 $\mathbb{F}_{32}$-lines of weights **`{9, 10, 10, 10, 11, 11}`**; **6/6 (100%)** produce simple 6-regular Williamson–Yoder gauging graphs (`ov = {2: 3w}`, `27–33` edge qubits, $w_X = 10$, $w_{\mathrm{vert}} = 7$) |
| **Internal Adapter X-Metachecks (`Z_0` wt-9)** | Cheeger expansion $h = 3.000$, `30` adapter triangles spanning rank `19` (**`+11` internal X-metachecks**) |
| **`Depth-14` Per-Round Compression (`+1` tick)** | Selective $Z_0$ gauging on **`K186`** (`Q_tot=500`) and **`K378`** (`Q_tot=959`, `+8.7%` over 882 bulk, `h=2.000`, `27` tris + `2` wt-4 cycles), `Surface d=5,7,9 <-> K186` Pauli bridges (`Q_tot=567/623/695`), and 5-phase 2-merge $\mathrm{CNOT}_{0\to 1}$ (`Q_tot=567/623`, reused adapter) compile to **Depth-14 per QEC round** ($p=0$ deterministic in Z & X; validated upper bounds $d_{\mathrm{circ}} \le R_{\mathrm{surg}}$, lower bounds open; see `data/audit_provenance_and_circuit_distances.json`) |
| **Ideal Gate Gadgets (`S`, `T`, `CNOT`)** | `S` ($\theta=\pi/2$, $Z^{m\oplus z}$): `50/50` Tableau + `4/4` complex-matrix branches; `T` ($\theta=\pi/4$, $Z^m S^z$): `4/4` exact complex-matrix branches + negative control (`Z^{m XOR z}` fails on $z=1$); `CNOT`: `8/8` branches Choi $F_e=1.000000$ & all 6 Pauli generators including spectator |
| **Neutral-Atom Sheared $6\times 6$ AOD & Shuttling** | Orthogonal sheared lattice $(x,y)=(6u-v,\, u+6v)\;\mu\text{m}$ eliminates collateral AOD ghost-spot hits on arbitrary 9-qubit $Z_0$-weight selection: **`14.2` (square mean) $\to$ `0` (sheared max)** (and `10.84 -> 0` across sizes `4–10` in `lab16a`) at $r_{\mathrm{ghost}} = 1.4142\;\mu\text{m}$, $W = 35.0\;\mu\text{m}$. Conservative AOD transport budget: `K186` $T_{\mathrm{rnd}}=1.68\;\text{ms}$ ($p_{T_2}=5.59\times 10^{-4}$), `K378` $2.08\;\text{ms}$ vs. `IBM Gross` $1.10\;\text{ms}$ |

### 2. High-Statistics Circuit-Level Benchmarks (`SI1000-1x`, $p = 10^{-3}$)

All primary curves use a **Hybrid decoder** (`99.8%+` AVX2 8-lane Relay-BP `Simd8` + `< 0.2%` open `ldpc.BpLsdDecoder` fallback on non-converged shots; note `Simd8` is a local research binary not bundled in this repo, so standalone open `ldpc.BpLsdDecoder` cross-checks are reported alongside). Non-zero error bars are two-sided 95% Wilson CIs; zero-failure observations report exact one-sided 95% binomial upper bounds $1 - 0.05^{1/N}$. Spectator counts report **independent failed blocks per shot** first alongside clustered individual logical sums.

| Protocol (`SI1000-1x`, $p=10^{-3}$) | $Q_{\mathrm{tot}}$ (30-log eq.) | Depth/rd | Shots | Primary Logical Error (Hybrid; 95% Wilson CI or 1-sided 95% UB) | LSD FB | Spectators (Failed Blocks / Shots) & Controls |
| :--- | :---: | :---: | :---: | :--- | :---: | :--- |
| **`Surface d=7 <-> K186` (`ZZ` / `XX`)** | 623 | 14 | 50,000 | `1.30e-3` `[1.02, 1.66]e-3` / `5.40e-4` `[3.71, 7.86]e-4` | 0.082% / 0.030% | 29-spec blks: `3/50k` Z ($\Delta=+6.0\text{e-}5$, `[-2.6,+17.6]e-5`, `p=0.25`), `3/50k` X ($\Delta=+2.0\text{e-}5$, `p=1.00`) |
| **`Surface d=9 <-> K186` (`ZZ` / `XX`)** | **695** | **14** | **50,000** | **`1.80e-4`** `[0.95, 3.42]e-4` / **`6.00e-5`** `[2.04, 17.6]e-5` | 0.194% / 0.104% | 29-spec blks: `2/50k` Z ($\Delta=+4.0\text{e-}5$, `p=0.50`), `2/50k` X (22 clustered log; $\Delta=0.0$, `p=1.00`) |
| **Planar 2-Patch `Surface d=9` (`ZZ` / `XX`)** | 4,996 bare (`7.19×`)<br>*(6,030 w/ +25% routing: `8.68×`)* | 4 | 20,000 | `0/20k` (1-sided UB `1.50e-4`) / `3.50e-4` `[1.70, 7.22]e-4` | 0.18% / 0.23% | `K186` **`5.83×` lower `XX_xfer`** ($p_{\mathrm{Fisher}} = 0.0079$); `ZZ_meas` is `9/50k` vs `0/20k` ($p_{\mathrm{Fisher}} = 0.0682$, no bilateral superiority claimed) |
| **5-Phase `CNOT_{0->1}` (`d=5 -> d=7`)** | 567 $\to$ 623 | 14 / 14 | 10,000 | $Z_1\!\to\!Z_0Z_1$: `8.30e-3` $\to$ **`1.50e-3`** (`5.53×`)<br>$X_0\!\to\!X_0X_1$: `8.20e-3` $\to$ **`1.40e-3`** (`5.86×`) | $\le$ 0.97% / 1.53% | `d=7`: `Z0->Z0 = 0/10k`, `X1->X1 = 0/10k`; 28-spec blks: `0/10k` Z & `0/10k` X (1-sided UB `3.00e-4`/basis); `d=5`: `1/10k` Z, `0/10k` X |
| **Isolated `K186` Bulk Control (`R=11, 13`)** | 434 | 13 | 50,000 | 29-log blks: `0/50k` Z (UB `5.99e-5`); `2/50k` X (`R=11`: 21 log; `R=13`: 26 of 29 [27 of 30] log) | 0.000% | **No detectable excess spectator block error under tested conditions** ($p_{\mathrm{Fisher}} \in [0.25, 1.00]$) |
| **`IBM Gross [[144,12,12]]` Memory (`R=12`)** | 720 (2.5 blks) | 7 | 50,000 | `0/50k` Z / `0/50k` X (1-sided UB `5.99e-5`/basis) | 0.000% / 0.002% | 2D BB (`d=12`, no metachecks / no single-shot) |
| **`IBM Gross` Selective $Z_0$ Gauging (`R_s=12`)** | 813 (2.5 blks) | 7 / 10 | 10,000 | `0/10k` Z (1-sided UB `3.00e-4`); 11-spec blks: `0/10k` Z & X | 0.010% / 0.000% | $h = 0.667$ (`4.5×` lower than `K186`), `2` triangles (`0` X-meta) |
| **`K378 [[378,36,12]]` $Z_0$ Gauging (`R_s=5,7,9`)** | 799 (`959` for 36 log) | **14** | 10,000/cfg (60k tot) | `4.70e-3` $\to$ `8.00e-4` $\to$ **`1.00e-4`** (`47×` drop, `d_circ<=5,7,9`) | $\le$ 0.020% | 35-spec blks: `0/10k` per cfg (UB `3.00e-4`/cfg; `0/60k` blks pooled, `0` log); $h = 2.000$ |

### 3. Empirical Sliding-Window Analysis (`Lab 13A` + Paired 12-Cell Audit) & Erasure Tolerance
- **Sliding-Window Analysis (`data/lab13a_window_theorem.json` & `data/lab13a_paired_window_matrix.json`):** In the original `Lab 13A` (`10,000` shots/point, Hybrid decoder), `X` at `W=3` recorded `40, 33, 23 / 10k` primary errors and `0/10k` failed spectator blocks per config (`0/30k` pooled, 1-sided 95% UB `9.99e-5`), whereas `Z` at `W=d+1` recorded `62, 10, 6 / 10k` primary errors (`1/10k` failed spectator block at `d=5, W=6`; `0/10k` at `d=7, 9`). Because `Lab 13A` varied basis and window jointly, `scripts/run_lab13a_paired_window_matrix.py` executes the complete 12-cell **paired same-shot within-basis** comparison (`1,000` paired shots/cfg, public `ldpc.BpLsdDecoder`):
  - *Within `Z` (`ZZ_meas`, timelike parity measurement):* `W=3` yields `14, 17, 22 / 1,000` (`d=5,7,9`) vs. `W=d+1` at `8, 0, 1 / 1,000` on the **exact same shots** (McNemar `p = 0.238, 1.53e-5, 5.72e-6`; spectators `0/1,000` failed blocks in all 6 `Z` cells).
  - *Within `X` (`XX_xfer`, spacelike transfer observable):* Under open `ldpc.BpLsdDecoder`, `W=3` (`2, 0, 2 / 1,000`) and `W=d+1` (`2, 1, 0 / 1,000`) show no statistically significant window difference (`p = 1.00, 1.00, 0.50`; spectators `1/1,000` at `d=5`, `0/1,000` at `d=7,9`), showing that the strong `W=3` floor is specific to the timelike `Z` measurement under open `BpLsd` (whereas the earlier `X_W3` plateau was decoder-specific to Hybrid `Simd8`). All window results are reported as empirical finite-size observations; formally testing a basis$\times$window interaction term requires larger campaigns.
- **Neutral-Atom Heralded Erasure — Bulk & Active Surgery (`data/lab16b2_erasure_threshold.json` & `data/lab15_k378_and_bridge_erasure.json`):**
  - *Bulk `K186` (`SD6`, `R = 3`, `3,000` shots/pt):* Pure Pauli (`0%`) incurs `132 / 3,000` (`4.40e-2`) at `p = 0.003`, whereas `90%`–`98%` erasure drops failures to **`0 / 3,000` (1-sided 95% UB `9.98e-4`)** at `p = 0.003, 0.005`, and **`1 / 3,000` (`90%`) / `0 / 3,000` (`98%`)** at `p = 0.008`.
  - *Active `Depth-14` `Surface d=7 <-> K186` Bridge (`SI1000-1x`, `Q_tot = 623`):* At `p = 0.002` (`3,000` sh/pt), `90%` erasure cuts `ZZ_meas` **`46×`** (`46/3k -> 1/3k`) and `XX_xfer` to `0/3k` (`29/3k -> 0/3k`); `98%` achieves **`0 / 3,000`** in both bases. At `p = 0.003` (`1,800` sh/pt), `90%` cuts `ZZ_meas` **`115×`** (`385/3k -> 2/1.8k`) and `XX_xfer` to `0/1.8k` (`383/3k -> 0/1.8k`), and `98%` achieves **`0 / 1,800`** (1-sided UB `1.66e-3`) in both bases — with **`0` failed spectator blocks** across all 8 heralded-erasure active-surgery configs (`0/3k` at `p=0.002`, `0/1.8k` at `p=0.003`; `0/19,200` blocks pooled, `0` individual logical errors).

---

## Repository Structure

```text
koszul4d-universal-logic/
├── koszul_universal/
│   ├── _version.py          # Single source of truth for package version (0.2.1)
│   ├── __init__.py          # Public API exports
│   ├── algebra.py           # K186/K378 complexes, LaTeX spec parser, negative controls, Fold-H/CZ, 6 F32-lines, IBM Gross
│   ├── schedules.py         # Bulk Depth-13 & compressed Depth-14 merged CX schedulers
│   ├── circuits.py          # Stim 1.16 SI1000-1x circuits + exact S/T matrix & CNOT Choi verifiers
│   ├── stats.py             # Block-level vs clustered spectator statistics, 1-sided exact UBs, risk-difference CIs
│   └── hardware_aod.py      # Sheared LxL AOD lattice neutral-atom ghost-spot auditor
├── scripts/
│   ├── auditoria_koszul.py                  # Standalone zero-dependency static distance enumerator (K186=9, K378=12)
│   ├── audit_provenance_and_dcirc.py        # Campaign provenance (22/22 DEMs) & circuit-distance witness auditor
│   ├── run_lab13a_paired_window_matrix.py   # Complete 12-cell paired same-shot within-basis sliding-window runner (open BpLsd)
│   ├── verify_all_certificates.py           # End-to-end algebraic, S/T/CNOT, LaTeX, Depth-14 p=0, and AOD verifier
│   └── generate_paper_figures.py            # Reproduces all 3 publication-grade 300-DPI figures from data/*.json
├── tests/
│   └── test_universal_suite.py              # Expanded pytest suite (warnings as errors)
├── data/                    # Audited raw JSON datasets, static-distance logs, provenance & paired window audit
├── paper/
│   ├── koszul4d_universal_logic.tex         # Reconciled revtex4-2 LaTeX manuscript (requires pdflatex to rebuild PDF)
│   ├── fig1_magic_bridge_iso_error.png      # 300-DPI Figure 1
│   ├── fig2_cnot_and_window_theorem.png     # 300-DPI Figure 2
│   └── fig3_iso_error_volume_and_aod.png    # 300-DPI Figure 3
└── .github/workflows/ci.yml # Automated pip check + pytest -W error + certificates + auditoria_koszul on Python 3.11 & 3.12
```

---

## Quickstart & Reproducibility

**Dependency pin:** `pyproject.toml` pins `ldpc>=2.0,<3.0` (validated with `ldpc 2.4.1` and `stim 1.16.0`), because `ldpc 3.0.0` changed `BpOsdDecoder`/`BpLsdDecoder` constructor keywords (`error_channel`, `max_iter`, `bp_method`).

**Transparent separation of verification layers:**
- **Live independent verification (~35s):** `pytest -W error -v`, `scripts/verify_all_certificates.py`, and `scripts/auditoria_koszul.py` recompute from scratch the `K186`/`K378` algebra, LaTeX-vs-code exponent consistency + negative controls, exact static distances (`9` and `12`), Depth-1 `Fold-H`/`Fold-CZ`, `30/30` simple-graph addressability, exact complex-matrix `S`/`T` & `CNOT` Choi/Pauli-generator checks, noiseless ($p=0$) determinism of every Depth-14 Stim circuit, spectator statistical invariants, and sheared $6\times 6$ AOD ghost-spot clearance.
- **Stored Monte Carlo datasets (`data/*.json`):** High-statistics `50,000`-shot `SI1000-1x` circuit-level benchmarks, `60,000`-shot `K378` gauging sweeps, original sliding-window sweeps (`Lab 13A`), paired 12-cell open-`BpLsd` window audit (`lab13a_paired_window_matrix.json`), and `3,000`–`19,200`-shot erasure runs are archived as raw JSON datasets consumed by `scripts/generate_paper_figures.py` (regenerating figures tests rendering/derived metrics, not Monte Carlo re-execution).

```bash
python -m pip install -e ".[dev]"
python -m pip check

# 1. Run full unit, LaTeX-parity, S/T/CNOT, stats & circuit determinism test suite
python -m pytest -W error -v

# 2. Run complete algebraic, Stim Tableau/matrix, Depth-14 p=0, and sheared-AOD verifier
python scripts/verify_all_certificates.py

# 3. Run standalone zero-dependency static distance enumerator (add --reverse or --all-roots)
python scripts/auditoria_koszul.py

# 4. Regenerate all 3 publication figures from audited JSON datasets
python scripts/generate_paper_figures.py
```

---

## Citation

If you use this codebase, circuits, or datasets, please cite [`CITATION.cff`](CITATION.cff) or the accompanying preprint `paper/koszul4d_universal_logic.tex`.

## License

Licensed under the [Apache License 2.0](LICENSE).
