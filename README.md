# `koszul4d-universal-logic`

[![CI](https://github.com/JVCSampaio/koszul4d-universal-logic/actions/workflows/ci.yml/badge.svg)](https://github.com/JVCSampaio/koszul4d-universal-logic/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25738183.svg)](https://doi.org/10.5281/zenodo.25738183)

**Universal Addressable Fault-Tolerant Logic on 4D Single-Shot Trinomial Koszul qLDPC Codes (`K186-Trinomial [[186, 30, 9*]]` & `K378 [[378, 36, <=12]]`)**

*(Naming note: `K186-Trinomial` (`[[186, 30, 9*]]`) is the rate-optimal trinomial code from `koszul4d-trinomial`, distinct from the earlier $k=6$ binomial code `K186-Binomial` (`[[186, 6, d_T ∈ [7, 11]]]`) in `koszul4d-singleshot-escape`.)*

This repository provides the self-contained algebraic constructors, `Depth-14` circuit compilers, exact `Stim 1.16` verification suite, neutral-atom sheared-AOD hardware audits, audited Monte Carlo datasets (`SI1000-1x`), publication figures, and camera-ready `revtex4-2` LaTeX manuscript for universal addressable fault-tolerant logic on high-rate 4D single-shot Koszul qLDPC codes.

> **Architectural Scope & Honest Boundaries**
> - **Bulk memory & transversal gates:** `K186 [[186, 30, 9*]]` (`434` memory qubits = `14.47` phys/logical) and `K378 [[378, 36, <=12]]` (`882` memory qubits) possess bilateral 4D metachecks ($M_X, M_Z$) supporting short-window (`W = 3`) bulk single-shot streaming (`0 / 870,000` spectator failures in `Lab 13A`) and exact **Depth-1 Shifted Hodge `Fold-H` and `Fold-CZ`** (`15`/`18` parallel logical pairs).
> - **Selective single-qubit & 2-merge logic:** Individual selective Pauli gauging, `Surface <-> K186` magic-state $|T\rangle$ injection, and 5-phase 2-merge selective $\mathrm{CNOT}_{0\to 1}$ require $R_{\mathrm{surg}} = O(d)$ surgery rounds ($d_{\mathrm{time}} = R_{\mathrm{surg}}$ exact) to protect the individual logical measurement outcome; they are **not** single-shot measurements.
> - **Primary hardware target:** Reconfigurable neutral-atom arrays, trapped ions, or modular non-local architectures (weight-9/10 checks). Parametrized superconducting cycle times ($t_{\mathrm{cyc}} = 0.80 + 0.04\,D\;\mu\text{s}$) are included solely as a non-local timing reference; $|T\rangle$ cultivation/distillation cost is excluded equally across all baselines.

---

## Key Verified Results (`SI1000-1x`, $p = 10^{-3}$)

### 1. Algebraic & Compiler Certificates (`scripts/verify_all_certificates.py`)
| Certificate | Verified Metric |
| :--- | :--- |
| **4D Trinomial Koszul Codes** | `K186 [[186, 30, 9*]]` ($L=31$, $c_4=0/0$, $w_S=9$, `434` mem q) and `K378 [[378, 36, <=12]]` ($L=63$, $c_4=0/0$, `882` mem q, `+36` gauge data q = `9.5%`, $d_{\mathrm{BPOSD}} = 12/12$) |
| **Depth-1 Shifted Hodge `Fold-H` & `Fold-CZ`** | `31/31` valid shifts on `K186` (rank 5) & `63/63` on `K378` (rank 6); `stim.Tableau` `+1` exact; `15` / `18` simultaneous logical `CZ` pairs in Depth-1 |
| **Complete 30/30 Addressability (`K186`)** | 6 $\mathbb{F}_{32}$-lines of weights **`{9, 10, 10, 10, 11, 11}`**; **6/6 (100%)** produce simple 6-regular Williamson–Yoder gauging graphs (`ov = {2: 3w}`, `27–33` edge qubits, $w_X = 10$, $w_{\mathrm{vert}} = 7$) |
| **Internal Adapter X-Metachecks (`Z_0` wt-9)** | Cheeger expansion $h = 3.000$, `30` adapter triangles spanning rank `19` (**`+11` internal X-metachecks**), preserving $d' = 10/9$ |
| **Universal `Depth-14` Compression (`+1` tick)** | Selective $Z_0$ gauging on **`K186`** (`Q_tot=500`) and **`K378`** (`Q_tot=959`, `+8.7%` over 882 bulk, `h=2.000`, `27` tris + `2` wt-4 cycles), `Surface d=5,7,9 <-> K186` magic bridges (`Q_tot=567/623/695`), and 5-phase 2-merge $\mathrm{CNOT}_{0\to 1}$ (`Q_tot=567/623`, reused adapter) all compile to **Depth-14** (`+1` CX tick over Depth-13 bulk), 100% deterministic at $p=0$ in Z & X, preserving exact $d_{\mathrm{circ}} = 5, 7, 9$ |
| **Neutral-Atom Sheared $6\times 6$ AOD & Shuttling** | Orthogonal sheared lattice $(x,y)=(6u-v,\, u+6v)\;\mu\text{m}$ eliminates collateral AOD ghost-spot hits on arbitrary 9-qubit $Z_0$-weight selection: **`14.2` (square mean) $\to$ `0` (sheared max)** (and `10.84 -> 0` across sizes `4–10` in `lab16a`) at $r_{\mathrm{ghost}} = 1.4142\;\mu\text{m}$, $W = 35.0\;\mu\text{m}$. Conservative AOD transport budget: `K186` $T_{\mathrm{rnd}}=1.68\;\text{ms}$ ($p_{T_2}=5.59\times 10^{-4}$), `K378` $2.08\;\text{ms}$ vs. `IBM Gross` $1.10\;\text{ms}$ (`1.53×` round time, `2.0×` loss exposure mitigated by erasure) |

### 2. High-Statistics Circuit-Level Benchmarks (`SI1000-1x`, $p = 10^{-3}$)

All primary curves use a **Hybrid decoder** (`99.8%+` AVX2 8-lane Relay-BP `Simd8` + `< 0.2%` open `ldpc.BpLsdDecoder` fallback on non-converged shots), cross-checked against standalone open `ldpc.BpLsdDecoder`. Pure `0%` OSD `Simd8` is explicitly reported alongside Hybrid to document its `d = 9` convergence floor (`45/50k` Z vs `9/50k` Hybrid; `27/50k` X vs `3/50k` Hybrid).

| Protocol (`SI1000-1x`, $p=10^{-3}$) | $Q_{\mathrm{tot}}$ (30-log eq.) | Depth | Shots | Primary Logical Error (Hybrid, 95% Wilson CI) | LSD Fallback | Spectators / Bulk Control |
| :--- | :---: | :---: | :---: | :--- | :---: | :--- |
| **`Surface d=7 <-> K186` (`ZZ` / `XX`)** | 623 | 14 | 50,000 | `1.30e-3` `[1.02, 1.66]e-3` / `5.40e-4` `[3.71, 7.86]e-4` | 0.082% / 0.030% | 29-spec: `3/50k` Z, `3/50k` X (vs isolated bulk `p = 0.25, 1.00`) |
| **`Surface d=9 <-> K186` (`ZZ` / `XX`)** | **695** | **14** | **50,000** | **`1.80e-4`** `[0.95, 3.42]e-4` / **`6.00e-5`** `[2.04, 17.6]e-5` | 0.194% / 0.104% | 29-spec: `2/50k` Z, `2/50k` X (vs isolated bulk `p = 0.50, 1.00`) |
| **Planar 2-Patch `Surface d=9` (`ZZ` / `XX`)** | 4,996 bare (`7.19×`)<br>*(6,030 w/ +25% routing: `8.68×`)* | 4 | 20,000 | `0/20k` (`< 1.92e-4`) / `3.50e-4` `[1.70, 7.22]e-4` | 0.18% / 0.23% | `K186` **`5.83×` lower `XX_xfer`** ($p_{\mathrm{Fisher}} = 0.0079$); `ZZ_meas` is `9/50k` vs `0/20k` ($p_{\mathrm{Fisher}} = 0.0682$, no bilateral superiority claimed) |
| **Full 5-Phase `CNOT_{0->1}` (`d=5 -> d=7`)** | 567 $\to$ 623 | 14 / 14 | 10,000 | $Z_1\!\to\!Z_0Z_1$: `8.30e-3` $\to$ **`1.50e-3`** (`5.53×`)<br>$X_0\!\to\!X_0X_1$: `8.20e-3` $\to$ **`1.40e-3`** (`5.86×`) | $\le$ 0.97% / 1.53% | `Z0->Z0 = 0/10k`, `X1->X1 = 0/10k`; **28-spec: `0/560,000`** (`d=7`) |
| **Isolated `K186` Bulk Control (`R=11, 13`)** | 434 | 13 | 50,000 | 29-log Z: `0/50k` (`R=11,13`); X: `2/50k` (`R=11,13`) | 0.000% | **No statistically significant excess spectator error detected** ($p_{\mathrm{Fisher}} \in [0.25, 1.00]$) |
| **`IBM Gross [[144,12,12]]` Memory (`R=12`)** | 720 (2.5 blks) | 7 | 50,000 | `0/50k` Z (`< 7.68e-5`) / `0/50k` X (`< 7.68e-5`) | 0.000% / 0.002% | 2D BB (`d=12`, no metachecks / no single-shot) |
| **`IBM Gross` Selective $Z_0$ Gauging (`R_s=12`)** | 813 (2.5 blks) | 7 / 10 | 10,000 | `0/10k` Z (`< 3.84e-4`); 11-spec: `0/10k` Z & X | 0.010% / 0.000% | $h = 0.667$ (`4.5×` lower than `K186`), `2` triangles (`0` X-meta) |
| **`K378 [[378,36,<=12]]` $Z_0$ Gauging (`R_s=5,7,9`)** | 799 (`959` for 36 log) | **14** | 10,000/pt (60k tot) | `4.70e-3` $\to$ `8.00e-4` $\to$ **`1.00e-4`** (`47×` drop, `d_circ=5,7,9`) | $\le$ 0.020% | **35-spec: `0 / 60,000` blks (`0 / 2,100,000` log)**; $h = 2.000$ |

### 3. Asymmetric Sliding-Window Law (`data/lab13a_window_theorem.json`) & Erasure Tolerance (`data/lab16b2_erasure_threshold.json`)
- **Sliding-Window Asymmetry:** Under `W = 3` sliding-window decoding, all 29 4D bulk spectators remain at **`0 / 870,000`** logical failures, while the 2D Surface Code bus develops a timelike floor (`2.30e-3` at $d=9$). Expanding the surgery window to $W = d + 1$ (`W = 10` at $d=9$) restores exponential suppression (`6.00e-4` Z Hybrid, single-thread CPU $p_{99} = 226.6\;\text{ms}$, motivating dedicated FPGA/ASIC decoding for real-time sub-ms latency).
- **Neutral-Atom Heralded Erasure — Bulk & Active Surgery (`data/lab16b2_erasure_threshold.json` & `data/lab15_k378_and_bridge_erasure.json`):**
  - *Bulk `K186` (`SD6`, `R = 3`, `3,000` shots/pt):* Pure Pauli (`0%`) incurs `132 / 3,000` (`4.40e-2`) at `p = 0.003`, whereas `90%`–`98%` erasure drops failures to **`0 / 3,000` (`< 1.28e-3`)** at `p = 0.003, 0.005`, and **`1 / 3,000` (`90%`) / `0 / 3,000` (`98%`)** at `p = 0.008` (`>3.3×` above the `2.4e-3` AOD transport-loss rate).
  - *Active `Depth-14` `Surface d=7 <-> K186` Magic Bridge (`SI1000-1x`, `Q_tot = 623`):* At `p = 0.002` (`3,000` sh/pt), `90%` erasure cuts `ZZ_meas` **`46×`** (`46/3k -> 1/3k`) and `XX_xfer` to `0/3k` (`29/3k -> 0/3k`); `98%` achieves **`0 / 3,000`** in both bases. At `p = 0.003` (`3×` nominal), `90%` cuts `ZZ_meas` **`115×`** (`385/3k -> 2/1.8k`) and `XX_xfer` to `0/1.8k` (`383/3k -> 0/1.8k`), and `98%` achieves **`0 / 1,800`** in both bases — with **`0 / 556,800` spectator failures (`0 / 19,200` blocks)** across all heralded-erasure surgery runs!

---

## Repository Structure

```text
koszul4d-universal-logic/
├── koszul_universal/
│   ├── __init__.py          # Public API exports
│   ├── algebra.py           # K186/K378 complexes, Fold-H/Fold-CZ, 6 F32-lines, gauging & CNOT graphs, IBM Gross
│   ├── schedules.py         # Bulk Depth-13 & compressed Depth-14 merged CX schedulers
│   ├── circuits.py          # Stim 1.16 SI1000-1x circuits (Gauging, Surface<->K186, 5-phase CNOT, 2-Patch Surf)
│   └── hardware_aod.py      # Sheared LxL AOD lattice neutral-atom ghost-spot auditor
├── scripts/
│   ├── verify_all_certificates.py  # End-to-end algebraic, Tableau, Depth-14 p=0, and AOD verifier (~31s)
│   └── generate_paper_figures.py   # Reproduces all 3 publication-grade 300-DPI figures from data/*.json
├── tests/
│   └── test_universal_suite.py     # 12 pytest unit & integration tests (0 warnings)
├── data/                    # Audited raw JSON datasets (Labs 12F, 13A, 13B, 13C, 14, 15, 16A, 16B2)
├── paper/
│   ├── koszul4d_universal_logic.tex       # Camera-ready revtex4-2 LaTeX manuscript (inline bibliography)
│   ├── fig1_magic_bridge_iso_error.png    # 300-DPI Figure 1
│   ├── fig2_cnot_and_window_theorem.png   # 300-DPI Figure 2
│   └── fig3_iso_error_volume_and_aod.png  # 300-DPI Figure 3
└── .github/workflows/ci.yml # Automated pytest + certificate verification on Python 3.11 & 3.12
```

---

## Quickstart & Reproducibility

**Transparent separation of verification layers:**
- **Live independent verification (~22s):** `pytest` and `scripts/verify_all_certificates.py` recompute from scratch the `K186-Trinomial`/`K378` CSS & metacheck algebra, `c4=0`, Depth-1 `Fold-H`/`Fold-CZ`, `30/30` simple-graph addressability, `stim.Tableau` universal gadgets, noiseless ($p=0$) determinism of every Depth-14 Stim circuit, and the sheared $6\times 6$ AOD ghost-spot audit.
- **Stored Monte Carlo datasets (`data/*.json`):** High-statistics `50,000`-shot `SI1000-1x` circuit-level benchmarks, `60,000`-shot `K378` gauging sweeps, sliding-window sweeps, and `3,000`–`19,200`-shot erasure runs are archived as raw JSON datasets consumed by `scripts/generate_paper_figures.py`.

```bash
pip install -e ".[dev]"

# 1. Run full unit & circuit determinism test suite (12 tests, ~31s)
python -m pytest -W error -v

# 2. Run complete algebraic, Stim Tableau, Depth-14 p=0, and sheared-AOD certificate verifier (~31s)
python scripts/verify_all_certificates.py

# 3. Regenerate all 3 publication figures from audited JSON datasets
python scripts/generate_paper_figures.py
```

---

## Citation

If you use this codebase, circuits, or datasets, please cite [`CITATION.cff`](CITATION.cff) or the accompanying preprint `paper/koszul4d_universal_logic.tex`.

## License

Licensed under the [Apache License 2.0](LICENSE).
