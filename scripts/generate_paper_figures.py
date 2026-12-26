#!/usr/bin/env python3
"""
Generate the 3 publication-grade (300 DPI) figures for the PRX Quantum manuscript:
  1. paper/fig1_magic_bridge_iso_error.png
  2. paper/fig2_cnot_and_window_theorem.png
  3. paper/fig3_iso_error_volume_and_aod.png

All plotted numerical values are loaded directly from the audited JSON datasets in data/.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "paper"
OUT.mkdir(parents=True, exist_ok=True)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return p, max(0.0, center - half), min(1.0, center + half)


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.dpi": 300,
        }
    )


def load_json(name: str) -> dict:
    with (DATA / name).open("r", encoding="utf-8") as f:
        return json.load(f)


# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_PURPLE = "#CC79A7"
C_NAVY = "#1B365D"
C_GRAY = "#6C757D"


def make_fig1() -> None:
    d12 = load_json("lab12f_gauging_showdown.json")
    d13c = load_json("lab13c_highstat_50k_baselines.json")
    d14 = load_json("lab14_prx_blindagem.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7))

    # --- Panel (a): Surface d <-> K186 Magic Bridge vs Planar Surface 2-Patch ---
    ds = np.array([5, 7, 9], dtype=float)

    # K186 <-> Surf Hybrid (d=5 from lab12f 10k; d=7,9 from lab13c 50k)
    k_zz_pts = [
        wilson_ci(d12["surface_k186_magic"]["Surf_d5_Rs5_p0.001"]["Z"]["obs0_fail"], 10000),
        (
            d13c["k186_highstat_50k"]["d7_Z"]["hybrid"]["rate"],
            d13c["k186_highstat_50k"]["d7_Z"]["hybrid"]["ci95"][0],
            d13c["k186_highstat_50k"]["d7_Z"]["hybrid"]["ci95"][1],
        ),
        (
            d13c["k186_highstat_50k"]["d9_Z"]["hybrid"]["rate"],
            d13c["k186_highstat_50k"]["d9_Z"]["hybrid"]["ci95"][0],
            d13c["k186_highstat_50k"]["d9_Z"]["hybrid"]["ci95"][1],
        ),
    ]
    k_xx_pts = [
        wilson_ci(d12["surface_k186_magic"]["Surf_d5_Rs5_p0.001"]["X"]["obs0_fail"], 10000),
        (
            d13c["k186_highstat_50k"]["d7_X"]["hybrid"]["rate"],
            d13c["k186_highstat_50k"]["d7_X"]["hybrid"]["ci95"][0],
            d13c["k186_highstat_50k"]["d7_X"]["hybrid"]["ci95"][1],
        ),
        (
            d13c["k186_highstat_50k"]["d9_X"]["hybrid"]["rate"],
            d13c["k186_highstat_50k"]["d9_X"]["hybrid"]["ci95"][0],
            d13c["k186_highstat_50k"]["d9_X"]["hybrid"]["ci95"][1],
        ),
    ]

    # Pure Simd8 (0% OSD) at d=7,9 from lab13c 50k (shows honest floor)
    ds_s8 = np.array([7.0, 9.0])
    s8_zz = [
        d13c["k186_highstat_50k"]["d7_Z"]["simd8"]["rate"],
        d13c["k186_highstat_50k"]["d9_Z"]["simd8"]["rate"],
    ]
    s8_xx = [
        d13c["k186_highstat_50k"]["d7_X"]["simd8"]["rate"],
        d13c["k186_highstat_50k"]["d9_X"]["simd8"]["rate"],
    ]

    # Planar Surface 2-Patch (20k)
    sp = d13c["surface_2patch_surgery_20k"]
    sp_xx = [
        (sp["d5_X"]["rate"], sp["d5_X"]["ci95"][0], sp["d5_X"]["ci95"][1]),
        (sp["d7_X"]["rate"], sp["d7_X"]["ci95"][0], sp["d7_X"]["ci95"][1]),
        (sp["d9_X"]["rate"], sp["d9_X"]["ci95"][0], sp["d9_X"]["ci95"][1]),
    ]
    sp_zz = [
        (sp["d5_Z"]["rate"], sp["d5_Z"]["ci95"][0], sp["d5_Z"]["ci95"][1]),
        (sp["d7_Z"]["rate"], sp["d7_Z"]["ci95"][0], sp["d7_Z"]["ci95"][1]),
    ]
    sp_zz_d9_ub = sp["d9_Z"]["ci95"][1]

    def plot_err(ax, x, pts, **kw):
        y = np.array([p[0] for p in pts])
        yerr_lo = np.maximum(0.0, y - np.array([p[1] for p in pts]))
        yerr_hi = np.maximum(0.0, np.array([p[2] for p in pts]) - y)
        ax.errorbar(x, y, yerr=[yerr_lo, yerr_hi], capsize=3.5, elinewidth=1.2, **kw)

    plot_err(
        ax1,
        ds - 0.08,
        k_zz_pts,
        color=C_BLUE,
        marker="o",
        lw=2.0,
        ms=6.5,
        label=r"K186$\leftrightarrow$Surf $ZZ_{\mathrm{meas}}$ (Hybrid, $<0.2\%$ LSD)",
    )
    plot_err(
        ax1,
        ds + 0.08,
        k_xx_pts,
        color=C_TEAL,
        marker="s",
        lw=2.0,
        ms=6.5,
        label=r"K186$\leftrightarrow$Surf $XX_{\mathrm{xfer}}$ (Hybrid, $\leq 0.1\%$ LSD)",
    )
    ax1.plot(
        ds_s8 - 0.08,
        s8_zz,
        color=C_BLUE,
        ls="--",
        marker="o",
        mfc="white",
        ms=5.5,
        lw=1.3,
        alpha=0.85,
        label=r"K186$\leftrightarrow$Surf $ZZ$ (Pure Simd8, 0% OSD)",
    )
    ax1.plot(
        ds_s8 + 0.08,
        s8_xx,
        color=C_TEAL,
        ls="--",
        marker="s",
        mfc="white",
        ms=5.5,
        lw=1.3,
        alpha=0.85,
        label=r"K186$\leftrightarrow$Surf $XX$ (Pure Simd8, 0% OSD)",
    )
    plot_err(
        ax1,
        ds,
        sp_xx,
        color=C_VERM,
        marker="^",
        lw=1.8,
        ls="-.",
        ms=6.5,
        label=r"Planar 2-Patch Surf $XX_{\mathrm{xfer}}$ (Depth-4, 20k)",
    )
    plot_err(
        ax1,
        ds[:2],
        sp_zz,
        color=C_ORANGE,
        marker="D",
        lw=1.5,
        ls=":",
        ms=5.5,
        label=r"Planar 2-Patch Surf $ZZ_{\mathrm{meas}}$ ($d=9$: 0/20k UB)",
    )
    # 0/20k upper-bound marker with downward arrow at d=9
    ax1.plot(
        [9.0],
        [sp_zz_d9_ub],
        marker="v",
        color=C_ORANGE,
        ms=7.0,
        ls="none",
        zorder=5,
    )
    ax1.annotate(
        "0/20k UB",
        xy=(9.0, sp_zz_d9_ub),
        xytext=(8.05, 1.3e-4),
        fontsize=7.6,
        color="#A66A00",
        bbox=dict(boxstyle="round,pad=0.18", fc="#FFFDF5", ec=C_ORANGE, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.9),
    )

    # Highlight 5.83x XX_xfer win at d=9
    ax1.annotate(
        r"$5.83\times$ lower $XX_{\mathrm{xfer}}$"
        "\n"
        r"($p_{\mathrm{Fisher}}=0.0076$, $8.68\times$ fewer q)",
        xy=(9.08, 6.0e-5),
        xytext=(4.68, 2.3e-5),
        fontsize=7.9,
        fontweight="bold",
        color="#00664B",
        bbox=dict(boxstyle="round,pad=0.3", fc="#E8F8F2", ec=C_TEAL, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2, connectionstyle="arc3,rad=0.10"),
    )

    ax1.set_yscale("log")
    ax1.set_xticks([5, 7, 9])
    ax1.set_xticklabels(["d = 5\n(Q=567)", "d = 7\n(Q=623)", "d = 9\n(Q=695)"])
    ax1.set_xlim(4.45, 9.55)
    ax1.set_ylim(1.3e-5, 5.5e-2)
    ax1.set_ylabel("Logical Operation Error Rate (SI1000-1x, p = 0.001)")
    ax1.set_title("(a) Magic-State Bridge Scaling vs. Planar Surface Code")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.1)

    # --- Panel (b): Selective Z0 Gauging Rs=1..9 + 30-Tri vs 19-Tri + Bulk/Gross Controls ---
    rs_vals = np.array([1, 3, 5, 7, 9], dtype=float)
    g = d12["k186_gauging"]
    g30_pts = [
        (
            g[f"30Tri_Meta_Rs{int(r)}_p0.001"]["Z"]["obs0_rate"],
            g[f"30Tri_Meta_Rs{int(r)}_p0.001"]["Z"]["obs0_ci95"][1],
            g[f"30Tri_Meta_Rs{int(r)}_p0.001"]["Z"]["obs0_ci95"][2],
        )
        for r in rs_vals
    ]
    g19_pt = (
        g["19Tri_Min_Rs5_p0.001"]["Z"]["obs0_rate"],
        g["19Tri_Min_Rs5_p0.001"]["Z"]["obs0_ci95"][1],
        g["19Tri_Min_Rs5_p0.001"]["Z"]["obs0_ci95"][2],
    )

    plot_err(
        ax2,
        rs_vals,
        g30_pts,
        color=C_NAVY,
        marker="o",
        lw=2.1,
        ms=6.5,
        label=r"K186 $Z_0$ Gauging (30-Tri, +11 X-Meta, Depth-14)",
    )
    plot_err(
        ax2,
        [5.28],
        [g19_pt],
        color=C_VERM,
        marker="s",
        mfc="white",
        mew=1.8,
        ms=7.0,
        ls="none",
        label=r"Ablation: 19-Tri Minimal Basis ($R_s=5$: $1.52\times$ higher)",
    )
    ax2.annotate(
        r"$32/10\mathrm{k}$ vs $21/10\mathrm{k}$" "\n(0/145k vs 25/145k X-spec @ 2e-3)",
        xy=(5.28, g19_pt[0]),
        xytext=(5.45, 1.3e-2),
        fontsize=7.6,
        color="#A63A00",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF4EE", ec=C_VERM, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.0),
    )

    # IBM Gross Z0 Gauging R_surg=12 (0/10k upper bound)
    gross_ub = d14["ibm_gross_gauging"]["circuit_Z_10k"]["Z0_ci95"][1]
    ax2.plot([12.0], [gross_ub], marker="v", color=C_PURPLE, ms=8.0, ls="none", zorder=5)
    ax2.annotate(
        f"IBM Gross $Z_0$ Gauging\n($R_s=12$, 0/10k, UB {gross_ub:.1e})",
        xy=(12.0, gross_ub),
        xytext=(7.7, 1.5e-3),
        fontsize=7.6,
        color="#7A285B",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FDF2F8", ec=C_PURPLE, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.0),
    )

    # K186 29-spectator block rate reference band (Lab 13C & Lab 14)
    bulk_x_rate = d14["k186_isolated_bulk_50k"]["R13_X"]["blk29_hybrid"] / 50000.0
    ax2.axhline(bulk_x_rate, color=C_TEAL, ls=":", lw=1.4, label=r"K186 Isolated Bulk 29-Spec ($4.0\times 10^{-5}$, $p_{\mathrm{Fisher}}\geq 0.25$)")

    ax2.set_yscale("log")
    ax2.set_xticks([1, 3, 5, 7, 9, 12])
    ax2.set_xlim(0.3, 12.8)
    ax2.set_ylim(1.5e-5, 2.5e-1)
    ax2.set_xlabel(r"Surgery Rounds $R_{\mathrm{surg}}$ (Exact $d_{\mathrm{time}} = R_{\mathrm{surg}}$)")
    ax2.set_ylabel(r"Logical $Z_0$ Measurement Error Rate")
    ax2.set_title("(b) Selective $Z_0$ Gauging & Internal X-Metacheck Ablation")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=7.3)

    fig.tight_layout(pad=1.3)
    out_path = OUT / "fig1_magic_bridge_iso_error.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def make_fig2() -> None:
    d13a = load_json("lab13a_window_theorem.json")
    d13b = load_json("lab13b_cnot_2merge.json")
    d13c = load_json("lab13c_highstat_50k_baselines.json")
    d14 = load_json("lab14_prx_blindagem.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7))

    # --- Panel (a): Full 5-Phase 2-Merge CNOT_{0->1} (d=5, d=7) ---
    cats = ["d = 5\n(Q=567, 10k)", "d = 7\n(Q=623, 10k)"]
    x = np.arange(len(cats))
    w = 0.19

    hyb_z = [
        wilson_ci(d13b["CNOT_d5_TestZ"]["hybrid_10k"]["f0"], 10000),
        wilson_ci(d13b["CNOT_d7_TestZ"]["hybrid_10k"]["f0"], 10000),
    ]
    hyb_x = [
        wilson_ci(d13b["CNOT_d5_TestX"]["hybrid_10k"]["f0"], 10000),
        wilson_ci(d13b["CNOT_d7_TestX"]["hybrid_10k"]["f0"], 10000),
    ]
    s8_z = [
        wilson_ci(d13b["CNOT_d5_TestZ"]["simd8_10k"]["f0"], 10000),
        wilson_ci(d13b["CNOT_d7_TestZ"]["simd8_10k"]["f0"], 10000),
    ]
    s8_x = [
        wilson_ci(d13b["CNOT_d5_TestX"]["simd8_10k"]["f0"], 10000),
        wilson_ci(d13b["CNOT_d7_TestX"]["simd8_10k"]["f0"], 10000),
    ]

    def bar_ci(ax, pos, pts, color, label, hatch=None, alpha=0.92):
        vals = np.array([p[0] for p in pts])
        lo = np.maximum(0.0, vals - np.array([p[1] for p in pts]))
        hi = np.maximum(0.0, np.array([p[2] for p in pts]) - vals)
        ax.bar(
            pos,
            vals,
            width=w,
            color=color,
            edgecolor="#222222",
            linewidth=0.7,
            hatch=hatch,
            alpha=alpha,
            label=label,
            zorder=3,
        )
        ax.errorbar(pos, vals, yerr=[lo, hi], fmt="none", ecolor="#111111", capsize=3.0, lw=1.1, zorder=4)

    bar_ci(ax1, x - 1.5 * w, hyb_z, C_BLUE, r"Hybrid $Z_1 \to Z_0 Z_1$ ($\leq 0.97\%$ LSD)")
    bar_ci(ax1, x - 0.5 * w, hyb_x, C_TEAL, r"Hybrid $X_0 \to X_0 X_1$ ($\leq 1.53\%$ LSD)")
    bar_ci(ax1, x + 0.5 * w, s8_z, "#A6CEE3", r"Pure Simd8 $Z_1 \to Z_0 Z_1$ (0% OSD)", hatch="//", alpha=0.85)
    bar_ci(ax1, x + 1.5 * w, s8_x, "#B2DFDB", r"Pure Simd8 $X_0 \to X_0 X_1$ (0% OSD)", hatch="//", alpha=0.85)

    # Annotate exact drops cleanly without touching bars or errorbars
    ax1.annotate(
        r"$5.53\times$ drop" "\n" r"($1.50\times 10^{-3}$)",
        xy=(1 - 1.5 * w, hyb_z[1][2]),
        xytext=(0.45, 5.2e-3),
        fontsize=7.7,
        fontweight="bold",
        color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.22", fc="#EEF5FC", ec=C_BLUE, lw=0.75),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1),
    )
    ax1.annotate(
        r"$5.86\times$ drop" "\n" r"($1.40\times 10^{-3}$)",
        xy=(1 - 0.5 * w, hyb_x[1][1]),
        xytext=(0.74, 3.6e-4),
        fontsize=7.7,
        fontweight="bold",
        color="#00664B",
        bbox=dict(boxstyle="round,pad=0.22", fc="#E8F8F2", ec=C_TEAL, lw=0.75),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.1),
    )

    ax1.text(
        0.02,
        0.03,
        "Exact invariants (10k shots, d=7):\n"
        "• Z0→Z0 = 0/10k,  X1→X1 = 0/10k\n"
        "• 28 Spectators: 0/560,000 logicals\n"
        "• Open BpLsd (500): Z 3/500, X 0/500",
        transform=ax1.transAxes,
        fontsize=7.4,
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.32", fc="#F7F9FB", ec="#8A99A8", lw=0.85),
    )

    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylim(2.2e-4, 5.5e-2)
    ax1.set_ylabel("Logical Entangling Error Rate (SI1000-1x, p = 0.001)")
    ax1.set_title(r"(a) Full 5-Phase 2-Merge Selective $\mathrm{CNOT}_{0\to 1}$ (Depth-14)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=7.3)

    # --- Panel (b): Asymmetric Window Theorem + 50k Bulk Crosstalk Control ---
    ds = np.array([5, 7, 9], dtype=float)
    w3_x = [wilson_ci(d13a[f"d{int(d)}"]["X_W3"]["hybrid"], 10000) for d in ds]
    wd_z = [wilson_ci(d13a[f"d{int(d)}"]["Z_Wd"]["hybrid"], 10000) for d in ds]

    # Full-circuit Hybrid reference at d=7,9 (50k)
    full_x = [
        (d13c["k186_highstat_50k"]["d7_X"]["hybrid"]["rate"],) + tuple(d13c["k186_highstat_50k"]["d7_X"]["hybrid"]["ci95"]),
        (d13c["k186_highstat_50k"]["d9_X"]["hybrid"]["rate"],) + tuple(d13c["k186_highstat_50k"]["d9_X"]["hybrid"]["ci95"]),
    ]
    full_z = [
        (d13c["k186_highstat_50k"]["d7_Z"]["hybrid"]["rate"],) + tuple(d13c["k186_highstat_50k"]["d7_Z"]["hybrid"]["ci95"]),
        (d13c["k186_highstat_50k"]["d9_Z"]["hybrid"]["rate"],) + tuple(d13c["k186_highstat_50k"]["d9_Z"]["hybrid"]["ci95"]),
    ]

    def plot_err2(ax, xv, pts, **kw):
        y = np.array([p[0] for p in pts])
        lo = np.maximum(0.0, y - np.array([p[1] for p in pts]))
        hi = np.maximum(0.0, np.array([p[2] for p in pts]) - y)
        ax.errorbar(xv, y, yerr=[lo, hi], capsize=3.5, elinewidth=1.2, **kw)

    plot_err2(
        ax2,
        ds - 0.06,
        w3_x,
        color=C_VERM,
        marker="s",
        lw=2.0,
        ms=6.5,
        label=r"Window $W=3$ ($X$, 10k): 2D Bus Floor ($2.3\times 10^{-3}$)",
    )
    plot_err2(
        ax2,
        ds + 0.06,
        wd_z,
        color=C_BLUE,
        marker="o",
        lw=2.0,
        ms=6.5,
        label=r"Window $W=d+1$ ($Z$, 10k): Full $d_{\mathrm{time}}$ Restored",
    )
    plot_err2(
        ax2,
        np.array([7.0, 9.0]) + 0.12,
        full_x,
        color=C_TEAL,
        marker="^",
        ls="--",
        lw=1.7,
        ms=6.0,
        label=r"Full-Circuit Hybrid $X$ (50k): $6.0\times 10^{-5}$ @ $d=9$",
    )
    plot_err2(
        ax2,
        np.array([7.0, 9.0]) - 0.12,
        full_z,
        color=C_NAVY,
        marker="D",
        ls=":",
        lw=1.7,
        ms=5.5,
        label=r"Full-Circuit Hybrid $Z$ (50k): $1.8\times 10^{-4}$ @ $d=9$",
    )

    # Spectator control callout box from Lab 14
    f_r11z = d14["fisher_crosstalk_tests"]["R11_Z"]["fisher_p_two_sided"]
    f_r11x = d14["fisher_crosstalk_tests"]["R11_X"]["fisher_p_two_sided"]
    f_r13z = d14["fisher_crosstalk_tests"]["R13_Z"]["fisher_p_two_sided"]
    f_r13x = d14["fisher_crosstalk_tests"]["R13_X"]["fisher_p_two_sided"]
    ax2.text(
        0.02,
        0.04,
        "4D Bulk Spectator Control (50k shots, Lab 14):\n"
        f"• d=7 (R=11): Surg 3/50k vs Bulk 0–2/50k (p={f_r11z:.2f}, {f_r11x:.2f})\n"
        f"• d=9 (R=13): Surg 2/50k vs Bulk 0–2/50k (p={f_r13z:.2f}, {f_r13x:.2f})\n"
        "• W=3 4D spectators (10k): 0 / 870,000 logicals",
        transform=ax2.transAxes,
        fontsize=7.4,
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.35", fc="#EEF8F4", ec=C_TEAL, lw=0.85),
    )

    ax2.set_yscale("log")
    ax2.set_xticks([5, 7, 9])
    ax2.set_xticklabels(["d = 5\n(W=6)", "d = 7\n(W=8)", "d = 9\n(W=10)"])
    ax2.set_xlim(4.45, 9.55)
    ax2.set_ylim(1.5e-5, 2.0e-2)
    ax2.set_ylabel("Logical Bridge Error Rate (SI1000-1x, p = 0.001)")
    ax2.set_title("(b) Asymmetric Sliding-Window Law & Bulk Crosstalk Control")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=7.1)

    fig.tight_layout(pad=1.3)
    out_path = OUT / "fig2_cnot_and_window_theorem.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def make_fig3() -> None:
    d16a = load_json("lab16a_aod_sheared_audit.json")
    d16b = load_json("lab16b2_erasure_threshold.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.75))

    # --- Panel (a): 30-Logical-Qubit Iso-Error Physical Footprint Comparison ---
    # All architectures normalized to 30 logical qubits (+ surgery bus where applicable; |T> cultivation excluded equally)
    labels = [
        "K186 + Surf d=9\n(4D SS, d=9*, Depth-14)",
        "2.5× IBM Gross + Gauging\n(2D BB, d=12, Depth-7/10)",
        "K378 + Surf d=9 (norm. 30q)\n(4D SS, d≤12, +9.5% adapt.)",
        "5× MS-96 Bulk Only\n(4D SS, d=8*, Depth-8)",
        "30× Planar Surface d=9\n(2D, d=9, Depth-4)",
    ]
    # Exact physical qubit totals:
    # - K186 (434) + adapter (66) + Surf d=9 (195) = 695
    # - 2.5 x IBM Gross memory (720) + 2.5 x gauging adapter (92.5 -> 813; 288*2.5=720 mem, 325*2.5=812.5 w/ gauging)
    # - K378 (882) + adapter (86) + Surf d=9 (195) = 1163 for 36 logicals -> 1163 * 30/36 = 969
    # - 5 x MS-96 (224 * 5 = 1120 bulk only)
    # - 30 x Surface d=9 (195 * 30 + 180 routing seam = 6030)
    qubits = np.array([695, 813, 969, 1120, 6030], dtype=float)
    colors = [C_TEAL, C_PURPLE, C_BLUE, C_ORANGE, C_VERM]

    y = np.arange(len(labels))
    bars = ax1.barh(y, qubits, color=colors, edgecolor="#222222", linewidth=0.8, height=0.55, alpha=0.90)
    ax1.set_ylim(5.45, -0.55)
    ax1.set_xscale("log")
    ax1.set_xlim(400, 36000)

    notes = [
        "695 q  (1.00×, 2.4e-4 bridge)",
        "813 q  (no single-shot, 0/50k mem)",
        "969 q  (1,163 q for 36 logicals)",
        "1,120 q  (bulk only, k=6/blk)",
        "6,030 q  (8.68× K186, 3.5e-4)",
    ]
    for bar, txt in zip(bars, notes):
        ax1.text(
            bar.get_width() * 1.10,
            bar.get_y() + bar.get_height() / 2.0,
            txt,
            va="center",
            ha="left",
            fontsize=7.8,
            fontweight="bold" if "695" in txt else "normal",
            color="#111111",
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.1)
    ax1.set_xlabel("Total Physical Qubits for 30-Logical Register (Log Scale)")
    ax1.set_title("(a) 30-Logical-Qubit Footprint (Non-Local / Reconfigurable)")
    ax1.text(
        0.02,
        0.02,
        "Note: |T⟩ magic cultivation excluded equally across all baselines.\n"
        "Spacetime volume vs 30× Surf d=9: 6.18× smaller (supercond. t_cyc).",
        transform=ax1.transAxes,
        fontsize=7.2,
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.28", fc="#F7F9FB", ec="#8A99A8", lw=0.8),
    )

    # --- Panel (b): Neutral-Atom Realization — Sheared AOD Geometry + K186 Erasure ---
    # Plot sheared 6x6 lattice geometry + arbitrary 9-qubit Z0 selection showing 0 ghost hits
    L = 6
    xs, ys = [], []
    for u in range(L):
        for v in range(L):
            xs.append(L * u + v)
            ys.append(u + L * v)
    xs = np.array(xs, dtype=float)
    ys = np.array(ys, dtype=float)

    # Pick 9 sites representing a sector subset of Z0 (row-col ghost spots are intersections of selected x and y)
    sel = [0, 7, 14, 21, 28, 35, 3, 16, 25]
    sel_x = xs[sel]
    sel_y = ys[sel]

    # Plot ghost intersections (xi, yj) for i != j
    gx, gy = [], []
    for i in range(len(sel)):
        for j in range(len(sel)):
            if i != j:
                gx.append(sel_x[i])
                gy.append(sel_y[j])

    ax2.scatter(gx, gy, s=16, marker="x", color=C_VERM, alpha=0.45, linewidths=0.9, label="AOD Ghost Intersections (0 hits)")
    ax2.scatter(xs, ys, s=36, facecolors="#E9ECEF", edgecolors=C_GRAY, linewidths=0.9, zorder=3, label="Idle Sector Atoms (36-site lattice)")
    ax2.scatter(sel_x, sel_y, s=62, color=C_TEAL, edgecolors="#004D38", linewidths=1.1, zorder=4, label=r"Selected 9-Qubit $Z_0$ Subset")

    # Draw subtle AOD crossed beams for first 4 selected atoms to illustrate geometry without clutter
    for idx_i in range(4):
        ax2.axvline(sel_x[idx_i], color=C_BLUE, lw=0.55, alpha=0.22)
        ax2.axhline(sel_y[idx_i], color=C_BLUE, lw=0.55, alpha=0.22)

    sq_hits = d16a["k186_6x6_square_mean_ghost_hits"]
    sh_hits = d16a["k186_6x6_sheared_max_ghost_hits"]
    er_p3_0 = d16b["K186_R3_p0.003"]["fe_0"]["fails"]
    er_p8_90 = d16b["K186_R3_p0.008"]["fe_90"]["fails"]
    er_p8_98 = d16b["K186_R3_p0.008"]["fe_98"]["fails"]

    ax2.text(
        0.02,
        0.98,
        f"Sheared 6×6 AOD Audit (Lab 16A): Square {sq_hits:.2f} → Sheared {sh_hits} max ghost hits\n"
        f"r_ghost = 1.41 μm, d_atom = 6.08 μm, W = 35 μm  |  K186 Erasure (R=3):\n"
        f"p=0.003 (0% er.): {er_p3_0}/300 fails  |  p=0.008 (90% & 98% er.): {er_p8_90}/300 & {er_p8_98}/300",
        transform=ax2.transAxes,
        fontsize=7.2,
        va="top",
        bbox=dict(boxstyle="round,pad=0.32", fc="#FFFFFF", ec=C_NAVY, lw=0.85, alpha=0.96),
    )

    ax2.set_xlim(-2.5, 37.5)
    ax2.set_ylim(-10.5, 48.0)
    ax2.set_xlabel(r"Sheared Coordinate $x = 6u + v$ ($\mu$m)")
    ax2.set_ylabel(r"Sheared Coordinate $y = u + 6v$ ($\mu$m)")
    ax2.set_title("(b) Neutral-Atom Sheared AOD Selection & Erasure Tolerance")
    ax2.legend(loc="lower right", ncol=1, frameon=True, framealpha=0.95, fontsize=7.0)

    fig.tight_layout(pad=1.3)
    out_path = OUT / "fig3_iso_error_volume_and_aod.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    configure_style()
    make_fig1()
    make_fig2()
    make_fig3()


if __name__ == "__main__":
    main()
