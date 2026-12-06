"""Generate CVPR-style publication figures for Experiment 2 and Experiment 3 from V4.1 CSV/JSON artifacts."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "docs" / "results" / "v4.1"
V4_DIR = ROOT / "docs" / "results" / "v4"
FIG_DIR = ROOT / "Final_Project___Progress_Report" / "Figures"


def _set_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.8,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.6,
        "axes.linewidth": 0.8,
        "grid.linewidth": 0.5,
        "grid.alpha": 0.35,
        "savefig.dpi": 350,
    })


def make_exp2_figure() -> Path:
    seed_df = pd.read_csv(RES_DIR / "v4_1_seed_summary.csv").set_index("setup")
    ens_df = pd.read_csv(RES_DIR / "v4_1_ensembles.csv").set_index("ensemble")
    v4_cal = pd.read_csv(RES_DIR / "v4_archived_tta_calibration.csv")
    v4_raw = v4_cal[v4_cal["eval_mode"] == "1pass_prob_mean"].set_index("run")
    leak = json.loads((RES_DIR / "leak_test_v4_1.json").read_text())

    # Order of 8 backbone x strategy pairs
    pairs = [
        ("Scratch", "pointnet2-scratch", "v4.1-pointnet2-scratch", "v4.1-pointnet2-scratch (3-seed ensemble)"),
        ("Enc.\nfrozen", "pointnet2-decoder_head", "v4.1-pointnet2-decoder_head", "v4.1-pointnet2-decoder_head (3-seed ensemble)"),
        ("All\nlayers", "pointnet2-full_discriminative", "v4.1-pointnet2-full_discriminative", "v4.1-pointnet2-full_discriminative (3-seed ensemble)"),
        ("Grad.\nunfr.", "pointnet2-gradual_unfreeze", "v4.1-pointnet2-gradual_unfreeze", "v4.1-pointnet2-gradual_unfreeze (3-seed ensemble)"),
        ("Scratch", "pointnext-s-scratch", "v4.1-pointnext-s-scratch", "v4.1-pointnext-s-scratch (3-seed ensemble)"),
        ("Enc.\nfrozen", "pointnext-s-decoder_head", "v4.1-pointnext-s-decoder_head", "v4.1-pointnext-s-decoder_head (3-seed ensemble)"),
        ("All\nlayers", "pointnext-s-full_discriminative", "v4.1-pointnext-s-full_discriminative", "v4.1-pointnext-s-full_discriminative (3-seed ensemble)"),
        ("Grad.\nunfr.", "pointnext-s-gradual_unfreeze", "v4.1-pointnext-s-gradual_unfreeze", "v4.1-pointnext-s-gradual_unfreeze (3-seed ensemble)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.15), constrained_layout=True)

    c_v4 = "#94a3b8"       # muted slate for V4
    c_v41 = "#1d4ed8"      # deep CVPR blue for V4.1
    c_ens = "#d97706"      # amber diamond for 3-seed ensemble
    c_wall = "#dc2626"     # red dashed line for leak-free Wall Geometry

    x = np.arange(len(pairs))
    w = 0.36

    # --- Panel (a): Validation AUROC ---
    ax = axes[0]
    v4_val = [v4_raw.loc[p[1], "val_auroc"] for p in pairs]
    v41_val = [seed_df.loc[p[2], "val_auroc_mean"] for p in pairs]
    v41_val_sd = [seed_df.loc[p[2], "val_auroc_std"] for p in pairs]
    ens_val = [ens_df.loc[p[3], "val_auroc"] for p in pairs]

    ax.bar(x - w / 2, v4_val, width=w, color=c_v4, edgecolor="#475569", linewidth=0.6, label="V4 (1 seed)")
    ax.bar(
        x + w / 2, v41_val, yerr=v41_val_sd, width=w, color=c_v41, edgecolor="#1e3a8a",
        linewidth=0.6, capsize=2.2, error_kw={"elinewidth": 0.9, "ecolor": "#0f172a"},
        label="V4.1 (3-seed mean ± s.d.)",
    )
    ax.scatter(x + w / 2, ens_val, marker="D", s=20, color=c_ens, edgecolor="black", linewidth=0.4, zorder=5, label="V4.1 3-seed ensemble")
    ax.axhline(leak["group_B"]["val"]["auroc"], color=c_wall, linestyle="--", linewidth=1.1, label="Wall geom. (leak-free)")
    ax.axvline(3.5, color="#64748b", linestyle=":", linewidth=0.9)
    ax.text(1.5, 0.808, "PointNet++", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1e293b")
    ax.text(5.5, 0.808, "PointNeXt-S", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1e293b")
    ax.set_title("(a) Validation AUROC (n = 391)")
    ax.set_ylabel("Sample AUROC")
    ax.set_xticks(x)
    ax.set_xticklabels([p[0] for p in pairs], fontsize=7.2)
    ax.set_ylim(0.64, 0.828)
    ax.grid(axis="y")

    # --- Panel (b): Auto-labelled Test (RRG) AUROC ---
    ax = axes[1]
    v4_rrg = [v4_raw.loc[p[1], "rrg_auroc"] for p in pairs]
    v41_rrg = [seed_df.loc[p[2], "rrg_auroc_mean"] for p in pairs]
    v41_rrg_sd = [seed_df.loc[p[2], "rrg_auroc_std"] for p in pairs]
    ens_rrg = [ens_df.loc[p[3], "rrg_auroc"] for p in pairs]

    ax.bar(x - w / 2, v4_rrg, width=w, color=c_v4, edgecolor="#475569", linewidth=0.6, label="V4 (1 seed)")
    ax.bar(
        x + w / 2, v41_rrg, yerr=v41_rrg_sd, width=w, color=c_v41, edgecolor="#1e3a8a",
        linewidth=0.6, capsize=2.2, error_kw={"elinewidth": 0.9, "ecolor": "#0f172a"},
        label="V4.1 (3-seed mean ± s.d.)",
    )
    ax.scatter(x + w / 2, ens_rrg, marker="D", s=20, color=c_ens, edgecolor="black", linewidth=0.4, zorder=5, label="V4.1 3-seed ensemble")
    ax.axhline(leak["group_B"]["rrg_test"]["auroc"], color=c_wall, linestyle="--", linewidth=1.1, label="Wall geom. (leak-free)")
    ax.axvline(3.5, color="#64748b", linestyle=":", linewidth=0.9)
    ax.text(1.5, 0.818, "PointNet++", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1e293b")
    ax.text(5.5, 0.818, "PointNeXt-S", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1e293b")
    ax.set_title("(b) Auto-labelled RRG Test AUROC (n = 276)")
    ax.set_ylabel("Sample AUROC")
    ax.set_xticks(x)
    ax.set_xticklabels([p[0] for p in pairs], fontsize=7.2)
    ax.set_ylim(0.64, 0.838)
    ax.grid(axis="y")

    h_ab, l_ab = axes[0].get_legend_handles_labels()
    fig.legend(h_ab, l_ab, loc="upper center", bbox_to_anchor=(0.34, 1.11), ncol=4, frameon=True, fontsize=7.2)

    # --- Panel (c): Decision Quality (F1 on Full Test & Horseshoe) ---
    ax = axes[2]
    f1_models = [
        ("Wall\ngeom.", leak["group_B"]["test"]["f1"], leak["group_B"]["test"]["f1_cal"], leak["group_B"]["hcr_climb_vs_nc"]["f1"], leak["group_B"]["hcr_climb_vs_nc"]["f1_cal"]),
        ("PN2\nScratch", v4_raw.loc["pointnet2-scratch", "test_f1_05"], seed_df.loc["v4.1-pointnet2-scratch", "test_f1_cal_mean"], v4_raw.loc["pointnet2-scratch", "hcr_f1_05"], seed_df.loc["v4.1-pointnet2-scratch", "hcr_f1_cal_mean"]),
        ("PN2\nEnc. frz.", v4_raw.loc["pointnet2-decoder_head", "test_f1_05"], seed_df.loc["v4.1-pointnet2-decoder_head", "test_f1_cal_mean"], v4_raw.loc["pointnet2-decoder_head", "hcr_f1_05"], seed_df.loc["v4.1-pointnet2-decoder_head", "hcr_f1_cal_mean"]),
        ("PNeXt-S\nScratch", v4_raw.loc["pointnext-s-scratch", "test_f1_05"], seed_df.loc["v4.1-pointnext-s-scratch", "test_f1_cal_mean"], v4_raw.loc["pointnext-s-scratch", "hcr_f1_05"], seed_df.loc["v4.1-pointnext-s-scratch", "hcr_f1_cal_mean"]),
        ("PNeXt-S\nAll layers", v4_raw.loc["pointnext-s-full_discriminative", "test_f1_05"], seed_df.loc["v4.1-pointnext-s-full_discriminative", "test_f1_cal_mean"], v4_raw.loc["pointnext-s-full_discriminative", "hcr_f1_05"], seed_df.loc["v4.1-pointnext-s-full_discriminative", "hcr_f1_cal_mean"]),
        ("PN2-MSG\nScratch", np.nan, seed_df.loc["v4.1-pointnet2-msg-scratch", "test_f1_cal_mean"], np.nan, seed_df.loc["v4.1-pointnet2-msg-scratch", "hcr_f1_cal_mean"]),
    ]
    xm = np.arange(len(f1_models))
    bw = 0.20
    ax.bar(xm - 1.5 * bw, [m[1] for m in f1_models], width=bw, color="#cbd5e1", edgecolor="#475569", linewidth=0.6, label="V4 Test F1 (p≥0.5)")
    ax.bar(xm - 0.5 * bw, [m[2] for m in f1_models], width=bw, color="#1d4ed8", edgecolor="#1e3a8a", linewidth=0.6, label="V4.1 Test F1 (cal.)")
    ax.bar(xm + 0.5 * bw, [m[3] for m in f1_models], width=bw, color="#fca5a5", edgecolor="#991b1b", linewidth=0.6, label="V4 HCR F1 (p≥0.5)")
    ax.bar(xm + 1.5 * bw, [m[4] for m in f1_models], width=bw, color="#0f766e", edgecolor="#115e59", linewidth=0.6, label="V4.1 HCR F1 (cal.)")
    ax.set_title("(c) Thresholded F1: V4 vs. V4.1 Calibrated")
    ax.set_ylabel("Sample F1 Score")
    ax.set_xticks(xm)
    ax.set_xticklabels([m[0] for m in f1_models], fontsize=7.0)
    ax.set_ylim(0.12, 0.89)
    ax.grid(axis="y")
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.95, fontsize=6.6)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "exp2_3d_performance.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_exp3_figure() -> Path:
    c_v4 = pd.read_csv(RES_DIR / "v4_archived_corruptions.csv")
    c_v41 = pd.read_csv(RES_DIR / "v4_1_corruptions.csv")
    leak = json.loads((RES_DIR / "leak_test_v4_1.json").read_text())

    series_spec = [
        ("V4 PN2 scratch", c_v4, "pointnet2-scratch", "#64748b", "--", "o"),
        ("V4 PNeXt-S scratch", c_v4, "pointnext-s-scratch", "#94a3b8", "--", "s"),
        ("V4.1 PN2 survey-aug", c_v41, "v4.1-abl2-surveyaug-s42", "#0f766e", "-", "^"),
        ("V4.1 PNeXt-S scratch", c_v41, "v4.1-pointnext-s-scratch-s7", "#d97706", "-", "s"),
        ("V4.1 PN2 enc. frozen", c_v41, "v4.1-pointnet2-decoder_head-s7", "#1d4ed8", "-", "D"),
    ]

    def _vals(df: pd.DataFrame, run: str, conds: list[str], col: str) -> list[float]:
        sub = df[df["run"] == run].set_index("corruption")
        return [float(sub.loc[c, col]) for c in conds]

    fig, axes = plt.subplots(1, 4, figsize=(11.4, 2.75), constrained_layout=True)

    # Panel (a): Point dropping
    ax = axes[0]
    conds = ["clean", "drop_25", "drop_50", "drop_75"]
    xlbl = ["0%", "25%", "50%", "75%"]
    for label, df, run, col, ls, mk in series_spec:
        ax.plot(range(4), _vals(df, run, conds, "test_auroc"), label=label, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.4)
    ax.axhline(leak["group_B"]["test"]["auroc"], color="#dc2626", linestyle=":", linewidth=1.1, label="Wall geom. (0.681)")
    ax.set_title("(a) Point Dropping")
    ax.set_xlabel("Points Dropped")
    ax.set_ylabel("Full Test AUROC (n = 402)")
    ax.set_xticks(range(4), xlbl)
    ax.set_ylim(0.67, 0.79)
    ax.grid(True)

    # Panel (b): Coarse Voxelization
    ax = axes[1]
    conds = ["clean", "voxel_0.35m", "voxel_0.50m", "voxel_0.75m"]
    xlbl = ["0.25m", "0.35m", "0.50m", "0.75m"]
    for label, df, run, col, ls, mk in series_spec:
        ax.plot(range(4), _vals(df, run, conds, "test_auroc"), label=label, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.4)
    ax.axhline(leak["group_B"]["test"]["auroc"], color="#dc2626", linestyle=":", linewidth=1.1)
    ax.set_title("(b) Coarser Voxel Spacing")
    ax.set_xlabel("Voxel Grid Size")
    ax.set_xticks(range(4), xlbl)
    ax.set_ylim(0.67, 0.79)
    ax.grid(True)

    # Panel (c): Canopy / Shadow Patch Cutouts
    ax = axes[2]
    conds = ["clean", "patch_2x2m", "patch_4x2m", "patch_6x2m"]
    xlbl = ["0", "2×2m", "4×2m", "6×2m"]
    for label, df, run, col, ls, mk in series_spec:
        ax.plot(range(4), _vals(df, run, conds, "test_auroc"), label=label, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.4)
    ax.axhline(leak["group_B"]["test"]["auroc"], color="#dc2626", linestyle=":", linewidth=1.1)
    ax.set_title("(c) Spherical Patch Cutouts")
    ax.set_xlabel("Occluded Balls (radius 2 m)")
    ax.set_xticks(range(4), xlbl)
    ax.set_ylim(0.67, 0.79)
    ax.grid(True)

    # Panel (d): Coupled Scale Shift (Calibrated Test F1)
    ax = axes[3]
    conds = ["scale_0.80", "clean", "scale_1.20"]
    xlbl = ["×0.80", "×1.00", "×1.20"]
    for label, df, run, col, ls, mk in series_spec:
        ax.plot(range(3), _vals(df, run, conds, "test_f1_cal"), label=label, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.4)
    ax.set_title("(d) Scale Shift (Calibrated F1)")
    ax.set_xlabel("Scale Factor")
    ax.set_ylabel("Full Test Calibrated F1")
    ax.set_xticks(range(3), xlbl)
    ax.set_ylim(0.35, 0.75)
    ax.grid(True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=6, frameon=True, fontsize=7.4)

    out = FIG_DIR / "exp3_corruption_robustness.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    _set_style()
    p2 = make_exp2_figure()
    p3 = make_exp3_figure()
    print("Saved:", p2, p3)
