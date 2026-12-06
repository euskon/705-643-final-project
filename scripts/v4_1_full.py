#!/usr/bin/env python
"""Run the full V4.1 3-seed fine-tuning and ablation suite (dataset & labels unchanged = v4).

All 14 setups are backed by standalone YAML configs in ``cfgs/finetune/v4.1/*.yaml``:

    python scripts/v4_1_full.py --postprocess --wandb disabled
    python scripts/v4_1_full.py --track main --wandb disabled
    python scripts/v4_1_full.py --track ablations --wandb disabled
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
RUNS_FT = PROJECT_DIR / "runs" / "finetune"
SEEDS = (42, 7, 123)

MAIN_CONFIGS = (
    "v4.1/pointnet2-scratch",
    "v4.1/pointnet2-decoder_head",
    "v4.1/pointnet2-full_discriminative",
    "v4.1/pointnet2-gradual_unfreeze",
    "v4.1/pointnext-s-scratch",
    "v4.1/pointnext-s-decoder_head",
    "v4.1/pointnext-s-full_discriminative",
    "v4.1/pointnext-s-gradual_unfreeze",
    "v4.1/pointnet2-msg-scratch",
)

ABLATION_CONFIGS = (
    "v4.1/abl1-trainfix",
    "v4.1/abl2-surveyaug",
    "v4.1/pointnet2-local_aug",
    "v4.1/pointnet2-msg-local_aug",
    "v4.1/abl4-6chan",
)

CORRUPTION_RUNS = (
    "v4.1-abl1-trainfix-s42",
    "v4.1-abl2-surveyaug-s42",
    "v4.1-pointnet2-local_aug-s42",
    "v4.1-pointnet2-msg-local_aug-s42",
    "v4.1-pointnext-s-scratch-s7",
    "v4.1-pointnext-s-decoder_head-s7",
    "v4.1-pointnet2-decoder_head-s7",
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("v4_1_full")


def run_one(py: str, run_name: str, strategy_cfg: str, seed: int, tta_views: int, wandb_mode: str) -> None:
    eval_json = RUNS_FT / run_name / "eval_best.json"
    if eval_json.exists():
        log.info("=== %s (already evaluated - skipping)", run_name)
        return
    log.info("=== Training %s (cfg=%s, seed=%d)", run_name, strategy_cfg, seed)
    cmd_train = [
        py, str(PROJECT_DIR / "scripts" / "s4_finetune.py"),
        "--strategy", strategy_cfg,
        "--run-name", run_name,
        "--wandb", wandb_mode,
        f"seed={seed}",
    ]
    subprocess.run(cmd_train, check=True, cwd=PROJECT_DIR)

    log.info("=== Evaluating %s (tta_views=%d)", run_name, tta_views)
    cmd_eval = [
        py, str(PROJECT_DIR / "scripts" / "s4_eval_finetune.py"),
        "--run", str(RUNS_FT / run_name),
        "--tta-views", str(tta_views),
        "--wandb", wandb_mode,
    ]
    subprocess.run(cmd_eval, check=True, cwd=PROJECT_DIR)


def build_jobs(seeds: tuple[int, ...], track: str) -> list[tuple[str, str, int]]:
    cfgs: list[str] = []
    if track in ("all", "ablations"):
        cfgs.extend(ABLATION_CONFIGS)
    if track in ("all", "main"):
        cfgs.extend(MAIN_CONFIGS)
    jobs: list[tuple[str, str, int]] = []
    for cfg_rel in cfgs:
        stem = Path(cfg_rel).name
        for s in seeds:
            jobs.append((f"v4.1-{stem}-s{s}", cfg_rel, s))
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--track", default="all", choices=["all", "ablations", "main"])
    ap.add_argument("--seeds", default="42,7,123")
    ap.add_argument("--tta-views", type=int, default=8)
    ap.add_argument("--postprocess", action="store_true", help="also generate seed summaries, ensembles, corruption CSVs, and paper figures")
    ap.add_argument("--wandb", default="disabled", choices=["online", "offline", "disabled"])
    args = ap.parse_args()

    seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())
    jobs = build_jobs(seeds, args.track)
    log.info("Planned %d V4.1 runs (track=%s, seeds=%s)", len(jobs), args.track, seeds)
    for idx, (rname, cfg_rel, s) in enumerate(jobs, 1):
        log.info("--- [%d/%d] %s ---", idx, len(jobs), rname)
        run_one(sys.executable, rname, cfg_rel, s, args.tta_views, args.wandb)

    subprocess.run([sys.executable, str(PROJECT_DIR / "scripts" / "s4_compare.py"), "--wandb", args.wandb], check=True, cwd=PROJECT_DIR)

    if args.postprocess:
        subprocess.run([sys.executable, str(PROJECT_DIR / "scripts" / "v4_1_summarize.py")], check=True, cwd=PROJECT_DIR)
        c_runs = ",".join(CORRUPTION_RUNS)
        subprocess.run([
            sys.executable, str(PROJECT_DIR / "scripts" / "v4_1_robustness_and_tta.py"),
            "--runs-dir", "runs/finetune",
            "--runs", c_runs,
            "--corruption-runs", c_runs,
            "--tta-views", str(args.tta_views),
            "--tag", "v4_1",
        ], check=True, cwd=PROJECT_DIR)
        subprocess.run([sys.executable, str(PROJECT_DIR / "scripts" / "plot_v4_1_paper_figures.py")], check=True, cwd=PROJECT_DIR)


if __name__ == "__main__":
    main()
