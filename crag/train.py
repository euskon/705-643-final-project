"""One training loop for pretraining and fine-tuning (per-point segmentation).

Features required by the plan:

* **AMP** (``use_amp``) - fp16 autocast + GradScaler; OpenPoints' CUDA ops
  cast their own inputs to fp32 where needed.
* **Gradient accumulation** (``grad_accum_steps``) - small GPU batches (4-8
  blocks of 8192 points fit a 10 GB RTX 3080) with an effective batch of
  ``batch_size * grad_accum_steps``.
* **Checkpointing** - ``best.pt`` is written when the monitored validation
  metric (``checkpoint.monitor``, default ``loss``; V4.1 supports ``bal_loss``
  or ``sample_auroc``) improves by more than ``checkpoint.min_delta``;
  ``last.pt`` every epoch (and on Ctrl+C) for resuming multi-day runs.
* **EMA** (``ema_decay``) - optional warmup-ramped Exponential Moving Average
  of weights and BatchNorm buffers to stabilise small-dataset 3D fine-tuning.
* **W&B** - config, per-step train loss/LR, per-epoch val metrics, the best
  checkpoint as an artifact at the end.
* **Resume** - ``resume: auto`` picks up ``<run_dir>/last.pt``.

The data side is pluggable: pass datasets that yield OpenPoints dicts.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import signal
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from crag import models, wandb_utils

log = logging.getLogger(__name__)


def seed_everything(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cfg_get(cfg, key, default=None):
    """Nested ``a.b.c`` lookup on EasyConfig / dict."""
    cur = cfg
    for part in key.split("."):
        if cur is None:
            return default
        cur = cur.get(part) if hasattr(cur, "get") else getattr(cur, part, None)
    return default if cur is None else cur


def to_plain(cfg):
    """EasyConfig -> plain dict (for JSON / W&B)."""
    if hasattr(cfg, "items"):
        return {k: to_plain(v) for k, v in cfg.items()}
    if isinstance(cfg, (list, tuple)):
        return [to_plain(v) for v in cfg]
    return cfg


class ModelEMA:
    """Warmup-ramped Exponential Moving Average of model parameters and floating-point buffers."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.995):
        self.decay = float(decay)
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int) -> None:
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        msd = model.state_dict()
        for k, v in self.module.state_dict().items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src, alpha=1.0 - d)
            else:
                v.copy_(src)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


class ConfusionMeter:
    def __init__(self, num_classes: int, ignore_index: int, device):
        self.n, self.ignore = num_classes, ignore_index
        self.mat = torch.zeros(num_classes, num_classes, dtype=torch.long, device=device)

    @torch.no_grad()
    def update(self, logits: torch.Tensor, target: torch.Tensor) -> None:
        pred = logits.argmax(1).flatten()
        t = target.flatten()
        ok = t != self.ignore
        self.mat += torch.bincount(t[ok] * self.n + pred[ok], minlength=self.n**2).reshape(self.n, self.n)

    def compute(self, class_names) -> dict:
        m = self.mat.double().cpu().numpy()
        tp = np.diag(m)
        gt, pr = m.sum(1), m.sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            iou = tp / (gt + pr - tp)
            recall = tp / gt
        present = gt > 0
        out = {
            "oa": float(tp.sum() / max(m.sum(), 1)),
            "miou": float(np.nanmean(iou[present])) if present.any() else float("nan"),
            "macc": float(np.nanmean(recall[present])) if present.any() else float("nan"),
        }
        for i, c in enumerate(class_names):
            out[f"iou_{c}"] = float(iou[i]) if present[i] else float("nan")
            out[f"recall_{c}"] = float(recall[i]) if present[i] else float("nan")
        out["confusion"] = m.astype(int).tolist()
        return out


# ---------------------------------------------------------------------------
# trainer
# ---------------------------------------------------------------------------


@dataclass
class EpochResult:
    epoch: int
    train_loss: float
    val: dict
    improved: bool


class Trainer:
    def __init__(self, cfg, model: torch.nn.Module, train_ds, val_ds, class_names, run_dir: Path, train_sampler=None, class_weights=None, val_hook=None):
        self.cfg = cfg
        self.class_names = list(class_names)
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        ema_decay = float(cfg_get(cfg, "ema_decay", 0.0) or 0.0)
        self.ema = ModelEMA(self.model, ema_decay) if ema_decay > 0.0 else None
        self.ignore_index = int(cfg_get(cfg, "ignore_index", -1))
        self.use_amp = bool(cfg_get(cfg, "use_amp", True)) and self.device.type == "cuda"
        self.accum = int(cfg_get(cfg, "grad_accum_steps", 1))
        self.val_hook = val_hook  # fn(trainer, logits_list...) -> extra metrics (fine-tuning)
        nw = int(cfg_get(cfg, "dataloader.num_workers", 4))
        self.train_loader = DataLoader(
            train_ds,
            batch_size=int(cfg.batch_size),
            sampler=train_sampler,
            shuffle=train_sampler is None,
            drop_last=True,  # BatchNorm needs > 1 sample
            num_workers=nw,
            pin_memory=self.device.type == "cuda",
            persistent_workers=nw > 0,
            worker_init_fn=_worker_init,
        )
        self.val_loader = DataLoader(
            val_ds,
            batch_size=int(cfg_get(cfg, "val_batch_size", cfg.batch_size)),
            shuffle=False,
            num_workers=nw,
            pin_memory=self.device.type == "cuda",
            persistent_workers=nw > 0,
        )
        self.class_weights = None if class_weights is None else torch.as_tensor(class_weights, dtype=torch.float32, device=self.device)
        self.label_smoothing = float(cfg_get(cfg, "criterion_args.label_smoothing", 0.0))
        self.neg_conf_smoothing = float(cfg_get(cfg, "criterion_args.neg_confidence_smoothing", 0.0))
        self.per_sample = str(cfg_get(cfg, "loss_weighting", "per_point")) == "per_sample"
        self.optimizer = torch.optim.AdamW(
            models.param_groups(model, float(cfg_get(cfg, "optimizer.lr", 1e-3)), float(cfg_get(cfg, "optimizer.weight_decay", 1e-4)), cfg_get(cfg, "lr_mult")),
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.epochs = int(cfg.epochs)
        self.steps_per_epoch = max(len(self.train_loader) // self.accum, 1)
        self.total_steps = self.epochs * self.steps_per_epoch
        self.warmup_steps = int(cfg_get(cfg, "warmup_epochs", 0) * self.steps_per_epoch)
        self.min_lr_ratio = float(cfg_get(cfg, "min_lr", 1e-5)) / float(cfg_get(cfg, "optimizer.lr", 1e-3))
        self.monitor = str(cfg_get(cfg, "checkpoint.monitor", "loss"))
        mode = cfg_get(cfg, "checkpoint.mode", None)
        if mode is None:
            mode = "max" if any(t in self.monitor for t in ("auroc", "ap", "f1", "acc", "iou")) else "min"
        self.monitor_mode = str(mode)
        self.min_delta = float(cfg_get(cfg, "checkpoint.min_delta", 0.001))
        self.patience = int(cfg_get(cfg, "early_stop_patience", 0))  # 0 = off
        self.max_steps = int(cfg_get(cfg, "max_steps", 0))  # smoke tests: stop after N optimizer steps
        self.limit_val_batches = int(cfg_get(cfg, "limit_val_batches", 0))
        self.log_every = int(cfg_get(cfg, "log_every", 50))
        self.unfreeze_schedule = cfg_get(cfg, "unfreeze_schedule", None)  # {epoch: [parts to unfreeze]}
        self.epoch, self.step, self.since_best = 0, 0, 0
        self.best_val = -math.inf if self.monitor_mode == "max" else math.inf
        self.history: list[dict] = []
        self.wandb_run = None
        self._stop = False

    # -- schedule -------------------------------------------------------------
    def lr_factor(self, step: int) -> float:
        if step < self.warmup_steps:
            return (step + 1) / max(self.warmup_steps, 1)
        t = (step - self.warmup_steps) / max(self.total_steps - self.warmup_steps, 1)
        return self.min_lr_ratio + (1 - self.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))

    def _set_lr(self) -> None:
        f = self.lr_factor(self.step)
        for g in self.optimizer.param_groups:
            g["lr"] = g["base_lr"] * f

    # -- checkpoints ------------------------------------------------------------
    def _eval_model(self) -> torch.nn.Module:
        return self.ema.module if self.ema is not None else self.model

    def _ckpt(self, use_eval_weights: bool = False) -> dict:
        export_mod = self._eval_model() if use_eval_weights else self.model
        d = {
            "model": export_mod.state_dict(),
            "parts": models.split_state(export_mod),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "epoch": self.epoch,
            "step": self.step,
            "best_val_loss": self.best_val,
            "monitor": self.monitor,
            "since_best": self.since_best,
            "history": self.history,
            "class_names": self.class_names,
            "cfg": to_plain(self.cfg),
            "frozen_parts": list(getattr(self.model, "_frozen_parts", ())),
        }
        if self.ema is not None:
            d["raw_model"] = self.model.state_dict()
            d["ema_model"] = self.ema.module.state_dict()
        return d

    def save(self, name: str, use_eval_weights: bool = False) -> Path:
        path = self.run_dir / name
        tmp = path.with_suffix(".tmp")
        torch.save(self._ckpt(use_eval_weights=use_eval_weights), tmp)
        tmp.replace(path)
        return path

    def save_best(self) -> None:
        self.save("best.pt", use_eval_weights=True)
        parts = models.split_state(self._eval_model())
        torch.save(
            {"encoder": parts["encoder"], "decoder": parts["decoder"], "cfg": to_plain(self.cfg), "epoch": self.epoch, "val_loss": self.best_val},
            self.run_dir / "backbone.pt",
        )

    def resume(self, path: Path) -> None:
        ck = torch.load(path, map_location=self.device, weights_only=False)
        if ck.get("frozen_parts") is not None:
            models.set_frozen(self.model, tuple(ck["frozen_parts"]))
            self.optimizer = torch.optim.AdamW(models.param_groups(self.model, float(cfg_get(self.cfg, "optimizer.lr", 1e-3)), float(cfg_get(self.cfg, "optimizer.weight_decay", 1e-4)), cfg_get(self.cfg, "lr_mult")))
        self.model.load_state_dict(ck.get("raw_model", ck["model"]))
        if self.ema is not None and "ema_model" in ck:
            self.ema.module.load_state_dict(ck["ema_model"])
        elif self.ema is not None:
            self.ema.module.load_state_dict(self.model.state_dict())
        try:
            self.optimizer.load_state_dict(ck["optimizer"])
        except ValueError:
            log.warning("optimizer state does not match (param groups changed) - starting it fresh")
        self.scaler.load_state_dict(ck["scaler"])
        self.epoch, self.step = ck["epoch"], ck["step"]
        self.best_val, self.since_best = ck["best_val_loss"], ck.get("since_best", 0)
        self.history = ck.get("history", [])
        log.info("resumed from %s at epoch %d (best %s %.4f)", path, self.epoch, self.monitor, self.best_val)

    # -- loss / eval --------------------------------------------------------------
    def loss_fn(self, logits: torch.Tensor, y: torch.Tensor, w: torch.Tensor | None = None, conf: torch.Tensor | None = None) -> torch.Tensor:
        if self.per_sample and w is not None:
            return per_sample_loss(
                logits, y, w, self.ignore_index, self.class_weights, self.label_smoothing,
                conf=conf, neg_conf_smoothing=self.neg_conf_smoothing,
            )
        return F.cross_entropy(logits.float(), y, weight=self.class_weights, ignore_index=self.ignore_index, label_smoothing=self.label_smoothing)

    def forward(self, batch: dict) -> torch.Tensor:
        return model_forward(self.model, batch, self.device)

    def evaluate(self, loader: DataLoader | None = None, limit: int = 0) -> dict:
        return run_eval(self._eval_model(), loader or self.val_loader, self.class_names, self.ignore_index, self.device, self.use_amp, limit, self.val_hook, self.per_sample)

    def _is_better(self, val: dict) -> tuple[bool, float]:
        cur = float(val.get(self.monitor, val["loss"]))
        if not math.isfinite(cur):
            return False, cur
        if self.monitor_mode == "max":
            return cur > self.best_val + self.min_delta, cur
        return cur < self.best_val - self.min_delta, cur

    # -- main loop --------------------------------------------------------------
    def fit(self, wandb_mode: str = "online", wandb_project: str = wandb_utils.DEFAULT_PROJECT, run_name: str | None = None, job_type: str = "pretrain") -> dict:
        resume = cfg_get(self.cfg, "resume", "auto")
        last = self.run_dir / "last.pt"
        if resume == "auto" and last.exists():
            self.resume(last)
        elif resume not in (None, "", "auto", "none"):
            self.resume(Path(resume))
        (self.run_dir / "config.json").write_text(json.dumps(to_plain(self.cfg), indent=1, default=str))
        self.wandb_run = wandb_utils.init(
            wandb_mode,
            wandb_project,
            name=run_name or self.run_dir.name,
            id=self._wandb_id(),
            resume="allow",
            job_type=job_type,
            config=to_plain(self.cfg),
            group=cfg_get(self.cfg, "wandb.group"),
            tags=cfg_get(self.cfg, "wandb.tags"),
        )
        old = signal.signal(signal.SIGINT, self._on_sigint)
        try:
            while self.epoch < self.epochs and not self._stop:
                self._apply_unfreeze()
                res = self._train_one_epoch()
                if res is None:
                    break
                self._log_epoch(res)
                if self.patience and self.since_best >= self.patience:
                    log.info("early stop: no %s improvement > %.4f for %d epochs", self.monitor, self.min_delta, self.patience)
                    break
                if self.max_steps and self.step >= self.max_steps:
                    break
        finally:
            self.save("last.pt")
            signal.signal(signal.SIGINT, old)
        summary = {"best_val_loss": self.best_val, "monitor": self.monitor, "epochs_run": self.epoch, "steps": self.step, "run_dir": str(self.run_dir)}
        (self.run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
        if self.wandb_run is not None:
            if (self.run_dir / "best.pt").exists() and cfg_get(self.cfg, "wandb.log_best_artifact", True):
                import wandb

                art = wandb.Artifact(f"{self.run_dir.name}-best", type="model", metadata=summary)
                art.add_file(str(self.run_dir / "best.pt"))
                art.add_file(str(self.run_dir / "backbone.pt"))
                self.wandb_run.log_artifact(art)
            self.wandb_run.summary.update(summary)
            self.wandb_run.finish()
        return summary

    def _wandb_id(self) -> str:
        p = self.run_dir / "wandb_id.txt"
        if p.exists():
            return p.read_text().strip()
        import secrets

        wid = f"{self.run_dir.name[:40]}-{secrets.token_hex(3)}"
        p.write_text(wid)
        return wid

    def _on_sigint(self, *_):
        log.warning("interrupt: finishing the current step, saving last.pt (Ctrl+C again to abort)")
        self._stop = True
        signal.signal(signal.SIGINT, signal.default_int_handler)

    def _apply_unfreeze(self) -> None:
        if not self.unfreeze_schedule:
            return
        frozen = list(getattr(self.model, "_frozen_parts", ()))
        changed = False
        for ep, parts in dict(self.unfreeze_schedule).items():
            if self.epoch >= int(ep):
                for p in parts:
                    if p in frozen:
                        frozen.remove(p)
                        changed = True
        if changed:
            models.set_frozen(self.model, tuple(frozen))
            existing_ids = {id(prm) for g in self.optimizer.param_groups for prm in g["params"]}
            all_groups = models.param_groups(
                self.model,
                float(cfg_get(self.cfg, "optimizer.lr", 1e-3)),
                float(cfg_get(self.cfg, "optimizer.weight_decay", 1e-4)),
                cfg_get(self.cfg, "lr_mult"),
            )
            f = self.lr_factor(self.step)
            for g in all_groups:
                new_params = [prm for prm in g["params"] if id(prm) not in existing_ids]
                if new_params:
                    g_new = {**g, "params": new_params, "lr": g["base_lr"] * f}
                    self.optimizer.add_param_group(g_new)
                    existing_ids.update(id(prm) for prm in new_params)
            log.info("epoch %d: unfroze (preserved optimizer state) -> frozen parts now %s", self.epoch, frozen)

    def _train_one_epoch(self) -> EpochResult | None:
        self.model.train()
        models.apply_bn_freeze(self.model)
        t0, total, n = time.time(), 0.0, 0
        self.optimizer.zero_grad(set_to_none=True)
        for k, batch in enumerate(self.train_loader):
            y = batch["y"].to(self.device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
                logits = self.forward(batch)
            w = batch["w"].to(self.device, non_blocking=True) if "w" in batch else None
            conf = batch["conf"].to(self.device, non_blocking=True) if "conf" in batch else None
            loss = self.loss_fn(logits, y, w, conf=conf)
            if not torch.isfinite(loss):
                log.warning("non-finite loss at step %d (all points ignored?) - skipping batch", self.step)
                self.optimizer.zero_grad(set_to_none=True)
                continue
            self.scaler.scale(loss / self.accum).backward()
            total += float(loss) * len(y)
            n += len(y)
            if (k + 1) % self.accum:
                continue
            self._set_lr()
            self.scaler.unscale_(self.optimizer)
            gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(cfg_get(self.cfg, "grad_norm_clip", 10.0)))
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
            self.step += 1
            if self.ema is not None:
                self.ema.update(self.model, self.step)
            if self.step % self.log_every == 0:
                lr = self.optimizer.param_groups[0]["lr"]
                log.info("epoch %d step %d  loss %.4f  lr %.2e  grad_norm %.2f  %.1f samples/s", self.epoch + 1, self.step, total / max(n, 1), lr, float(gn), n / (time.time() - t0))
                if self.wandb_run is not None:
                    self.wandb_run.log({"train/loss": total / max(n, 1), "train/lr": lr, "train/grad_norm": float(gn), "epoch": self.epoch + k / len(self.train_loader)}, step=self.step)
            if self._stop or (self.max_steps and self.step >= self.max_steps):
                break
        if n == 0:
            log.error("no training batches - is the training split empty?")
            return None
        self.epoch += 1
        val = self.evaluate(limit=self.limit_val_batches)
        improved, cur_metric = self._is_better(val)
        if improved:
            self.best_val, self.since_best = cur_metric, 0
            self.save_best()
        else:
            self.since_best += 1
        self.save("last.pt")
        return EpochResult(self.epoch, total / n, val, improved)

    def _log_epoch(self, r: EpochResult) -> None:
        row = {"epoch": r.epoch, "step": self.step, "train_loss": r.train_loss, **{f"val_{k}": v for k, v in r.val.items() if k != "confusion"}}
        self.history.append(row)
        with open(self.run_dir / "metrics.jsonl", "a") as fh:
            fh.write(json.dumps(row, default=float) + "\n")
        per_class = "  ".join(f"{c}={r.val.get(f'iou_{c}', float('nan')):.3f}" for c in self.class_names)
        bal_str = f"  val_bal_loss {r.val['bal_loss']:.4f}" if "bal_loss" in r.val else ""
        auc_str = f"  AUROC {r.val['sample_auroc']:.3f}" if "sample_auroc" in r.val else ""
        log.info(
            "epoch %d  train_loss %.4f  val_loss %.4f%s%s  mIoU %.3f  OA %.3f  [%s]%s",
            r.epoch, r.train_loss, r.val["loss"], bal_str, auc_str, r.val["miou"], r.val["oa"], per_class,
            f"  * saved best {self.monitor} (Δ>{self.min_delta})" if r.improved else f"  (no {self.monitor} improvement for {self.since_best})",
        )
        if self.wandb_run is not None:
            import wandb

            log_d = {f"val/{k}": v for k, v in r.val.items() if k != "confusion" and isinstance(v, (int, float))}
            log_d.update({"train/epoch_loss": r.train_loss, "epoch": r.epoch, "val/best_monitor": self.best_val})
            cm = np.array(r.val["confusion"])
            log_d["val/confusion"] = wandb.Table(columns=["true"] + self.class_names, data=[[self.class_names[i]] + cm[i].tolist() for i in range(len(cm))])
            self.wandb_run.log(log_d, step=self.step)


def per_sample_loss(
    logits,
    y,
    w,
    ignore_index: int,
    class_weights=None,
    label_smoothing: float = 0.0,
    reduction: str = "mean",
    conf: torch.Tensor | None = None,
    neg_conf_smoothing: float = 0.0,
) -> torch.Tensor:
    """Cross-entropy per point x ``w`` (1 / labelled points of its sample), summed, divided by
    the number of samples that have labelled points: every sample counts once.
    When ``neg_conf_smoothing > 0`` and ``conf`` is provided (2-class fine-tuning), lower-confidence
    automatic negatives receive softer targets proportional to ``1 - conf``."""
    valid = y != ignore_index
    yc = y.clamp(min=0)
    if neg_conf_smoothing > 0.0 and conf is not None and logits.shape[1] == 2:
        log_p = F.log_softmax(logits.float(), dim=1)
        # Per-point smoothing eps: base label_smoothing + extra smoothing on negative points scaled by (1 - conf)
        c_exp = conf.float().view(-1, 1).clamp(0.0, 1.0).expand_as(yc)
        is_neg = (yc == 0).float()
        eps = (label_smoothing + is_neg * neg_conf_smoothing * (1.0 - c_exp)).clamp(0.0, 0.45)
        nll = -log_p.gather(1, yc.unsqueeze(1)).squeeze(1)
        smooth_loss = -log_p.mean(dim=1)
        ce = (1.0 - eps) * nll + eps * smooth_loss
        if class_weights is not None:
            ce = ce * class_weights[yc]
    else:
        ce = F.cross_entropy(logits.float(), yc, weight=class_weights, reduction="none", label_smoothing=label_smoothing)
    ce = torch.where(valid, ce, torch.zeros_like(ce))
    per_s = (ce * w).sum(1)
    if reduction == "none":
        return per_s
    total = per_s.sum()
    if reduction == "sum":
        return total
    n = (w.sum(1) > 0).sum().clamp(min=1)
    return total / n


def model_forward(model, batch: dict, device) -> torch.Tensor:
    pos = batch["pos"].to(device, non_blocking=True)
    x = batch["x"].to(device, non_blocking=True).transpose(1, 2).contiguous()
    return model({"pos": pos, "x": x})


@torch.no_grad()
def run_eval(model, loader, class_names, ignore_index: int, device, use_amp: bool = True, limit: int = 0, hook=None, per_sample: bool = False) -> dict:
    """Mean CE (unsmoothed - comparable across runs; per point, or per sample when
    ``per_sample`` and the batches carry ``w``), class-balanced per-sample ``bal_loss``,
    OA, mIoU, per-class IoU/recall, confusion matrix; plus whatever ``hook`` adds."""
    model.eval()
    meter = ConfusionMeter(len(class_names), ignore_index, device)
    total, n_valid = 0.0, 0
    pos_loss_sum, neg_loss_sum, n_pos, n_neg = 0.0, 0.0, 0, 0
    state = hook.start() if hook else None
    for k, batch in enumerate(loader):
        if limit and k >= limit:
            break
        y = batch["y"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp and device.type == "cuda"):
            logits = model_forward(model, batch, device)
        if per_sample and "w" in batch:
            w = batch["w"].to(device, non_blocking=True)
            ps = per_sample_loss(logits, y, w, ignore_index, reduction="none")
            has_w = w.sum(1) > 0
            total += float(ps[has_w].sum())
            n_valid += int(has_w.sum())
            # Determine each sample's majority/own label for class-balanced validation loss
            if "sample_label" in batch:
                slab = batch["sample_label"].to(device)
            else:
                slab = ((y == 1) & (w > 0)).any(1).long()
            pm = has_w & (slab == 1)
            nm = has_w & (slab == 0)
            if pm.any():
                pos_loss_sum += float(ps[pm].sum())
                n_pos += int(pm.sum())
            if nm.any():
                neg_loss_sum += float(ps[nm].sum())
                n_neg += int(nm.sum())
        else:
            valid = int((y != ignore_index).sum())
            if valid:
                total += float(F.cross_entropy(logits.float(), y, ignore_index=ignore_index, reduction="sum"))
                n_valid += valid
        meter.update(logits, y)
        if hook:
            hook.update(state, batch, logits)
    out = {"loss": total / max(n_valid, 1), **meter.compute(class_names)}
    if per_sample and n_pos > 0 and n_neg > 0:
        out["bal_loss"] = 0.5 * (pos_loss_sum / n_pos + neg_loss_sum / n_neg)
    if hook:
        out.update(hook.finish(state))
    return out


def _worker_init(worker_id: int) -> None:
    # distinct numpy streams per worker (training randomness only; eval is seeded per item)
    seed = (torch.initial_seed() + worker_id) % 2**32
    np.random.seed(seed)
