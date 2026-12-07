#!/usr/bin/env python
"""Phase 2, later Horseshoe look - the 2, 3 and 8 m crops vs the 5 m and 12 m models, 5 seeds each: how Horseshoe changes
with crop size. Run after Phases 5-7 (the fourth look at Horseshoe); 8 m and 10 m are not scored there.

    python scripts/model2d/v4_improvement/phase2/crop_horseshoe.py            # tables + flattening (GPU, ~5 min)
    python scripts/model2d/v4_improvement/phase2/crop_horseshoe.py --no-flatten

Needs the 3 m and 2 m bars first:
    python scripts/model2d_baseline.py --data v4 --crop-m 3,2 --out v4_improvement/phase0

Reuses Phase 5's code unchanged, on a different set of setups:

* ``shortlist_summary.py``: validation, Red River Gorge, Horseshoe hand points (mean of the seeds and 5-seed
  ensemble, paired bootstrap vs the 5 m model and vs each crop's bars);
* ``flatten.py``: region flattening (only the halves are reported below 12 m).

Writes the same file names as Phase 5 into ``docs/results/model2d/v4_improvement/phase2/horseshoe/``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
P5 = HERE.parent / "phase5"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    sl = _load("phase5_shortlist", P5 / "shortlist_summary.py")
    out = sl.ROOT / "docs" / "results" / "model2d" / "v4_improvement" / "phase2" / "horseshoe"
    out.mkdir(parents=True, exist_ok=True)
    setups = {
        sl.REF: sl.SETUPS[sl.REF],
        "ResNet-18, 8 m": (8, ["v4_improvement/phase2/2a-crop8m-full_discriminative-s*"]),
        "ResNet-18, 5 m": sl.SETUPS["ResNet-18, 5 m"],
        "ResNet-18, 3 m": (3, ["v4_improvement/phase2/2a-crop3m-full_discriminative-s*"]),
        "ResNet-18, 2 m": (2, ["v4_improvement/phase2/2a-crop2m-full_discriminative-s*"]),
    }
    sl.SETUPS, sl.OUT = setups, out
    sl.REF = "ResNet-18, 5 m"  # paired differences ("vs_ref") against the 5 m model
    sl.main()
    if "--no-flatten" not in sys.argv:
        sys.modules["phase5_shortlist"] = sl  # flatten.py reads its setups from this module
        fl = _load("phase5_flatten", P5 / "flatten.py")
        fl.SL, fl.SETUPS, fl.OUT = sl, setups, out
        sys.argv = [sys.argv[0]]
        fl.main()


if __name__ == "__main__":
    main()
