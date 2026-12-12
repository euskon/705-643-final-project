#!/usr/bin/env python
"""Phase 7 - heavier augmentation on the 5 m model vs the plain 5 m model (and the 12 m reference), 5 seeds each.

    python scripts/model2d/v4_improvement/phase7/heavyaug_summary.py            # tables + flattening (GPU, ~5 min)
    python scripts/model2d/v4_improvement/phase7/heavyaug_summary.py --no-flatten

Reuses Phase 5's code unchanged, on a different set of setups:

* ``shortlist_summary.py``: validation, Red River Gorge, Horseshoe hand points (mean of the seeds and 5-seed
  ensemble, paired bootstrap vs the plain 5 m model and vs the bars);
* ``flatten.py``: region flattening, to check the mechanism - how much the halves of the crop matter
  (only the halves are reported at 5 m).

Writes the same file names as Phase 5 into ``docs/results/model2d/v4_improvement/phase7/``.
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
    out = sl.ROOT / "docs" / "results" / "model2d" / "v4_improvement" / "phase7"
    setups = {
        sl.REF: sl.SETUPS[sl.REF],
        "ResNet-18, 5 m + heavy augmentation": (5, ["v4_improvement/phase7/7-crop5m-heavyaug-full_discriminative-s*"]),
        "ResNet-18, 5 m": sl.SETUPS["ResNet-18, 5 m"],
    }
    sl.SETUPS, sl.OUT = setups, out
    sl.REF = "ResNet-18, 5 m"  # paired differences ("vs_ref") against the plain 5 m model, the comparison that matters here
    sl.main()
    if "--no-flatten" not in sys.argv:
        sys.modules["phase5_shortlist"] = sl  # flatten.py reads its setups from this module
        fl = _load("phase5_flatten", P5 / "flatten.py")
        fl.SL, fl.SETUPS, fl.OUT = sl, setups, out
        sys.argv = [sys.argv[0]]
        fl.main()


if __name__ == "__main__":
    main()
