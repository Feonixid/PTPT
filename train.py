#!/usr/bin/env python
"""Single general training/evaluation script for PTPT v2.

Examples
--------
    python train.py --methods ptpt_topk tbp_votes bitnet_ste bf16 \
        --seeds 42 123 --dataset tinystories --steps 3000 --out results/ts.json

    python train.py --config configs/fineweb_10k.json --out results/fw.json

    python train.py --list-methods
"""

from __future__ import annotations

import os
import sys

# Allow running directly from a checkout without installing the package.
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from ptpt.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
