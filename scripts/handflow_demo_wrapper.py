"""Thin wrapper around HandFlow's demo.py with a configurable ViPE env name.

HandFlow's ``run_vipe_slam`` defaults to ``vipe_env="vipe"``; on this machine
the ViPE conda environment is called ``handflow_vipe``.  Rather than editing
HandFlow's source we monkey-patch the default before calling ``demo.main()``.

Usage (inside the *handflow* env)::

    python scripts/handflow_demo_wrapper.py \
        --input video.mp4 --fm_ckpt <ckpt> \
        --intrinsics 736.6339,736.6339,960.0,540.0 \
        --side right --output_dir out/right --save_npz out/right.npz \
        --vipe_env handflow_vipe
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

# ── Make HandFlow's packages importable ─────────────────────────────────────
_HANDFLOW_ROOT = Path("/video_check/data/lyc/HandFlow")
sys.path.insert(0, str(_HANDFLOW_ROOT))

# ── Monkey-patch the default vipe_env before demo.py is imported ────────────
import utils.vipe_worker as _vw                       # noqa: E402

_orig_run_vipe_slam = _vw.run_vipe_slam


def _patched_run_vipe_slam(images_dir, output_dir, variant="default",
                           gt_intrinsics_4d=None, vipe_env="handflow_vipe",
                           seq_name=None, timeout=3600):
    return _orig_run_vipe_slam(
        images_dir, output_dir, variant=variant,
        gt_intrinsics_4d=gt_intrinsics_4d,
        vipe_env=vipe_env, seq_name=seq_name, timeout=timeout,
    )


_vw.run_vipe_slam = _patched_run_vipe_slam

# ── Load HandFlow's demo.py directly via importlib ──────────────────────────
# (avoids "from scripts import demo" which would collide with this project's
#  own scripts/ directory in sys.path)
_demo_path = _HANDFLOW_ROOT / "scripts" / "demo.py"
_spec = importlib.util.spec_from_file_location("_handflow_demo", _demo_path)
_demo = importlib.util.module_from_spec(_spec)
sys.modules["_handflow_demo"] = _demo
_spec.loader.exec_module(_demo)

if __name__ == "__main__":
    # Strip --vipe_env and its value from sys.argv — demo.py doesn't
    # recognise it, but the monkey-patch above already wired the correct
    # default into run_vipe_slam.
    _clean = []
    _skip = False
    for a in sys.argv:
        if _skip:
            _skip = False
            continue
        if a == "--vipe_env":
            _skip = True
            continue
        _clean.append(a)
    sys.argv = _clean
    _demo.main()
