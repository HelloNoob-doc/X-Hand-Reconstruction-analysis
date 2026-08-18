"""Joint layout definitions and the EgoDex -> MANO joint mapping.

Canonical MANO 21-joint layout
------------------------------
This is the exact order produced by HaWoR / HaMeR's MANO forward pass
(``run_mano`` -> ``smplx.MANO(...).joints``), verified empirically:

    0   wrist
    1-4   index  MCP / PIP / DIP / TIP
    5-8   middle MCP / PIP / DIP / TIP
    9-12  pinky  MCP / PIP / DIP / TIP
    13-16 ring   MCP / PIP / DIP / TIP
    17-20 thumb  CM  / MP  / IP  / TIP

(finger order = index, middle, pinky, ring, thumb; each finger's 4 joints are
contiguous and end with the tip.)

EgoDex hand skeleton (ARKit, 25 joints per hand)
------------------------------------------------
    {side}Hand                                  -> wrist
    {side}{F}FingerMetacarpal                   -> (no MANO counterpart, skipped)
    {side}{F}FingerKnuckle                      -> MCP
    {side}{F}FingerIntermediateBase             -> PIP
    {side}{F}FingerIntermediateTip              -> DIP
    {side}{F}FingerTip                          -> TIP
  where {F} in Index / Middle / Ring / Little, and for the thumb:
    {side}ThumbKnuckle                          -> CM
    {side}ThumbIntermediateBase                 -> MP
    {side}ThumbIntermediateTip                  -> IP
    {side}ThumbTip                              -> TIP

All 21 MANO joints have a counterpart in EgoDex (EgoDex's 4 extra
metacarpal joints are unused).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NUM_MANO_JOINTS = 21

MANO_JOINTS = [
    "wrist",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "thumb_cm", "thumb_mp", "thumb_ip", "thumb_tip",
]

# MANO index -> (finger, subpart)
_FINGERS = {
    "index": "IndexFinger",
    "middle": "MiddleFinger",
    "pinky": "LittleFinger",
    "ring": "RingFinger",
}

# For the 4 long fingers: MANO subpart -> EgoDex name suffix.
_LONG_SUBPART = {
    "mcp": "Knuckle",
    "pip": "IntermediateBase",
    "dip": "IntermediateTip",
    "tip": "Tip",
}
# Thumb subpart -> EgoDex name suffix.
_THUMB_SUBPART = {
    "cm": "ThumbKnuckle",
    "mp": "ThumbIntermediateBase",
    "ip": "ThumbIntermediateTip",
    "tip": "ThumbTip",
}


def _expected_egodex_name(side: str, mano_joint_name: str) -> str:
    """Return the EgoDex transform name for a given MANO joint."""
    side = "left" if side.lower().startswith("l") else "right"
    if mano_joint_name == "wrist":
        return f"{side}Hand"
    finger, subpart = mano_joint_name.split("_")
    if finger == "thumb":
        return f"{side}{_THUMB_SUBPART[subpart]}"
    return f"{side}{_FINGERS[finger]}{_LONG_SUBPART[subpart]}"


@dataclass
class JointMap:
    """Mapping from MANO joint index to EgoDex joint array index."""

    mano_to_egodex: np.ndarray  # (21,) int, -1 if unavailable
    egodex_names: list[str]
    matched: list[str]
    missing: list[str]

    @property
    def num_matched(self) -> int:
        return int((self.mano_to_egodex >= 0).sum())


def build_joint_map(egodex_joint_names: list[str], side: str) -> JointMap:
    """Build MANO -> EgoDex index mapping for one hand.

    Args:
        egodex_joint_names: list of EgoDex transform dataset names
            (keys under ``transforms/``).
        side: 'left' or 'right'.

    Returns:
        JointMap with per-MANO-joint indices into the EgoDex joint list.
    """
    name_to_idx = {n: i for i, n in enumerate(egodex_joint_names)}
    mano_to_egodex = np.full(NUM_MANO_JOINTS, -1, dtype=np.int64)
    matched, missing = [], []

    for mano_idx, mano_name in enumerate(MANO_JOINTS):
        eg_name = _expected_egodex_name(side, mano_name)
        if eg_name in name_to_idx:
            mano_to_egodex[mano_idx] = name_to_idx[eg_name]
            matched.append(mano_name)
        else:
            missing.append(f"{mano_name}({eg_name})")

    return JointMap(
        mano_to_egodex=mano_to_egodex,
        egodex_names=list(egodex_joint_names),
        matched=matched,
        missing=missing,
    )


def sanity_check_names(egodex_joint_names: list[str]) -> dict:
    """Diagnostic: report how well the mapping covers the EgoDex skeleton."""
    report = {}
    for side in ("left", "right"):
        jm = build_joint_map(egodex_joint_names, side)
        report[side] = {"matched": jm.num_matched, "missing": jm.missing}
    return report
