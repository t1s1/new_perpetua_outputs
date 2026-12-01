"""
Run the deployed pipeline (same as investigate_mass_combinations.py) on the user's REAL planned
mass sets from "Perpetua size and weight.xlsx", to see whether they correlate with the sim.

Mapping to the sim's elements: seat = swing seat + lap (the rigid seat/upper-leg unit),
leg = legs and feet, torso, head, rope = rope + cable. Only the five masses are varied
(centers of mass, lever arms and servo behavior are not modeled by this check).

    python3 investigate_planned_masses.py round1 | round2 | mid | all
"""
import os
import sys

import investigate_mass_combinations as M

PIECE = 0.029
RHO = 0.009714                      # kg/cm of extrusion
NAKED = dict(rope=float(os.environ.get("ROPE_KG", "0.688")), seat=0.4 + 0.79, torso=48 * RHO, head=15 * RHO, leg=72 * RHO)


def masses(seat_pcs, torso_pcs, head_pcs, leg_pcs):
    return dict(rope_mass=NAKED["rope"], seat_mass=NAKED["seat"] + seat_pcs * PIECE,
                torso_mass=NAKED["torso"] + torso_pcs * PIECE, head_mass=NAKED["head"] + head_pcs * PIECE,
                leg_mass=NAKED["leg"] + leg_pcs * PIECE)


SETS = {
    "round1": masses(0, 60, 2, 48),        # what has been tested so far (seat locked, no lead)
    "round2": masses(26, 62, 2, 52),       # sheet's full plan
    "mid": masses(15, 79, 10, 36),         # mid-point of the trained ranges, 140 pcs
    "allin": masses(0, 79, 10, 55),        # seat bare, all 144 pcs: torso/head mid, legs heavy
}

# Leg weight position along the shin, metres from the knee (sim default 0.30 = end-loaded).
# Usage: LEG_POS=0.225 python3 investigate_planned_masses.py allin
LEG_POS = float(os.environ.get("LEG_POS", "0.30"))
_OLD = 'size="0.05" pos="0 0 -0.30"'
assert M.BASE.count(_OLD) == 1
M.BASE = M.BASE.replace(_OLD, f'size="0.05" pos="0 0 -{LEG_POS:.3f}"')

# Torso mass center along the torso, metres from the hip (sim default 0.19 = middle of the 0.38 m capsule).
# A lower value moves the torso's mass toward the hip (shortens the capsule, keeps its mass and the head position).
# Usage: TORSO_C=0.13 python3 investigate_planned_masses.py lowhead
TORSO_C = float(os.environ.get("TORSO_C", "0.19"))
_OLDT = 'fromto="0 0 0  0 0 0.38" size="0.05"'
assert M.BASE.count(_OLDT) == 1
_NEWT = f'fromto="0 0 0  0 0 {2 * TORSO_C:.3f}"'
M.BASE = M.BASE.replace('fromto="0 0 0  0 0 0.38"', _NEWT)
M.swing_env._MASS_ANCHORS["torso_mass"] = _NEWT      # the mass override finds the geom by this text
SETS["lowhead"] = masses(15, 79, 6, 36)        # mid plan with the head cut to 6 pcs (0.32 kg)

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for k, m in SETS.items():
        if which in (k, "all"):
            M.show(f"{k}@{LEG_POS:.3f}", m)
