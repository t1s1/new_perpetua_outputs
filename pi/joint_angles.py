"""
Live joint angles in the sim's degrees, read from the servos' own position sensors -- use the servos as the
inclinometer. READ ONLY: it never writes to a servo, so torque stays as it is. Run it with the servos RELAXED
and move the torso and legs by hand to find where the cord goes taut, where a stop is, where the torso rests, etc.

    python3 joint_angles.py

Shows lean (0 = vertical, + = recline), knee A and knee B (0 = shin down, + = extend), raw counts, and the
largest + / smallest - reached since you last pressed Enter (Enter = reset those, Ctrl+C = quit).

The numbers are only as good as the zero: config.py ZERO_RAW (2048) is where you set zero in MotorLab. Check
that once with a plumb line or a square against the seat; after that, every angle below is a direct reading.
"""
import os
import select
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ensure_venv
ensure_venv.ensure("scservo_sdk")
import config as C
import swing_core as S
from hardware import ServoBus

IDS = [C.ID_LEAN, C.ID_KNEE_A, C.ID_KNEE_B]


def main():
    bus = ServoBus(IDS)
    try:
        for i in IDS:
            if bus.ping(i) is None:
                print(f"servo id {i} does not answer")
                return
        print("Move the joints by hand (servos relaxed). Enter = reset the min/max, Ctrl+C = quit.\n")
        lo = [1e9, 1e9, 1e9]
        hi = [-1e9, -1e9, -1e9]
        t_print = 0.0
        while True:
            p = bus.read_positions()
            a = [S.raw_to_lean_deg(p[C.ID_LEAN]), S.raw_to_knee_deg(p[C.ID_KNEE_A]), S.raw_to_knee_deg(p[C.ID_KNEE_B])]
            for k in range(3):
                lo[k], hi[k] = min(lo[k], a[k]), max(hi[k], a[k])
            if select.select([sys.stdin], [], [], 0)[0]:
                sys.stdin.readline()
                lo, hi = [1e9] * 3, [-1e9] * 3
            if time.time() - t_print > 0.1:
                t_print = time.time()
                print(f"lean {a[0]:+6.1f} ({lo[0]:+6.1f}..{hi[0]:+6.1f})   knee A {a[1]:+6.1f} ({lo[1]:+6.1f}..{hi[1]:+6.1f})   "
                      f"knee B {a[2]:+6.1f}   raw {p[C.ID_LEAN]}/{p[C.ID_KNEE_A]}/{p[C.ID_KNEE_B]}   ", end="\r", flush=True)
            time.sleep(0.02)
    except KeyboardInterrupt:
        print()
    finally:
        bus.close()


if __name__ == "__main__":
    main()
