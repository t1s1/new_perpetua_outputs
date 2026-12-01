"""
DEMO MODE (bench): moves the lean and both knees through the rhythm the trained policy uses when it is
pumping a full swing, slowed down, for a short time -- so people can SEE what the robot does. It does not
use the IMU or the policy, and does not need the swing to be moving.

    python3 demo.py                      # 30 s, one cycle every 6 s, 80% of the full motion
    python3 demo.py 60                   # 60 s
    python3 demo.py 30 8 0.6             # 30 s, 8 s per cycle (slower), 60% of the motion (gentler)
    python3 demo.py 30 6 1.0             # the full motion range of the real thing (knees go almost end to end)

Arguments: seconds (default 30), period in seconds per cycle (default 6.0; the real swing period is about 3.3 s),
amp (default 0.8; 1.0 = the real pattern, smaller = gentler, scaled about each joint's average).

What it does: gently moves to the zero pose, eases the motion in over ~4 s, runs, eases out, returns to zero,
holds 2 s, then relaxes the servos (torso drops onto the cord stop / bench stop). Ctrl+C relaxes immediately.
KEEP HANDS CLEAR: the knees can swing nearly 130 deg and the torso about 65 deg.

The pattern is one cycle of the sim's steady-state commands (policy.npz, rope 2.25 m, same smoothing and speed limits
as the Pi code), averaged over ~60 swings and sampled at 100 points per cycle (made with sim_test.py DUMP=...).
"""
import os
import signal
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ensure_venv
ensure_venv.ensure("scservo_sdk")
import config as C
import swing_core as S
from hardware import BusError, REG_TEMP, ServoBus

IDS = [C.ID_LEAN, C.ID_KNEE_A, C.ID_KNEE_B]
DT = 1.0 / C.CONTROL_HZ
RAMP_S = 4.0                       # ease-in / ease-out time
REAL_PERIOD_S = 3.26              # swing period the pattern was recorded at

# one cycle of the commanded joint angles (sim degrees), 100 samples, phase 0 = swing passing zero going forward
LEAN = [
    12.8, 15.2, 18.4, 21.7, 25.4, 28.6, 31.1, 32.6, 33.1, 32.8,
    32.4, 31.9, 31.0, 29.9, 28.7, 27.8, 27.9, 29.5, 31.6, 32.2,
    29.5, 26.1, 23.0, 20.8, 20.8, 22.6, 25.9, 28.9, 32.0, 35.0,
    36.9, 37.8, 38.0, 37.6, 36.7, 35.2, 33.0, 30.2, 26.8, 22.8,
    18.5, 14.2, 10.6, 7.6, 5.0, 2.5, 0.6, -0.9, -1.9, -2.7,
    -3.3, -3.7, -4.1, -4.3, -4.5, -4.5, -4.5, -4.3, -4.3, -4.2,
    -4.3, -4.4, -4.5, -4.6, -4.3, -3.1, -1.4, 0.1, 1.2, 3.8,
    8.9, 14.3, 19.7, 25.0, 30.4, 35.7, 41.1, 46.4, 51.8, 57.1,
    61.2, 58.9, 53.7, 48.8, 44.7, 41.7, 39.3, 37.2, 34.9, 32.5,
    29.8, 27.2, 24.5, 21.7, 18.8, 16.0, 13.9, 12.3, 11.6, 11.7,
]
KNEE = [
    83.2, 78.7, 73.5, 68.3, 63.1, 57.8, 52.6, 47.4, 42.2, 36.9,
    32.0, 27.5, 23.1, 18.9, 14.9, 11.4, 8.9, 8.2, 9.2, 12.0,
    15.9, 19.9, 23.8, 27.4, 30.9, 34.1, 30.6, 25.4, 20.2, 14.9,
    9.7, 4.5, -0.7, -5.9, -11.1, -16.0, -20.8, -25.5, -30.0, -34.5,
    -39.0, -41.7, -42.4, -42.8, -43.2, -43.4, -43.6, -42.3, -38.9, -35.2,
    -31.9, -28.8, -25.5, -21.2, -16.0, -10.8, -5.6, -0.4, 4.9, 10.1,
    15.3, 20.5, 25.8, 31.0, 36.2, 41.4, 46.6, 51.8, 56.8, 60.4,
    59.0, 54.1, 48.9, 43.7, 38.4, 33.2, 28.0, 22.8, 17.6, 12.6,
    8.4, 7.5, 12.0, 17.2, 22.3, 27.2, 31.9, 36.7, 41.7, 46.8,
    51.8, 56.7, 61.5, 66.2, 70.6, 74.5, 78.2, 81.4, 83.8, 84.9,
]


def pattern_at(phase, arr):
    a = np.asarray(arr)
    return float(np.interp(phase * len(a), np.arange(len(a) + 1), np.r_[a, a[0]]))


def main():
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
    period = float(sys.argv[2]) if len(sys.argv) > 2 else 6.0
    amp = float(sys.argv[3]) if len(sys.argv) > 3 else 0.8
    lean_mean, knee_mean = float(np.mean(LEAN)), float(np.mean(KNEE))
    pl = lean_mean + amp * (np.asarray(LEAN) - lean_mean)
    pk = knee_mean + amp * (np.asarray(KNEE) - knee_mean)

    def spd(a):
        return float(np.max(np.abs(np.diff(np.r_[a, a[0]]))) / (period / len(a)))

    print(f"demo: {seconds:.0f} s, {period:.1f} s per cycle, amplitude {amp:.0%}; lean {pl.min():.0f}..{pl.max():.0f} deg "
          f"(peak {spd(pl):.0f} deg/s), knees {pk.min():.0f}..{pk.max():.0f} deg (peak {spd(pk):.0f} deg/s)")
    if spd(pk) > 160 or spd(pl) > 160:
        print("  note: faster than the servos can follow at their torque limits; use a longer period or a smaller amp")
    tau = C.TARGET_TAU_S * period / REAL_PERIOD_S          # same easing shape as the real run, scaled with the slowdown
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    bus = ServoBus(IDS)
    try:
        for i in IDS:
            if bus.ping(i) is None:
                raise BusError(f"servo id {i} does not answer")
        for i in IDS:
            bus.torque(i, False)
            bus.set_torque_limit(i, C.TORQUE_LIMIT_LEAN if i == C.ID_LEAN else C.TORQUE_LIMIT_KNEE)
        bus.write_goals(bus.read_positions(), 400, 20)           # goal = where it is, so torque-on doesn't jump
        for i in IDS:
            bus.torque(i, True)
        zero = {C.ID_LEAN: S.lean_deg_to_raw(0.0), C.ID_KNEE_A: S.knee_deg_to_raw(0.0), C.ID_KNEE_B: S.knee_deg_to_raw(0.0)}
        print("moving to zero pose (hands clear; keep one near the torso) ...")
        bus.write_goals(zero, 400, 20)
        t0 = time.time()
        while time.time() - t0 < 10.0:
            p = bus.read_positions()
            if all(abs(p[i] - zero[i]) < 12 for i in IDS):
                break
            time.sleep(0.1)
        else:
            raise BusError(f"did not reach zero pose in 10 s: at {p}, wanted {zero}")
        time.sleep(1.0)
        print("running ...")
        cur = [0.0, 0.0]                                          # lean, knee (filtered)
        k, last_print = 0, -10.0
        tstart = time.perf_counter()
        total = seconds + 2.0                                     # + 2 s hold at zero at the end
        while True:
            t = k * DT
            if t > total:
                break
            wait = tstart + t - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            if t < seconds:
                s = min(1.0, t / RAMP_S, (seconds - t) / RAMP_S)  # 0..1..0 easing envelope
                e = s * s * (3 - 2 * s)
            else:
                e = 0.0
            ph = (t % period) / period
            tl = e * pattern_at(ph, pl)                           # blends from the zero pose (0) into the pattern
            tk = e * pattern_at(ph, pk)
            a = DT / (tau + DT)
            cur[0] += (tl - cur[0]) * a
            cur[1] += (tk - cur[1]) * a
            lean = float(np.clip(cur[0], max(C.LEAN_RANGE_DEG[0], C.LEAN_CMD_MIN_DEG), min(C.LEAN_RANGE_DEG[1], C.LEAN_CMD_MAX_DEG)))
            knee = float(np.clip(cur[1], C.KNEE_RANGE_DEG[0], C.KNEE_RANGE_DEG[1]))
            bus.write_goals({C.ID_LEAN: S.lean_deg_to_raw(lean), C.ID_KNEE_A: S.knee_deg_to_raw(knee),
                             C.ID_KNEE_B: S.knee_deg_to_raw(knee)}, C.SERVO_SPEED, C.SERVO_ACC)
            if t - last_print > 5.0:
                last_print = t
                temps = {i: bus.read1(i, REG_TEMP) for i in IDS}
                print(f"  t={t:5.1f}s  lean {lean:+5.1f}  knee {knee:+5.1f}  temps {temps}")
                if max(temps.values()) > 60:
                    raise BusError("a servo is over 60 C")
            k += 1
        print("done.")
    except KeyboardInterrupt:
        print("\nCtrl+C")
    except BusError as e:
        print("STOP:", e)
    finally:
        print("relaxing all servos")
        bus.relax_all()
        bus.close()


if __name__ == "__main__":
    main()
