"""
Hold the lean and both knees at the zero pose (torque ON, the configured torque limits) until Ctrl+C,
then relax them. For bench/swing tests where a floppy torso and legs get in the way, e.g. checking the
gyro angle against marks: run `mpu6050_check.py angle` in one terminal and this in another.

    python3 hold_zero.py

Keep a hand on the torso when it starts: if the torso is resting on the cord stop (past 90 deg) the servo
will lift it to vertical (same gentle move as run_swing.py's start). Ctrl+C, closing the terminal, or
`kill` relaxes all three servos (the torso then drops onto the cord stop). Nothing here pumps the swing.
"""
import os
import signal
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ensure_venv
ensure_venv.ensure("scservo_sdk")
import config as C
import swing_core as S
from hardware import BusError, REG_TEMP, REG_VOLTAGE, ServoBus

IDS = [C.ID_LEAN, C.ID_KNEE_A, C.ID_KNEE_B]
SPEED, ACC = 400, 20                      # same gentle move as run_swing.py's start-up


def main():
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    bus = ServoBus(IDS)
    try:
        for i in IDS:
            if bus.ping(i) is None:
                raise BusError(f"servo id {i} does not answer")
        print("positions now:", bus.read_positions())
        for i in IDS:
            bus.torque(i, False)
            bus.set_torque_limit(i, C.TORQUE_LIMIT_LEAN if i == C.ID_LEAN else C.TORQUE_LIMIT_KNEE)
        bus.write_goals(bus.read_positions(), SPEED, ACC)         # goal = where it is, so torque-on doesn't jump
        for i in IDS:
            bus.torque(i, True)
        zero = {C.ID_LEAN: S.lean_deg_to_raw(0.0), C.ID_KNEE_A: S.knee_deg_to_raw(0.0), C.ID_KNEE_B: S.knee_deg_to_raw(0.0)}
        print("moving to zero pose (hand on the torso) ...")
        bus.write_goals(zero, SPEED, ACC)
        t0 = time.time()
        while time.time() - t0 < 10.0:
            p = bus.read_positions()
            if all(abs(p[i] - zero[i]) < 12 for i in IDS):
                break
            time.sleep(0.1)
        else:
            raise BusError(f"did not reach zero pose in 10 s: at {p}, wanted {zero}")
        print("holding zero. Ctrl+C relaxes all servos (the torso will drop onto the cord stop).")
        last = 0.0
        while True:
            time.sleep(0.5)
            if time.time() - last > 10.0:
                last = time.time()
                temps = {i: bus.read1(i, REG_TEMP) for i in IDS}
                volts = bus.read1(C.ID_LEAN, REG_VOLTAGE) / 10
                print(f"  holding; temps {temps} C, supply {volts:.1f} V")
                if max(temps.values()) > 60:
                    raise BusError("a servo is over 60 C")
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
