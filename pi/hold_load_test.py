"""
How hard does a servo work to hold a pose? Moves ONE servo slowly through the angles you list (sim degrees),
holds each for a couple of seconds, and prints the servo's own reported load (percent of its maximum drive),
supply voltage seen at the servo, temperature, and the position error. Aborts and relaxes if the servo stalls
(error stays > 8 deg), gets hot (> 60 C), or you press Ctrl+C. Applies the config torque limit first.

    python3 hold_load_test.py lean 0 20 40 60
    python3 hold_load_test.py knee 0 30 60
    python3 hold_load_test.py lean 0 80 hold=60   # then keep holding 80 deg for 60 s, printing live voltage/load (time for meter work)

SUPPORT THE TORSO / LEG BY HAND at the first angle when you start: it begins by holding wherever the joint is
(no jump) and then moves to the first angle you list. Untested on hardware; the load register (address 60,
0.1% units, bit 10 = direction) is community-documented.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ensure_venv
ensure_venv.ensure("scservo_sdk")
import config as C
import swing_core as S
from hardware import REG_TEMP, REG_VOLTAGE, ServoBus

REG_LOAD = 60
joint = sys.argv[1]
hold_s = 0.0
angles = []
for a in sys.argv[2:]:
    if a.startswith("hold="):
        hold_s = float(a[5:])        # keep holding the last angle this long, printing live voltage/load (for multimeter work)
    else:
        angles.append(float(a))
sid = C.ID_LEAN if joint == "lean" else (C.ID_KNEE_B if joint == "kneeB" else C.ID_KNEE_A)
to_raw = S.lean_deg_to_raw if joint == "lean" else S.knee_deg_to_raw
to_deg = S.raw_to_lean_deg if joint == "lean" else S.raw_to_knee_deg
cap = C.TORQUE_LIMIT_LEAN if joint == "lean" else C.TORQUE_LIMIT_KNEE
bus = ServoBus([sid])
try:
    bus.set_torque_limit(sid, cap)
    print(f"servo {sid}, torque limit {bus.read2(sid, 48)} (of 1000)")
    bus.write_goals(bus.read_positions(), 300, 10)       # hold where it is
    bus.torque(sid, True)
    print("angle  actual   error   load%   direction   volts   temp")
    SAG_OK_DEG = 8.0                      # holding within this many degrees of the target is "held with sag", not a stall
    MOVE_SPEED = 300                     # steps/s used for the approach (about 26 deg/s)
    for ang in angles:
        start = to_deg(bus.read_positions()[sid])
        bus.write_goals({sid: to_raw(ang)}, MOVE_SPEED, 10)
        timeout = abs(ang - start) / (MOVE_SPEED / C.COUNTS_PER_DEG) * 1.5 + 3.0   # time the move should need, plus margin
        t0, last_pos, last_move_t, stalled = time.time(), start, time.time(), False
        while True:
            time.sleep(0.1)
            pos = to_deg(bus.read_positions()[sid])
            if abs(pos - last_pos) > 1.0:                       # still moving: reset the "no progress" timer
                last_pos, last_move_t = pos, time.time()
            if abs(pos - ang) < 2.0 and time.time() - t0 > 0.5:
                break
            # A held sag of up to ~8 deg is normal for a heavy torso (the servo's position loop needs some error to
            # produce torque); a real stall (Nov 2026, 7.5 V) stopped 16 deg short. So only flag beyond SAG_OK_DEG.
            if time.time() - last_move_t > 1.5 and abs(pos - ang) > SAG_OK_DEG:
                stalled = True; break                           # not moving AND far from the target
            if time.time() - t0 > timeout:
                stalled = abs(pos - ang) > SAG_OK_DEG; break
        time.sleep(1.5)                                         # settle, then read
        pos = to_deg(bus.read_positions()[sid])
        load = bus.read2(sid, REG_LOAD)
        volts, temp = bus.read1(sid, REG_VOLTAGE) / 10, bus.read1(sid, REG_TEMP)
        err = pos - ang
        print(f"{ang:+5.0f}  {pos:+6.1f}  {err:+6.1f}  {(load & 0x3FF) / 10:6.1f}  {'one way' if load & 0x400 else 'other way':>10s}  {volts:5.1f}  {temp:4d}", flush=True)
        if stalled:
            print("STALLED: the servo stopped short of the angle -- stopping and relaxing."); break
        if temp > 60:
            print("HOT: stopping and relaxing."); break
    if hold_s and not stalled:
        print(f"\nholding {angles[-1]:+.0f} deg for {hold_s:.0f} s -- measure with your meter now (Ctrl+C to stop)")
        print("  time   load%   volts  lowest   temp")
        t0, vmin = time.time(), 99.0
        while time.time() - t0 < hold_s:
            load = bus.read2(sid, REG_LOAD)
            v = bus.read1(sid, REG_VOLTAGE) / 10
            vmin = min(vmin, v)
            temp_now = bus.read1(sid, REG_TEMP)
            print(f"  {time.time() - t0:4.0f}s  {(load & 0x3FF) / 10:5.1f}   {v:4.1f}   {vmin:4.1f}   {temp_now:3d}", flush=True)
            if temp_now > 60:
                print("HOT: stopping and relaxing."); break
            time.sleep(0.5)
except KeyboardInterrupt:
    print()
finally:
    bus.relax_all()
    bus.close()
