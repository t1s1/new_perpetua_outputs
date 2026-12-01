"""
Run the Pi control logic (swing_core.py + config.py + policy.npz) against the
MuJoCo sim standing in for the robot, to catch conversion / sign / estimator
mistakes before any hardware is involved. Run from the PROJECT ROOT:

    python3 pi/sim_test.py [seconds] [drift 0|1] [gyro_bias_deg_per_s]

The "sensors" it feeds the controller are deliberately hardware-like: gyro =
true swing rate + a constant bias, swing angle only from integrating that
gyro, joint angles quantized to servo counts (and commands quantized the same
way), joint velocity by finite difference. Optional env vars RATE_LEAN / RATE_KNEE (deg/s) slew-limit the commands to mimic slower real servos. Compare the printed peak/steady
angle with evaluate.py's (about 74 deg peak, reward ~9-10k).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
import config as C
import swing_core as S
import swing_env
swing_env.DISTURBANCE_PROB_PER_STEP = 0.0   # real hardware has no random kicks; test from dead rest
from swing_env import SwingEnv

secs = float(sys.argv[1]) if len(sys.argv) > 1 else 200.0
C.HOLD_SECONDS = float(os.environ.get('HOLD_S', '60'))
C.DRIFT_ENABLE = bool(int(sys.argv[2])) if len(sys.argv) > 2 else True
bias_dps = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
if len(sys.argv) > 5:
    C.JOINT_VEL_EMA = float(sys.argv[5])

_xml = "swing_robot.xml"
if os.environ.get("KNEE_FORCE") or os.environ.get("LEAN_FORCE"):   # different torque caps (N*m) than the trained knee 5.4 / lean 8.1
    import tempfile
    _t = open("swing_robot.xml").read()
    for _var, _old in (("KNEE_FORCE", '-5.4 5.4'), ("LEAN_FORCE", '-8.1 8.1')):
        if os.environ.get(_var):
            assert _t.count(f'forcerange="{_old}"') == 1
            _f = os.environ[_var]
            _t = _t.replace(f'forcerange="{_old}"', f'forcerange="-{_f} {_f}"')
    with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False, dir="/tmp") as _fh:
        _fh.write(_t)
        _xml = _fh.name
env = SwingEnv(xml_path=_xml, episode_seconds=secs + 10)
obs, _ = env.reset(seed=1)
import mujoco
env.data.qvel[env.swing_dof] = 0.0       # dead rest, no seed kick
mujoco.mj_forward(env.model, env.data)
obs = env._get_obs()
dt = env.frame_skip * env.model.opt.timestep
assert abs(dt - 1.0 / C.CONTROL_HZ) < 1e-9, (dt, C.CONTROL_HZ)

pol = S.Policy(os.path.join(os.path.dirname(__file__), "policy.npz"))
est = S.SwingEstimator()
ctl = S.SwingController(pol, est, dt, seed=3)
true_bias = np.deg2rad(bias_dps)
est.bias = true_bias - np.deg2rad(float(os.environ.get('RESID_DPS', '0')))           # as if a perfect still-hang calibration; residual drift is not modeled here

EXACT = len(sys.argv) > 4 and sys.argv[4] == 'exact'
RATE_LEAN = float(os.environ.get('RATE_LEAN', '0'))   # deg/s servo speed limit (0 = unlimited)
RATE_KNEE = float(os.environ.get('RATE_KNEE', '0'))
ACC_LEAN = float(os.environ.get('ACC_LEAN', '0'))     # deg/s^2 servo acceleration limit (servo ACC register x 100 / 11.378); 0 = none
ACC_KNEE = float(os.environ.get('ACC_KNEE', '0'))
TAU = float(os.environ.get('TAU', '0'))               # s, first-order smoothing of the commanded targets; 0 = none
LEAN_CLIP = float(os.environ.get('LEAN_CLIP', '1000'))   # deg: ceiling on the commanded lean (e.g. 77 so the torso stays clear of the cord stop)
LEAN_MIN = float(os.environ.get('LEAN_MIN', '-1000'))     # deg: floor on the commanded lean (a forward stop at this angle)
LEAN_OFF = float(os.environ.get('LEAN_OFF', '0'))    # deg: the servo's "0" is really this far from the sim's vertical (+ = more reclined)
lean_log = []
dump_cmd = []                                            # (lean, knee) commands per step; saved if DUMP=<file.npz> (used by make_demo_pattern.py)
lean_pos = knee_pos = lean_v = knee_v = lean_f = knee_f = 0.0
lean_rng, knee_rng = C.LEAN_RANGE_DEG, C.KNEE_RANGE_DEG
peak = 0.0
tr = []
err = []
for k in range(int(secs / dt)):
    gyro = obs[1] + true_bias
    true_now = obs[0]
    lean_raw = S.lean_deg_to_raw(np.rad2deg(obs[2]))       # what a servo would report (quantized)
    knee_raw = S.knee_deg_to_raw(np.rad2deg(obs[4]))
    if EXACT:
        est.angle = obs[0]; est._prev_rate = obs[1] + true_bias - est.bias
    out = ctl.step(gyro, S.raw_to_lean_deg(lean_raw) - LEAN_OFF, S.raw_to_knee_deg(knee_raw), S.raw_to_knee_deg(knee_raw))
    lean_cmd = S.raw_to_lean_deg(S.lean_deg_to_raw(out["lean"]))
    knee_cmd = 0.5 * (S.raw_to_knee_deg(S.knee_deg_to_raw(out["knee_a"])) + S.raw_to_knee_deg(S.knee_deg_to_raw(out["knee_b"])))
    if TAU:                                              # first-order smoothing of the commanded targets
        lean_f += (lean_cmd - lean_f) * dt / (TAU + dt); knee_f += (knee_cmd - knee_f) * dt / (TAU + dt)
        lean_cmd, knee_cmd = lean_f, knee_f
    if ACC_LEAN:                                         # servo trapezoid profile: speed limit RATE, accel limit ACC (deg/s^2)
        e = lean_cmd - lean_pos
        v_des = np.sign(e) * min(RATE_LEAN or 1e9, (2 * ACC_LEAN * abs(e)) ** 0.5)
        lean_v += float(np.clip(v_des - lean_v, -ACC_LEAN * dt, ACC_LEAN * dt)); lean_pos += lean_v * dt; lean_cmd = lean_pos
    elif RATE_LEAN:
        lean_pos += float(np.clip(lean_cmd - lean_pos, -RATE_LEAN * dt, RATE_LEAN * dt)); lean_cmd = lean_pos
    if ACC_KNEE:
        e = knee_cmd - knee_pos
        v_des = np.sign(e) * min(RATE_KNEE or 1e9, (2 * ACC_KNEE * abs(e)) ** 0.5)
        knee_v += float(np.clip(v_des - knee_v, -ACC_KNEE * dt, ACC_KNEE * dt)); knee_pos += knee_v * dt; knee_cmd = knee_pos
    elif RATE_KNEE:
        knee_pos += float(np.clip(knee_cmd - knee_pos, -RATE_KNEE * dt, RATE_KNEE * dt)); knee_cmd = knee_pos
    lean_log.append(lean_cmd)
    lean_cmd = max(min(lean_cmd, LEAN_CLIP), LEAN_MIN)                                     # software ceiling on the commanded lean (keeps the policy's mapping)
    lean_cmd = float(np.clip(lean_cmd + LEAN_OFF, lean_rng[0], lean_rng[1]))   # real torso = indicated angle + LEAN_OFF
    dump_cmd.append((lean_cmd, knee_cmd))
    a = np.array([2 * (lean_cmd - lean_rng[0]) / (lean_rng[1] - lean_rng[0]) - 1,
                  2 * (knee_cmd - knee_rng[0]) / (knee_rng[1] - knee_rng[0]) - 1], dtype=np.float32)
    err.append(np.rad2deg(est.angle) - np.rad2deg(true_now))
    obs, r, term, trunc, info = env.step(a)
    ang = info["swing_angle_deg"]
    tr.append(ang)
    if k % 3000 == 0 or (out['mode'] == 'POLICY' and 'tb' not in globals()):
        if out['mode'] == 'POLICY' and 'tb' not in globals():
            tb = k * dt; print(f'  handover to policy at t={tb:.0f} s')
    peak = max(peak, abs(ang))
    if ctl.finished:
        print(f'  hold complete -> would go PASSIVE at t={k*dt:.0f} s (held {out["hold_s"]:.0f} s)'); break
    if term or trunc:
        print("episode ended early at t=%.0fs" % (k * dt)); break
tr = np.array(tr)
if os.environ.get("DUMP"):
    np.savez(os.environ["DUMP"], cmd=np.array(dump_cmd), swing=tr, dt=dt)
_ll = np.array(lean_log)
_n = len(_ll)
print(f"commanded lean (policy side, before any clip): max {_ll.max():.1f}, 99.9th pct {np.percentile(_ll, 99.9):.1f}, 99th {np.percentile(_ll, 99):.1f}, "
      f"fraction of time above 70: {100 * (_ll > 70).mean():.2f}%, above 78: {100 * (_ll > 78).mean():.2f}% "
      f"(last half: max {_ll[_n // 2:].max():.1f})")
_t55 = next((i * dt for i in range(len(tr)) if abs(tr[i]) >= 55.0), None)
print(f"time to first reach 55 deg: {'never' if _t55 is None else f'{_t55:.0f} s'}")
print(f"drift={'on' if C.DRIFT_ENABLE else 'off'}  gyro bias={bias_dps} deg/s  ->  peak {peak:.1f} deg, "
      f"mean |angle| over last 60 s {np.abs(tr[-int(60/dt):]).mean():.1f}, "
      f"estimator error vs true angle: max |err| {np.abs(err).max():.2f} deg, end {err[-1]:+.2f} deg")
