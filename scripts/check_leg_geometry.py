"""Kinematic check of knee direction x (stance height, swing clearance) envelope.

For each asset (knee-forward, knee-backward, knee-inward default), its front-left and hind-left leg and each
(h, c, x) grid point:
  * IK feasibility inside the asset's hip/knee joint ranges and leg reach;
  * stance knee clearance: lowest point of the knee capsule above the ground under the stance foot;
  * knee lead: horizontal distance of the knee AHEAD of the foot (positive = knee meets a riser first).
The IK/FK pair is cross-checked against MuJoCo forward kinematics at several poses."""
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from legged_gym.envs.base.cpg import inverse_kinematics
from legged_gym.envs.mini_cheetah.mini_cheetah import asset_knee_sign

ASSETS = {'knee_forward': 'resources/robots/mini_cheetah/mini_cheetah.xml',
          'knee_backward': 'resources/robots/mini_cheetah/mini_cheetah_knee_backward.xml',
          'knee_inward': 'resources/robots/mini_cheetah/mini_cheetah_knee_inward.xml'}
LEGS = {'front': (1, 'fl', 'front_left'), 'hind': (3, 'hl', 'hind_left')}  # IK index, joint tag, body/site tag
L1, L2, L3 = 0.062, 0.209, 0.18
FOOT_R, KNEE_R = 0.0175, 0.018
HEIGHTS = np.round(np.arange(0.20, 0.3401, 0.02), 3)
CLEARANCES = np.round(np.arange(0.0, 0.1201, 0.02), 3)
XS = np.round(np.arange(-0.10, 0.1001, 0.02), 3)
OUT = Path('results/leg_geometry/report.json')


def ranges(path, tag):
    m = mujoco.MjModel.from_xml_path(path)
    return (m.joint(f'abduct_{tag}_to_thigh_{tag}_j').range.tolist(), m.joint(f'thigh_{tag}_to_knee_{tag}_j').range.tolist())


def solve(x, z, signs, leg):
    feet = np.zeros((1, 4, 3))
    feet[0, :, 0], feet[0, :, 1], feet[0, :, 2] = x, np.array([-1, 1, -1, 1]) * L1, z
    q = inverse_kinematics(feet, (L1, L2, L3), knee_sign=signs).reshape(4, 3)[LEGS[leg][0]]
    hip, knee = q[1], q[2]
    knee_xz = np.array([L2 * np.sin(hip), -L2 * np.cos(hip)])
    foot_xz = knee_xz + L3 * np.array([np.sin(hip + knee), -np.cos(hip + knee)])
    return q, knee_xz, foot_xz


def mujoco_check(path, signs, leg):
    m = mujoco.MjModel.from_xml_path(path)
    d = mujoco.MjData(m)
    adr = {m.joint(i).name: m.jnt_qposadr[i] for i in range(m.njnt)}
    worst = 0.0
    for x, z in ((0, -0.28), (-0.08, -0.26), (0.08, -0.22), (0.1, -0.32)):
        q, knee_xz, foot_xz = solve(x, z, signs, leg)
        _, t, b = LEGS[leg]
        d.qpos[:] = 0
        for j, n in enumerate((f'torso_to_abduct_{t}_j', f'abduct_{t}_to_thigh_{t}_j', f'thigh_{t}_to_knee_{t}_j')):
            d.qpos[adr[n]] = q[j]
        mujoco.mj_forward(m, d)
        hip_w = d.xpos[m.body(f'thigh_{t}').id]
        knee_w, foot_w = d.xpos[m.body(f'lower_leg_{b}').id], d.site_xpos[m.site(f'foot_{b}').id]
        worst = max(worst, abs(foot_w[0] - hip_w[0] - x), abs(foot_w[0] - hip_w[0] - foot_xz[0]),
                    abs(knee_w[0] - hip_w[0] - knee_xz[0]))
    if worst > 2e-3:
        raise RuntimeError(f'IK/FK disagree with MuJoCo by {worst:.4f} m for {path}')
    return worst


def analyze(path, leg):
    signs = asset_knee_sign(str(Path(path).relative_to('resources/robots')))
    (hip_lo, hip_hi), (knee_lo, knee_hi) = ranges(path, LEGS[leg][1])
    rows = []
    for h in HEIGHTS:
        for c in CLEARANCES:
            for x in XS:
                for phase, z in (('stance', -h), ('swing_peak', -h + c)):
                    if phase == 'swing_peak' and c == 0:
                        continue
                    q, knee_xz, foot_xz = solve(x, z, signs, leg)
                    reach = abs(np.hypot(foot_xz[0] - x, foot_xz[1] - z)) < 1e-6
                    limits = hip_lo <= q[1] <= hip_hi and knee_lo <= q[2] <= knee_hi
                    ground = -h - FOOT_R  # stance ground (swing foot is above it)
                    rows.append(dict(h=float(h), c=float(c), x=float(x), phase=phase, feasible=bool(reach and limits),
                                     knee_clearance=float(knee_xz[1] - KNEE_R - ground),
                                     knee_lead=float(knee_xz[0] - foot_xz[0]), hip=float(q[1]), knee=float(q[2])))
    stance = [r for r in rows if r['phase'] == 'stance' and r['c'] == 0]
    by_h = {f'{h:.2f}': dict(
        min_stance_knee_clearance=min(r['knee_clearance'] for r in stance if r['h'] == h),
        max_knee_lead=max(r['knee_lead'] for r in stance if r['h'] == h),
        feasible_fraction=float(np.mean([r['feasible'] for r in rows if r['h'] == h]))) for h in HEIGHTS}
    swing = [r for r in rows if r['phase'] == 'swing_peak']
    by_c = {f'{c:.2f}': dict(max_knee_lead=max(r['knee_lead'] for r in swing if r['c'] == c),
                             feasible_fraction=float(np.mean([r['feasible'] for r in swing if r['c'] == c])))
            for c in CLEARANCES if c > 0}
    sign = int(signs[LEGS[leg][0]])
    return dict(asset=path, knee_sign=sign, mujoco_max_error_m=mujoco_check(path, signs, leg), by_height=by_h,
                by_clearance=by_c, infeasible=[r for r in rows if not r['feasible']])


def main():
    report = {f'{name}/{leg}': analyze(path, leg) for name, path in ASSETS.items() for leg in LEGS}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + '\n')
    for name, r in report.items():
        print(f"\n== {name} (knee_sign {r['knee_sign']:+d}, MuJoCo FK error {r['mujoco_max_error_m']:.1e} m)")
        print(' h     stance knee clearance(min)  knee lead(max)  feasible')
        for h, v in r['by_height'].items():
            print(f" {h}  {v['min_stance_knee_clearance']:+.3f}                      {v['max_knee_lead']:+.3f}          "
                  f"{v['feasible_fraction']:.2f}")
        print(' c     swing knee lead(max)  feasible')
        for c, v in r['by_clearance'].items():
            print(f" {c}  {v['max_knee_lead']:+.3f}                {v['feasible_fraction']:.2f}")
        bad = r['infeasible']
        if bad:
            print(f" infeasible points: {len(bad)}, e.g. {[(b['h'], b['c'], b['x'], b['phase']) for b in bad[:4]]}")
    print(f'Report: {OUT}')


if __name__ == '__main__':
    main()
