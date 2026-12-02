"""Frozen flat/terrain evaluation for AllGaits-family checkpoints of any obs/action width (README 39).

Each checkpoint is rebuilt from its own run_config.json (task, asset and therefore knee direction),
then walked straight (trot, 0.5 m/s, yaw 0) from a fixed start (x=y=0, heading +X) over the same
seeded tile courses used by sections 37-38. First episode per env only. Records failures with the
geoms that ended them, completion (course end x=5 m), power, forward tracking and the CPG geometry
the policy actually used. Contrasts and decisions are fixed in configs/allgaits_terrain_eval.json."""
import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from rsl_rl.models import MLPModel
from scipy.stats import binomtest

import legged_gym.envs  # noqa: F401  (registers tasks)
from legged_gym.envs.mini_cheetah.coop_config import CoopSettings
from legged_gym.utils.agent_factory import runner_config
from legged_gym.utils.coop_io import file_hash, source_hash
from legged_gym.utils.helpers import restore_run_config
from legged_gym.utils.task_registry import task_registry

CONFIG = Path('configs/allgaits_terrain_eval.json')
ROOT = Path('results/allgaits_terrain_eval')
COURSE_END = 5.0  # tiles start at x=1, course_length 4


def build(checkpoint, case, config):
    snapshot = json.loads((Path(checkpoint).parent / 'run_config.json').read_text())
    task = snapshot['task']
    cfg, train_cfg = task_registry.get_cfgs(task)
    cfg, train_cfg = deepcopy(cfg), deepcopy(train_cfg)
    restore_run_config(cfg, train_cfg, snapshot)
    cfg.env.num_envs, cfg.seed = case['num_envs'], case['seed']
    cfg.env.episode_length_s = config['seconds'] + 2
    cfg.commands.ranges = cfg.commands.limit_ranges = [[config['speed']] * 2, [0.0, 0.0], [0.0, 0.0]]
    cfg.commands.turning_mixture, cfg.commands.standing_fraction = False, 0.0
    cfg.commands.resampling_time_range = [1e6, 1e6]
    cfg.gait.name, cfg.gait.resampling_time = config['gait'], 1e6
    if case['terrain'] != 'flat':
        cfg.coop_settings = CoopSettings(terrain='irregular', terrain_height=case['height'], terrain_seed=case['seed'],
                                         course_half_width=config['course_half_width'], fixed_start=True)
        cfg.asset.contact_all_terrain = True
    base = task_registry.tasks[task][0]

    class FixedStart(base):
        def reset_idx(self, ids):
            super().reset_idx(ids)
            self.sim.qpos[np.asarray(ids, dtype=int), :2] = 0
            self.sim.qpos[np.asarray(ids, dtype=int), 3:7] = [1, 0, 0, 0]

    env = FixedStart(cfg)
    data = torch.load(checkpoint, map_location='cpu', weights_only=False)
    actor_cfg = runner_config(train_cfg)['actor'].copy()
    actor_cfg.pop('class_name')
    actor = MLPModel(env.get_observations(), {'actor': ['policy']}, 'actor', env.num_actions, **actor_cfg)
    actor.load_state_dict(data['actor_state_dict'], strict=True)
    return env, actor.as_jit().eval(), task


@torch.no_grad()
def run_case(checkpoint, case, config):
    env, policy, task = build(checkpoint, case, config)
    try:
        n = env.num_envs
        active = np.ones(n, bool)
        out = dict(failure=np.zeros(n, bool), timeout=np.zeros(n, bool), progress=np.zeros(n), lateral=np.zeros(n),
                   power=np.zeros(n), tracking=np.zeros(n), samples=np.zeros(n), height=np.zeros(n), clearance=np.zeros(n),
                   initial_height=env.cpg.height[:, 0].copy(), initial_clearance=env.cpg.clearance[:, 0].copy())
        geoms, failure_geoms = list(env.sim.nonfoot_geoms), [[] for _ in range(n)]
        obs = env.get_observations()
        steps = int(np.ceil(config['seconds'] / env.dt))
        for step in range(steps):
            if step == 0 and not np.allclose(env.sim.qpos[:, :2], 0):
                raise RuntimeError('Fixed start not applied')
            x, y = env.sim.qpos[:, 0].copy(), env.sim.qpos[:, 1].copy()
            out['progress'][active] = np.maximum(out['progress'][active], x[active])
            out['lateral'][active] = np.maximum(out['lateral'][active], np.abs(y[active]))
            if case['terrain'] != 'flat':  # tiles stop near x=6 above a 0.25 m drop: stop at the course end
                active &= x < COURSE_END
            obs, _, done, _ = env.step(policy(obs['policy']))
            done = done.numpy().astype(bool)
            measure = active & ~done & (step * env.dt >= config['warmup'])
            out['power'][measure] += env._reward_power()[measure]
            out['tracking'][measure] += np.abs(env.base_lin_vel[measure, 0] - config['speed'])
            out['height'][measure] += env.cpg.height[measure, 0]
            out['clearance'][measure] += env.cpg.clearance[measure, 0]
            out['samples'][measure] += 1
            ended = active & done
            if ended.any():
                terminated = env.terminated_buf.copy()
                force = np.linalg.norm(env._collision_history, axis=-1).max(axis=0)
                for e in np.flatnonzero(ended):
                    out['failure'][e] = terminated[e]
                    out['timeout'][e] = not terminated[e]
                    failure_geoms[e] = [g for g, f in zip(geoms, force[e]) if f > config['contact_threshold_n']
                                        and g.startswith(('body_', 'thigh_'))]
                active &= ~done
        rows = []
        for e in range(n):
            s = max(out['samples'][e], 1)
            rows.append(dict(case=case['name'], terrain=case['terrain'], env=e, failure=bool(out['failure'][e]),
                             completed=bool(case['terrain'] != 'flat' and not out['failure'][e]
                                            and out['progress'][e] >= COURSE_END),
                             progress=float(out['progress'][e]), lateral=float(out['lateral'][e]),
                             power_w=float(out['power'][e] / s), tracking_x=float(out['tracking'][e] / s),
                             height=float(out['height'][e] / s), clearance=float(out['clearance'][e] / s),
                             initial_height=float(out['initial_height'][e]),
                             initial_clearance=float(out['initial_clearance'][e]), failure_geoms=failure_geoms[e]))
        return rows, task
    finally:
        env.close()


def cases(config):
    terrain = [dict(name=f'terrain_{s}', terrain='irregular', height=config['terrain_height'], seed=s,
                    num_envs=config['num_envs']) for s in config['terrain_seeds']]
    flat = [dict(name=f'flat_{s}', terrain='flat', height=0.0, seed=s, num_envs=config['num_envs'])
            for s in config['flat_seeds']]
    return terrain + flat


def resolve(pattern):
    """Training run folders are timestamped; a config entry may be a glob that must match exactly one file."""
    matches = sorted(Path().glob(pattern)) if any(ch in pattern for ch in '*?[') else [Path(pattern)]
    matches = [m for m in matches if m.exists()]
    if len(matches) != 1:
        raise ValueError(f'{pattern}: expected exactly one checkpoint, found {len(matches)}')
    return str(matches[0])


def collect(config, models):
    for model in models:
        checkpoint = resolve(config['models'][model])
        folder = ROOT / model
        folder.mkdir(parents=True, exist_ok=True)
        for case in cases(config):
            path = folder / f"{case['name']}.json"
            if path.exists():
                continue
            rows, task = run_case(checkpoint, case, config)
            path.write_text(json.dumps(dict(checkpoint=checkpoint, checkpoint_sha256=file_hash(checkpoint), task=task,
                                            source_sha256=source_hash(), case=case, rows=rows)) + '\n')
            t = [r for r in rows]
            print(f"{model:20} {case['name']:14} fail {sum(r['failure'] for r in t):2}/{len(t)}  done "
                  f"{sum(r['completed'] for r in t):2}  h {np.mean([r['height'] for r in t]):.3f} "
                  f"c {np.mean([r['clearance'] for r in t]):.3f}  P {np.mean([r['power_w'] for r in t]):5.1f} W", flush=True)


def load(model, config):
    return [r for case in cases(config) for r in json.loads((ROOT / model / f"{case['name']}.json").read_text())['rows']]


def summarize(rows):
    t = [r for r in rows if r['terrain'] != 'flat']
    f = [r for r in rows if r['terrain'] == 'flat']
    geoms = {}
    for r in t:
        for g in r['failure_geoms']:
            geoms[g] = geoms.get(g, 0) + 1
    mean = lambda v: float(np.mean(v)) if v else None
    return dict(terrain_episodes=len(t), failures=sum(r['failure'] for r in t), completed=sum(r['completed'] for r in t),
                mean_progress_m=mean([r['progress'] for r in t]), failure_geoms=geoms,
                terrain_height_used=mean([r['height'] for r in t]), terrain_clearance_used=mean([r['clearance'] for r in t]),
                flat_failures=sum(r['failure'] for r in f), flat_power_w=mean([r['power_w'] for r in f]),
                flat_tracking_x=mean([r['tracking_x'] for r in f]),
                flat_height_used=mean([r['height'] for r in f]), flat_clearance_used=mean([r['clearance'] for r in f]))


def bootstrap(a, b, key, config):
    names = sorted({r['case'] for r in a})
    rng = np.random.default_rng(config['bootstrap_seed'])
    by = {n: (np.mean([float(r[key]) for r in a if r['case'] == n]), np.mean([float(r[key]) for r in b if r['case'] == n]))
          for n in names}
    diffs = [np.mean([by[n][1] - by[n][0] for n in rng.choice(names, len(names))]) for _ in range(config['bootstrap'])]
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]


def contrast(a, b, config):
    a = [r for r in a if r['terrain'] != 'flat']
    b = [r for r in b if r['terrain'] != 'flat']
    if [(r['case'], r['env']) for r in a] != [(r['case'], r['env']) for r in b]:
        raise ValueError('Contrast cases differ')
    paired = all(np.isclose(x['initial_height'], y['initial_height']) for x, y in zip(a, b))
    out = dict(paired_initial_geometry=bool(paired),
               failure_rate_diff=float(np.mean([y['failure'] for y in b]) - np.mean([x['failure'] for x in a])),
               failure_rate_diff_ci95=bootstrap(a, b, 'failure', config),
               completed_rate_diff=float(np.mean([y['completed'] for y in b]) - np.mean([x['completed'] for x in a])),
               completed_rate_diff_ci95=bootstrap(a, b, 'completed', config))
    if paired:  # same seeds and same initial geometry -> exact McNemar on first-episode failure
        gained = sum(y['failure'] and not x['failure'] for x, y in zip(a, b))
        lost = sum(x['failure'] and not y['failure'] for x, y in zip(a, b))
        out['mcnemar_fewer_failures_p'] = binomtest(gained, gained + lost, .5, alternative='less').pvalue if gained + lost else 1.0
    return out


def decide(summary, contrasts, config):
    d, out = config['decision'], {}
    for model, s in summary.items():
        out.setdefault('flat_ok', {})[model] = bool(s['flat_failures'] == 0 and s['flat_tracking_x'] <= d['flat_tracking_max'])
    for k in d.get('knee_contrasts', ['knee_direction']):  # second side vs first side
        c = contrasts.get(k)
        if c:
            fewer = c['failure_rate_diff_ci95'][1] < 0 and c.get('mcnemar_fewer_failures_p', 0) < d['alpha']
            done = c['completed_rate_diff_ci95']
            out[k] = dict(fewer_failures=bool(fewer), more_completed=done[0] > 0, fewer_completed=done[1] < 0)
    c = contrasts.get('geometry_action')
    if c:
        a, b = summary[config['contrasts']['geometry_action'][0]], summary[config['contrasts']['geometry_action'][1]]
        out['geometry_action'] = dict(
            flat_power_ratio=b['flat_power_w'] / a['flat_power_w'],
            terrain_failure_diff_ci95=c['failure_rate_diff_ci95'], terrain_completed_diff_ci95=c['completed_rate_diff_ci95'],
            chosen_geometry=dict(flat=[b['flat_height_used'], b['flat_clearance_used']],
                                 terrain=[b['terrain_height_used'], b['terrain_clearance_used']]),
            note='Flat-trained and memoryless: terrain numbers are transfer, not terrain-adaptive geometry.')
    return out


def analyze(config, models):
    data = {m: load(m, config) for m in models}
    summary = {m: summarize(v) for m, v in data.items()}
    def side(names):  # a list pools training seeds; each (model, terrain seed) stays its own bootstrap cluster
        names = [names] if isinstance(names, str) else names
        return None if any(n not in data for n in names) else [
            dict(r, case=f"{i}:{r['case']}") if len(names) > 1 else r for i, n in enumerate(names) for r in data[n]]
    contrasts = {}
    for k, (a, b) in config['contrasts'].items():
        a, b = side(a), side(b)
        if a and b:
            contrasts[k] = contrast(a, b, config)
    decisions = decide(summary, contrasts, config)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / 'report.json').write_text(json.dumps(dict(config=config, source_sha256=source_hash(),
                                                      driver_sha256=file_hash(__file__), summary=summary,
                                                      contrasts=contrasts, decisions=decisions), indent=2) + '\n')
    print(f"\n{'model':20} {'fail':>4} {'done':>4} {'prog':>5} {'h/c terrain':>12} {'flatP':>6} {'flatX':>6} {'h/c flat':>12}  failure geoms")
    for m, s in summary.items():
        print(f"{m:20} {s['failures']:4} {s['completed']:4} {s['mean_progress_m']:5.2f} "
              f"{s['terrain_height_used']:.3f}/{s['terrain_clearance_used']:.3f} {s['flat_power_w']:6.1f} "
              f"{s['flat_tracking_x']:6.3f} {s['flat_height_used']:.3f}/{s['flat_clearance_used']:.3f}  {s['failure_geoms']}")
    for k, c in contrasts.items():
        print(f"{k:16} dFail {c['failure_rate_diff']:+.3f} {np.round(c['failure_rate_diff_ci95'], 3).tolist()}  "
              f"dDone {c['completed_rate_diff']:+.3f} {np.round(c['completed_rate_diff_ci95'], 3).tolist()}  "
              f"McNemar p {c.get('mcnemar_fewer_failures_p', float('nan')):.3g}")
    print('Decisions:', json.dumps(decisions, indent=2))
    print(f'Report: {ROOT / "report.json"}')


def main():
    global ROOT
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', nargs='+')
    p.add_argument('--analyze-only', action='store_true')
    p.add_argument('--config', type=Path, default=CONFIG)
    p.add_argument('--out', type=Path, default=ROOT)
    args = p.parse_args()
    ROOT = args.out
    config = json.loads(args.config.read_text())
    models = args.models or [m for m, pattern in config['models'].items() if list(Path().glob(pattern))]
    if not args.analyze_only:
        collect(config, models)
    analyze(config, models)


if __name__ == '__main__':
    main()
