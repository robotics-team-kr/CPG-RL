import json
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
from tensordict import TensorDict

from legged_gym.envs import task_registry
from legged_gym.envs.base.cpg import inverse_kinematics
from legged_gym.envs.go2.config import Go2BaseCfg
from legged_gym.scripts import evaluate
from legged_gym.sim.mujoco_batch import load_model
from legged_gym.sim.terrain import Terrain
from legged_gym.utils.split_model import SplitMLPModel


def base_cfg(num_envs=4, **terrain):
    cfg, _ = task_registry.get_cfgs("go2_base")
    cfg.env.num_envs, cfg.sim.nthread = num_envs, 1
    for key, value in terrain.items():
        setattr(cfg.terrain, key, value)
    return cfg


def test_inverse_kinematics_matches_mujoco_forward_kinematics():
    cfg = Go2BaseCfg()
    model = load_model(cfg, Terrain(SimpleNamespace(mesh_type="plane")))
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)
    feet = np.stack(
        (
            rng.uniform(-0.15, 0.15, (50, 4)),
            np.array([-1, 1, -1, 1]) * 0.0955 + rng.uniform(-0.05, 0.05, (50, 4)),
            rng.uniform(-0.36, -0.15, (50, 4)),
        ),
        axis=-1,
    )
    joints = inverse_kinematics(feet, cfg.cpg.link_lengths)
    address = [model.joint(name).qposadr[0] for name in cfg.asset.joint_names]
    for target, q in zip(feet, joints):
        data.qpos[:] = 0
        data.qpos[3] = 1
        data.qpos[address] = q
        mujoco.mj_kinematics(model, data)
        for leg, site in enumerate(cfg.asset.foot_sites):
            actual = data.site_xpos[model.site(site).id] - data.xpos[model.body(f"{site}_hip").id]
            np.testing.assert_allclose(actual, target[leg], atol=1e-9)


def test_map_differs_from_ground_only_on_evaluation_terrains():
    cfg = base_cfg().terrain
    cfg.types = ["stairs", "collapse", "phantom"]
    terrain = Terrain(cfg)
    border = round(cfg.border_size / cfg.horizontal_scale)
    for index, kind in enumerate(cfg.types):
        rows = slice(border + index * terrain.cells, border + (index + 1) * terrain.cells)
        ground, believed = terrain.heights[rows], terrain.map_heights[rows]
        if kind == "stairs":
            np.testing.assert_array_equal(ground, believed)
        elif kind == "collapse":
            assert ground.min() < -0.05 and np.allclose(believed, 0)
        else:
            assert np.allclose(ground, 0, atol=1e-6) and believed.max() > 0.05


def test_terrain_curriculum_state_survives_a_different_environment_count():
    source = task_registry.tasks["go2_base"][0](base_cfg(num_envs=4))
    source.terrain_levels[:] = [0, 3, 5, 7]
    state = json.loads(json.dumps(source.training_state_dict()))
    source.close()
    target = task_registry.tasks["go2_base"][0](base_cfg(num_envs=6))
    target.load_training_state_dict(state)
    assert target.terrain_levels.tolist() == [0, 3, 5, 7, 0, 3]
    np.testing.assert_allclose(target.env_origins, target.terrain.origins[target.terrain_levels, target.terrain_types])
    target.close()


def test_fault_lowers_one_torque_ceiling_only_after_onset():
    cfg = base_cfg(num_envs=2, mesh_type="plane", scan_offsets=[])
    cfg.fault.joints, cfg.fault.strength, cfg.fault.onset_s = [2], 0.25, 0.2
    env = task_registry.tasks["go2_base"][0](cfg)
    nominal = env.nominal_force_range.copy()
    env.step(np.zeros((2, 10)))
    np.testing.assert_array_equal(env.force_range[0], nominal)
    for _ in range(2):
        env.step(np.zeros((2, 10)))
    expected = nominal.copy()
    expected[2] *= 0.25
    np.testing.assert_array_equal(env.force_range[0], expected)
    env.close()


def test_split_actor_keeps_reflex_inputs_separate():
    obs = TensorDict({"phase": torch.zeros(3, 5), "spatial": torch.zeros(3, 7)}, batch_size=[3])
    model = SplitMLPModel(obs, {"actor": ["phase", "spatial"]}, "actor", 6, [2, 4], [16], "elu")
    changed = obs.clone()
    changed["spatial"] += torch.randn(3, 7)
    out, moved = model(obs), model(changed)
    torch.testing.assert_close(out[:, :2], moved[:, :2])
    assert not torch.allclose(out[:, 2:], moved[:, 2:])


@pytest.fixture(scope="module")
def base_checkpoint(tmp_path_factory):
    root = tmp_path_factory.mktemp("base")
    args = SimpleNamespace(rl_device="cpu", resume=False, checkpoint_path=None, learning_rate=None, log_root=str(root))
    cfg, train_cfg = task_registry.get_cfgs("go2_base")
    cfg.env.num_envs, cfg.sim.nthread = 4, 1
    env, _ = task_registry.make_env("go2_base", args, cfg)
    runner, _ = task_registry.make_alg_runner(env, "go2_base", args, train_cfg)
    env.terrain_levels[:] = [2, 4, 6, 8]
    path = root / "model_0.pt"
    runner.save(str(path))
    (root / "run_config.json").write_text(next(root.glob("*/run_config.json")).read_text())
    env.close()
    return path


def test_reflexes_continue_the_base_curriculum_and_hold_the_base_decision(base_checkpoint):
    cfg, _ = task_registry.get_cfgs("go2_reflex")
    cfg.env.num_envs, cfg.sim.nthread = 6, 1
    cfg.reflex.base_checkpoint = str(base_checkpoint)
    env = task_registry.tasks["go2_reflex"][0](cfg)
    assert env.base_every == 10
    assert env.terrain_levels.tolist() == [2, 4, 6, 8, 2, 4]
    assert set(env.obs_buf.keys()) == {"phase", "spatial", "critic"}
    held = []
    for _ in range(12):
        env.step(np.zeros((6, 16)))
        held.append(env.base_actions[0].copy())
    for step in range(1, 10):
        np.testing.assert_array_equal(held[step], held[0])
    env.close()


def test_phase_knockout_removes_the_phase_reflex(base_checkpoint):
    cfg, _ = task_registry.get_cfgs("go2_reflex")
    cfg.env.num_envs, cfg.sim.nthread = 2, 1
    cfg.reflex.base_checkpoint, cfg.reflex.phase_enabled = str(base_checkpoint), False
    env = task_registry.tasks["go2_reflex"][0](cfg)
    env.step(np.ones((2, 16)))
    assert not env.phase_rate.any() and env.foot_offset.any()
    env.close()


def test_evaluation_keeps_a_reflex_disabled_in_training_off(base_checkpoint, tmp_path):
    args = SimpleNamespace(
        rl_device="cpu", resume=False, checkpoint_path=None, learning_rate=None, log_root=str(tmp_path)
    )
    cfg, train_cfg = task_registry.get_cfgs("go2_reflex")
    cfg.env.num_envs, cfg.sim.nthread = 2, 1
    cfg.reflex.base_checkpoint, cfg.reflex.phase_enabled = str(base_checkpoint), False
    env, _ = task_registry.make_env("go2_reflex", args, cfg)
    runner, _ = task_registry.make_alg_runner(env, "go2_reflex", args, train_cfg)
    path = next(tmp_path.glob("*/")) / "model_0.pt"
    runner.save(str(path))
    env.close()
    env, _ = evaluate.make_env(path, {"terrain": "stairs", "level": 5}, "none", 2, 0, 0.6)
    assert not env.cfg.reflex.phase_enabled and env.cfg.reflex.spatial_enabled
    env.close()
