"""Go2 tasks: a perceptive low-rate CPG base, then proprioceptive phase and spatial reflexes."""

from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO

LEGS = ("FR", "FL", "RR", "RL")  # CPG order FR, FL, HR, HL


class Go2BaseCfg(LeggedRobotCfg):
    class env(LeggedRobotCfg.env):
        num_actions = 10

    class terrain(LeggedRobotCfg.terrain):
        mesh_type = "heightfield"
        scan_offsets = [0.0, 0.1, 0.2, 0.3]
        map_noise = 0.02

    class control(LeggedRobotCfg.control):
        decimation = 50  # 10 Hz base decisions over 500 Hz physics
        stiffness = {".*": 100.0}  # CPG-RL joint PD for Unitree robots; mjlab's 20/40 sags under Cartesian targets
        damping = {".*": 2.0}
        effort_limits = {".*": 23.5, ".*_calf_joint": 45.0}
        armature = {".*": 0.01, ".*_calf_joint": 0.02}

    class asset(LeggedRobotCfg.asset):
        file = "go2/go2_mjlab.xml"
        root_body = mass_body = "base_link"
        joint_names = [f"{leg}_{joint}_joint" for leg in LEGS for joint in ("hip", "thigh", "calf")]
        foot_sites = list(LEGS)
        contact_bodies = ("base", "hip", "thigh")  # collisions with any other link do not terminate

    class init_state(LeggedRobotCfg.init_state):
        pos = [0, 0, 0.35]

    class cpg:
        gait = "trot"
        coupling_strength = 10.0
        convergence = 150.0
        amplitude_range = [1.0, 2.0]
        frequency_range = [0.0, 4.0]  # Hz
        step_length = 0.15
        height = 0.30
        clearance = 0.08
        height_range = [0.24, 0.34]
        clearance_range = [0.04, 0.22]
        geometry_tau = 0.05  # s
        penetration = 0.005
        link_lengths = [0.0955, 0.213, 0.213]

    class commands(LeggedRobotCfg.commands):
        ranges = [[0.2, 1.0], [0.0, 0.0], [-0.5, 0.5]]

    class noise(LeggedRobotCfg.noise):
        add_noise = True

    class domain_rand(LeggedRobotCfg.domain_rand):
        randomize_friction = True
        randomize_com = True
        randomize_encoder_bias = True
        push_robots = True

    class fault:
        joints = []  # joint indices whose torque ceiling drops to strength x nominal at onset_s
        strength = 1.0
        onset_s = 4.0

    class rewards(LeggedRobotCfg.rewards):
        scales = {
            "tracking_x": 3.0,
            "tracking_yaw": 1.0,
            "lateral_vertical_velocity": -2.0,
            "roll_pitch_ang_vel": -0.1,
            "power": -0.001,
            "dof_pos_limits": -10.0,
        }


class Go2BasePPO(LeggedRobotCfgPPO):
    class runner(LeggedRobotCfgPPO.runner):
        experiment_name = "go2_base"


class Go2ReflexCfg(Go2BaseCfg):
    """Restores every robot, CPG and terrain setting from the frozen base checkpoint, then adds the reflexes."""

    class env(Go2BaseCfg.env):
        num_actions = 16

    class control(Go2BaseCfg.control):
        decimation = 5  # 100 Hz reflexes; the base keeps its own rate

    class reflex:
        base_checkpoint = ""
        phase_enabled = True
        spatial_enabled = True
        phase_limit = 10.0  # rad/s added to each leg's phase rate
        foot_scale = [0.03, 0.03, 0.05]  # m, foot target offset per axis

    class rewards(Go2BaseCfg.rewards):
        scales = {**Go2BaseCfg.rewards.scales, "reflex_magnitude": -0.05}


class Go2ReflexPPO(Go2BasePPO):
    class runner(Go2BasePPO.runner):
        experiment_name = "go2_reflex"

    class policy(Go2BasePPO.policy):
        actor_groups = ["phase", "spatial"]
        group_outputs = [4, 12]
        actor_hidden_dims = [256, 128]
        init_noise_std = 0.5
