"""Shared legged-gym MuJoCo environment and PPO settings."""

from .base_config import BaseConfig


class LeggedRobotCfg(BaseConfig):
    seed = 42

    class env:
        num_envs = 64
        episode_length_s = 20.0
        num_actions = 0

    class sim:
        dt = 0.002
        nthread = 4
        persistent = False
        iterations = 10
        cone = "pyramidal"
        ls_iterations = 20
        tolerance = 1e-08
        ls_tolerance = 0.01
        ccd_iterations = 50

    class terrain:
        mesh_type = "plane"  # heightfield: one shared MuJoCo heightfield of curriculum tiles
        seed = 42
        terrain_length = 6.0
        horizontal_scale = 0.1
        border_size = 1.0
        num_rows = 10  # difficulty levels; columns are terrain types
        types = ["slope", "slope_down", "stairs", "stairs_down", "noise", "obstacles"]
        max_init_terrain_level = 1
        curriculum = True
        platform_size = 2.0
        max_slope = 0.4
        max_step_height = 0.18
        step_width = 0.3
        max_noise_height = 0.06
        max_obstacle_height = 0.15
        max_pit_depth = 0.20
        scan_offsets = []  # m ahead of each hip in the body-yaw frame; empty disables the elevation map
        height_clip = 1.0
        map_noise = 0.0  # per-sample uniform noise on the believed map
        map_offset = 0.0  # per-episode uniform bias of the whole map

    class control:
        decimation = 5
        frictionloss = 0.0
        stiffness = {}
        damping = {}
        effort_limits = {}
        armature = {}

    class commands:
        ranges = [[0.0, 1.0], [0.0, 0.0], [-0.5, 0.5]]
        resampling_time_range = [5.0, 5.0]

    class noise:
        add_noise = False
        ang_vel = 0.2
        gravity = 0.05
        joint_pos = 0.01
        joint_vel = 1.5

    class domain_rand:
        randomize_friction = False
        friction_range = [0.3, 1.6]
        randomize_com = False
        com_range = [-0.05, 0.05]
        randomize_encoder_bias = False
        encoder_bias_range = [-0.015, 0.015]
        push_robots = False
        push_interval_s = [5, 6]
        push_velocity_ranges = [[-0.5, 0.5], [-0.5, 0.5], [-0.4, 0.4], [-0.52, 0.52], [-0.52, 0.52], [-0.78, 0.78]]

    class rewards:
        soft_dof_pos_limit = 0.9
        contact_history_length = 4
        scales = {}

    class asset:
        file = ""
        root_body = ""
        mass_body = ""
        joint_names = []
        foot_sites = []

    class init_state:
        pos = [0, 0, 0.8]
        default_joint_angles = {}

    class termination:
        max_tilt = 1.05
        illegal_contact_threshold = 1.0


class LeggedRobotCfgPPO(BaseConfig):
    seed = 42

    class viewer:
        enabled = True
        history_points = 500
        host = "127.0.0.1"
        max_fps = 15
        port = 8080

    class runner:
        experiment_name = "locomotion"
        max_iterations = 1500
        num_steps_per_env = 24
        run_name = ""
        save_interval = 100

    class policy:
        activation = "elu"
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256, 128]
        init_noise_std = 1.0
        obs_normalization = True

    class algorithm:
        clip_param = 0.2
        desired_kl = 0.01
        entropy_coef = 0.0
        gamma = 0.99
        lam = 0.95
        learning_rate = 0.001
        max_grad_norm = 1.0
        num_learning_epochs = 5
        num_mini_batches = 4
        schedule = "adaptive"
        use_clipped_value_loss = True
        value_loss_coef = 1.0
