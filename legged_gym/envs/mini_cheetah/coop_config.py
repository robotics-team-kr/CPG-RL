"""Cooperative settings; training restores the frozen base's saved configuration."""

from dataclasses import asdict, dataclass

from .config import MiniCheetahAllGaitsCfg


@dataclass
class CoopSettings:
    enabled: bool = True
    slow_enabled: bool = True
    reflex_enabled: bool = True
    messages: bool = True
    slow_to_reflex: bool = True
    reflex_to_slow: bool = True
    phase_enabled: bool = False
    spatial_enabled: bool = True
    residual_mode: str = "spatial"
    compact_spatial_actions: bool = False
    joint_scale: tuple = (0.07, 0.17, 0.23)  # roll, hip, knee; repeated in FR/FL/HR/HL order
    slow_interval: int = 5
    reflex_interval: int = 1
    slow_scale: tuple = (0.10, 0.15)
    foot_scale: tuple = (0.025, 0.015, 0.030)
    spatial_gate_floor: float = 0.0  # Authority ablation: floor + (1-floor) * learned gate.
    cpg_clearance_floor: float = 0.0  # Clamp sampled swing geometry; zero preserves historical sampling.
    # Nominal stance height / swing clearance every episode (no per-episode sampling); same for every stage.
    fixed_geometry: bool = False
    # Slow CPG also sets stance height and swing clearance: nominal + scale * tanh(action), 2 extra actions.
    slow_geometry: bool = False
    geometry_scale: tuple = (0.04, 0.04)  # m; clipped to the geometry-action task ranges below
    height_limits: tuple = (0.22, 0.32)
    clearance_limits: tuple = (0.02, 0.10)
    geometry_tau: float = 0.05  # s; first-order filter so the IK target never jumps
    # "weighted": historical single reward. "energy_constrained": EIPO-style, minimise positive mechanical work
    # subject to task reward rate >= task_margin * reference (base-only rate), via a Lagrange multiplier.
    objective: str = "weighted"
    task_margin: float = 0.95
    lagrange_init: float = 1.0
    lagrange_lr: float = 0.5
    lagrange_max: float = 20.0
    phase_limit: float = 3.141592653589793
    filter_tau: float = 0.02
    summary_tau: float = 0.20
    fixed_start: bool = False
    gait_names: tuple = ()
    course_length: float = 4.0
    course_half_width: float = 1.5
    course_edge_margin: float = 0.1
    terminate_on_course_exit: bool = False
    terrain: str = "flat"
    terrain_seed: int = 0
    randomize_terrain: bool = False
    terrain_height_range: tuple = ()
    level_tile_fraction: float = 0.0
    terrain_height: float = 0.025
    terrain_friction: float = 0.6
    contact_delay_steps: int = 0
    contact_dropout: float = 0.0
    velocity_noise: float = 0.0
    push_start: float = 3.0
    push_start_range: tuple = ()
    push_duration: float = 0.10
    push_force: tuple = (0.0, 0.0, 0.0)
    push_force_range: tuple = ()
    push_random_sign: bool = False
    push_direction_random: bool = False
    actuator_delay_steps: int = 0
    mass_scale: float = 1.0
    motor_scale: float = 1.0
    randomize_dynamics: bool = False
    mass_range: tuple = (0.9, 1.1)
    motor_range: tuple = (0.9, 1.1)
    friction_range: tuple = (0.4, 1.2)
    com_offset: tuple = (0.0, 0.0, 0.0)
    intervention_weight: float = 1.0
    failure_penalty: float = 10.0

    def validate(self):
        import math

        if self.residual_mode not in ("spatial", "joint"):
            raise ValueError("residual_mode must be spatial or joint")
        if not 0 <= self.spatial_gate_floor <= 1:
            raise ValueError("spatial_gate_floor must lie in [0,1]")
        if self.objective not in ("weighted", "energy_constrained"):
            raise ValueError("objective must be weighted or energy_constrained")
        if not 0 < self.task_margin <= 1 or self.lagrange_init < 0 or self.lagrange_lr <= 0:
            raise ValueError("Constraint needs 0 < task_margin <= 1, lagrange_init >= 0 and lagrange_lr > 0")
        if not self.lagrange_init <= self.lagrange_max:
            raise ValueError("lagrange_init must not exceed lagrange_max")
        if self.slow_geometry and not self.fixed_geometry:
            raise ValueError("slow_geometry acts around the nominal geometry and requires fixed_geometry")
        if self.slow_geometry and self.cpg_clearance_floor:
            raise ValueError("slow_geometry replaces cpg_clearance_floor")
        if len(self.geometry_scale) != 2 or min(self.geometry_scale) <= 0 or self.geometry_tau <= 0:
            raise ValueError("geometry_scale needs two positive offsets and geometry_tau must be positive")
        for bounds in (self.height_limits, self.clearance_limits):
            if len(bounds) != 2 or not 0 < bounds[0] < bounds[1]:
                raise ValueError("Geometry limits must be positive ordered pairs")
        if not 0 <= self.cpg_clearance_floor <= .1:
            raise ValueError("cpg_clearance_floor must lie in [0,0.1] metres")
        if self.spatial_gate_floor and (self.residual_mode != "spatial" or self.phase_enabled):
            raise ValueError("Gate-floor ablation requires spatial residual with phase feedback disabled")
        if len(self.joint_scale) != 3 or min(self.joint_scale) <= 0:
            raise ValueError("joint_scale requires three positive joint-angle limits")
        if self.residual_mode == "joint" and (self.phase_enabled or self.intervention_weight != 0):
            raise ValueError("Joint residual requires phase_enabled=False and intervention_weight=0")
        if self.compact_spatial_actions and self.phase_enabled:
            raise ValueError("Compact spatial actions do not include phase control")
        if not 0 <= self.level_tile_fraction <= 1:
            raise ValueError("level_tile_fraction must lie in [0,1]")
        if self.terrain_height_range and (
            len(self.terrain_height_range) != 2
            or not 0 <= self.terrain_height_range[0] <= self.terrain_height_range[1] < 0.19
        ):
            raise ValueError("Invalid terrain_height_range")
        if (self.terrain_height_range or self.level_tile_fraction) and (
            not self.randomize_terrain or self.terrain != "irregular"
        ):
            raise ValueError("Terrain mixture requires randomized irregular courses")
        for value in (self.slow_interval, self.reflex_interval, self.contact_delay_steps, self.actuator_delay_steps):
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError("Decision/delay steps must be integers")
        if self.slow_interval < 1 or self.reflex_interval < 1:
            raise ValueError("Decision intervals must be positive")
        if self.reflex_interval != 1 and self.slow_interval != self.reflex_interval:
            raise ValueError("Slow reflex currently supports the same-rate control only")
        if self.terrain not in ("flat", "raised", "lowered", "irregular", "friction"):
            raise ValueError("Unknown terrain")
        if self.filter_tau <= 0 or self.summary_tau <= 0 or self.course_length <= 0:
            raise ValueError("Time constants and course length must be positive")
        if not 0 <= self.course_edge_margin < self.course_half_width:
            raise ValueError("Course margin must be nonnegative and smaller than its half width")
        if not 0 <= self.contact_dropout <= 1 or self.contact_delay_steps < 0 or self.actuator_delay_steps < 0:
            raise ValueError("Invalid sensor/actuator corruption")
        if min(self.mass_scale, self.motor_scale, self.terrain_friction) <= 0:
            raise ValueError("Mass, motor scale and friction must be positive")
        for bounds in (self.mass_range, self.motor_range, self.friction_range):
            if len(bounds) != 2 or not 0 < bounds[0] <= bounds[1]:
                raise ValueError("Dynamics ranges must be positive ordered pairs")
        if len(self.foot_scale) != 3 or min(self.foot_scale) <= 0 or len(self.slow_scale) != 2:
            raise ValueError("Invalid residual scales")
        if len(self.push_force) != 3 or len(self.com_offset) != 3:
            raise ValueError("Force and CoM offset require three axes")
        for bounds in (self.push_start_range, self.push_force_range):
            if bounds and (len(bounds) != 2 or not 0 <= bounds[0] <= bounds[1]):
                raise ValueError("Push ranges must be ordered nonnegative pairs")
        if self.push_random_sign and not any(self.push_force):
            raise ValueError("Push sign randomization requires a nonzero push_force direction")
        if not self.push_direction_random and self.push_force_range and not any(self.push_force):
            raise ValueError("Push amount randomization requires a nonzero push_force direction")
        if self.push_direction_random and not self.push_force_range and not any(self.push_force):
            raise ValueError("Push direction randomization requires a magnitude range or nonzero push_force")
        if self.terrain_height < 0 or self.velocity_noise < 0 or self.push_duration < 0:
            raise ValueError("Negative terrain/noise/duration")
        if self.terrain_height >= 0.19:
            raise ValueError("Box courses support terrain_height < 0.19 m")
        for value in asdict(self).values():
            seq = value if isinstance(value, (list, tuple)) else [value]
            if any(isinstance(v, (int, float)) and not math.isfinite(v) for v in seq):
                raise ValueError("Nonfinite research setting")


class MiniCheetahCoopCfg(MiniCheetahAllGaitsCfg):
    """Separate task defaults; the training CLI restores the base snapshot first."""

    pass
