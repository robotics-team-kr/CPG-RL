# CPG-RL & AllGaits · MuJoCo

[English](README.md) | **한국어**

![Mini Cheetah와 CPG 상태를 보여주는 Viser 학습 모니터](viser-figure.png)

**CPG-RL**과 **AllGaits**를 Mini Cheetah 사족보행 로봇에 적용한 MuJoCo/PPO 구현입니다. 물리 시뮬레이션은 CPU에서 실행하며, PPO 학습은 CPU·CUDA·MPS를 지원합니다. Python 3.10–3.13이 필요합니다.

| 논문 | Task | 구현 내용 |
|---|---|---|
| [CPG-RL (2022)](https://arxiv.org/abs/2211.00458) | `mini_cheetah_cpg` (기본값) | 다리별 진폭·주파수·방향 변화율의 12차원 행동. 기본 설정은 비결합 발진기입니다. |
| [AllGaits (2024)](https://arxiv.org/abs/2411.04787) | `mini_cheetah_allgaits` | 다리별 진폭·주파수의 8차원 행동. 9개 보행의 결합 행렬을 사용하며, 학습 중 3초마다 보행을 다시 선택합니다. |
| AllGaits 변형 | `mini_cheetah_allgaits_geometry_action` | 위 8차원에 몸체 높이(0.22–0.32 m)와 swing 발 높이(0.02–0.10 m) 2차원을 추가합니다. `mini_cheetah_allgaits_geometry`는 같은 범위를 episode마다 무작위로 정하는 대조군입니다. |

모든 방식은 **PPO → CPG → 발 궤적 → IK → 관절 PD 제어** 구조를 사용합니다. 비공식 구현으로, 로봇 기하·제어 게인·학습 범위·위상 인코딩은 원 논문과 다릅니다. 논문에 보고된 성능과 실물 로봇 실험까지 재현한 것은 아닙니다.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .

# CPG-RL 학습 + Viser (http://127.0.0.1:8080)
cpg-train --num_envs 64

# AllGaits 학습 + Viser
cpg-train --task mini_cheetah_allgaits --num_envs 64

# 최근 학습 재개 — 학습할 때 사용한 task 지정
cpg-train --task mini_cheetah_allgaits --resume

# 재생 — model.pt를 실제 체크포인트 경로로 변경
cpg-play --checkpoint_path model.pt --headless
cpg-play --task mini_cheetah_allgaits --checkpoint_path model.pt --gait trot --headless

# 학습 지표
tensorboard --logdir logs
```

Viser에서 로봇·보상·CPG 상태·AllGaits 결합 행렬을 확인할 수 있습니다. 주황 화살표는 명령 속도, 초록 화살표는 실제 속도입니다. 명령은 로봇 몸체 좌표계 기준이며, `Front (+X)`가 앞쪽을 표시합니다. `--headless`로 Viser를 끄거나 `--viewer_port 8081`로 포트를 변경할 수 있습니다.

네이티브 뷰어로 재생하려면 `--headless`를 생략합니다. macOS에서는 `cpg-play` 대신 `mjpython -m legged_gym.scripts.play`를 사용합니다. AllGaits 재생은 `--gait`로 보행을 고정하거나, `--gait random`으로 3초마다 보행을 다시 선택할 수 있습니다.

체크포인트는 `logs/`에 저장됩니다. 재개·재생에는 학습과 동일한 `--task` 및 체크포인트와 같은 폴더의 `run_config.json`이 필요합니다. 설정: [config.py](legged_gym/envs/mini_cheetah/config.py). 추가 옵션: `cpg-train --help`, `cpg-play --help`.

라이선스: [LICENSE](LICENSE), [licenses/](licenses/). 로봇 자산 출처·관성 보정·재배포 관련 사항: [provenance.json](resources/robots/provenance.json).

## 로봇 기하

새 학습은 무릎이 몸 중심을 향하는(앞다리는 뒤로, 뒷다리는 앞으로 굽힘) `mini_cheetah_knee_inward.xml`을 사용합니다. 원본 `mini_cheetah.xml`(모든 무릎이 앞)과는 앞다리 hip/knee 관절 범위만 시상면 대칭으로 다릅니다. 모든 무릎이 뒤를 향하는 `mini_cheetah_knee_backward.xml`도 있습니다. IK branch는 asset의 다리별 무릎 범위 부호로 정해집니다. 저장된 `run_config.json`을 복원하는 기존 체크포인트는 학습 당시의 asset과 IK를 그대로 사용합니다. 다른 방향으로 학습하려면 `--asset mini_cheetah/mini_cheetah.xml`처럼 지정합니다. 세 방향의 도달 범위와 무릎 위치는 `python -m scripts.check_leg_geometry`로 확인할 수 있습니다.

## AllGaits 학습과 평가

기본 AllGaits 설정은 평지 전진 중 선회(0.2–0.8 m/s, yaw 0/±0.1–0.4 rad/s)입니다. 관측은 68차원이고, entropy 0인 Gaussian 정책을 사용합니다.

```bash
python -m legged_gym.scripts.train \
  --task mini_cheetah_allgaits --observation full --gait random \
  --num_envs 4096 --num_threads 10 --rl_device mps --seed 40 \
  --max_iterations 201 --experiment_name allgaits --run_name turning_s40 --headless

# 평지 선회 평가 (속도 3종 × yaw 3종 + 전환 2종)
python -m legged_gym.scripts.evaluate_allgaits \
  --checkpoints logs/allgaits/*_turning_s40/model_200.pt \
  --suite turning --gaits trot --seeds 100 101 102 \
  --num-envs 8 --steps 1000 --out results/allgaits_turning_201

# 고정 정책의 평지·불규칙 지형 평가 (task·관측·행동 차원 무관)
python -m scripts.eval_allgaits_terrain --models <config의 모델 이름>
```

지형 평가 대상과 지형 seed는 [configs/allgaits_terrain_eval.json](configs/allgaits_terrain_eval.json)에서 지정합니다. 재개(`--resume --checkpoint_path ...`)는 저장된 설정을 복원하며, simulator/RNG까지 복원하는 exact resume는 아닙니다.

## CPG–Reflex 협력 학습 (실험용)

`mini_cheetah_coop_allgaits`는 고정한 AllGaits(100 Hz), 느린 CPG residual(20 Hz), 빠른 발 위치/위상 residual(100 Hz)을 결합하며 별도 runner를 사용합니다. 기반 정책으로는 AllGaits 체크포인트와 그 `run_config.json`이 필요합니다.

```bash
BASE=/path/to/allgaits/model.pt
python -m legged_gym.scripts.inspect_baseline --checkpoint "$BASE"
python -m legged_gym.scripts.train_coop --base-checkpoint "$BASE" \
  --config configs/coop_allgaits.json --stage reflex_only \
  --num-envs 64 --iterations 100 --device cpu --out logs/coop_r_seed40
python -m legged_gym.scripts.eval_coop --models models.json \
  --scenario-set configs/coop_scenarios.json --out results/paired --traces
```

stage에는 `reflex_only`, `slow_only`, `sequential`(Reflex 고정 후 CPG 학습), `sequential_slow_first`(CPG 고정 후 Reflex 학습), `cooperative_spatial`, `cooperative_phase`, `no_message`, `same_rate_100`, `same_rate_20`, `monolithic`이 있습니다. `--resume`은 같은 설정·소스·장치에서 exact resume를 수행합니다. `--slow-checkpoint`/`--reflex-checkpoint`는 가중치만 가져오는 warm-start입니다. 분석은 `pip install -e '.[analysis]'` 후 `legged_gym.scripts.analyze_coop`으로 합니다.

`configs/coop_energy.json`에서는 CPG residual이 몸체 높이와 swing 발 높이도 정합니다(`slow_geometry`). 속도 추종 보상률을 고정된 base의 95% 이상으로 유지한다는 제약 아래 양의 기계적 일을 최소화합니다(`objective: energy_constrained`, EIPO 방식의 Lagrange 승수). 처음 10번의 업데이트에서는 critic만 학습합니다. `configs/coop_energy_scenarios.json`은 학습에 쓰지 않은 단차, 미끄러운 구간, 측면 밀기를 평가합니다.

## 테스트

```bash
ls tests/test_*.py | sed 's#tests/##; s#\.py$##' | PYTHONPATH=tests:. xargs python -m unittest
```
