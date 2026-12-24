# CPG-RL · Go2 · MuJoCo

[English](README.md) | **한국어**

Unitree Go2를 위한 계층형 CPG 보행 제어입니다. 물리는 CPU MuJoCo, 학습은 PPO(CPU·CUDA·MPS)로 실행합니다. Python 3.10–3.13이 필요합니다.

| 단계 | 태스크 | 주기 | 입력 | 출력 |
|---|---|---|---|---|
| Base | `go2_base` | 10 Hz | 고유감각, CPG 상태, 고관절 앞쪽 지형 높이 | 다리별 AllGaits 진폭·주파수, 몸체 높이, swing 발 높이 |
| 반사 | `go2_reflex` | 100 Hz | 위상 반사: 접촉, 발 하중, 위상, 고관절 각도 · 공간 반사: 고유감각, 접촉, 위상 | 다리별 위상 속도 보정 · 다리별 발 목표 보정 |

CPG는 500 Hz 물리 주기로 적분되고, 발은 IK와 관절 PD로 직교 좌표 목표를 따라갑니다. Base는 heightfield 지형 curriculum(경사, 계단, 요철, 장애물)에서 학습합니다. 반사는 base를 고정한 채 학습하며, base 체크포인트의 curriculum을 이어받습니다. 지형 높이는 base만 받으며, 반사 학습 중에는 잡음이 섞입니다.

```bash
python3.12 -m venv .venv && source .venv/bin/activate && pip install -e .

cpg-train --task go2_base --num_envs 4096 --headless
cpg-train --task go2_reflex --base_checkpoint logs/go2_base/<run>/model_<n>.pt --num_envs 4096 --headless
cpg-train --task go2_reflex --resume --load_run <run>          # 저장된 설정과 curriculum을 복원해 이어서 학습

cpg-play --task go2_reflex --checkpoint_path logs/go2_reflex/<run>/model_<n>.pt   # macOS: mjpython -m legged_gym.scripts.play
cpg-eval logs/go2_base/<run>/model_<n>.pt logs/go2_reflex/<run>/model_<n>.pt --knockouts none phase spatial both
```

`cpg-eval`은 학습에서 보지 않은 시나리오마다 환경당 한 에피소드를 실행합니다. 시나리오는 계단과 장애물, 인지 오류(`collapse`: 지도에는 평지인 구덩이, `phantom`: 지도에만 있는 장애물), 4초 뒤 관절 하나의 토크 상한 저하, 속도 push입니다. 성공률, 넘어짐, 이동 거리, 추종 RMSE, 수송 비용, 토크 포화율을 보고하며, `--scenarios`로 JSON 시나리오 목록을 지정할 수 있습니다.

`--headless` 없이 학습하면 http://127.0.0.1:8080 에서 Viser 모니터를 볼 수 있습니다. 설정: [config.py](legged_gym/envs/go2/config.py).

라이선스: [LICENSE](LICENSE), [licenses/](licenses/). 로봇 에셋 출처: [provenance.json](resources/robots/provenance.json).
