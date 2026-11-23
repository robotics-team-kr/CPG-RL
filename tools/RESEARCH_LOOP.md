# 승인된 run의 복구와 인계

## 시작과 재시작

지휘자가 유휴 train 셸 w1:p5에 다음 명령을 전달한다. 첫 명령은 공식 Claude Code 플러그인을 이 checkout에 준비한다. 두 번째는 B2 격리 스모크, 세 번째는 실제 승인 대기 서비스다. 한 번에 하나만 실행한다.

```sh
cd /Users/jihoon/Workspace/CPG-RL && bash tools/pstack_project.sh
cd /Users/jihoon/Workspace/CPG-RL && bash tools/smoke_b2.sh --loop
cd /Users/jihoon/Workspace/CPG-RL && .venv/bin/python tools/research_loop.py serve
```

스모크는 기존 B2의 CPU 4환경, seed 40으로 정상 1 update를 얻고 다음 호출에 잘못된 gait를 주입한다. worker가 실패 호출을 대조하면 train이 정상점에서 별도 1-update 수정 스모크를 실행한다. scribe가 확인한 뒤 원래 run에서 step 2까지 재개한다. 종료 마커는 `B2_LOOP_OK <directory>`다. 같은 명령을 재실행하면 중단된 스모크를 이어간다. 끝난 스모크 다음에는 새 ID를 만든다.

`serve`는 현재 run 승인과 task 수신을 기다리며, 완료 후 다음 승인으로 돌아간다. w1:p5 밖에서는 학습과 health 실행 전에 종료한다. 검사 시점에 `state/loop.json`은 I1 승인 대기, `run_id=null`이다. 서비스 기동만으로 실험을 승인할 수 없다. 지휘자는 `herdr pane wait-output w1:p5 --match B2_LOOP_OK` 등으로 완료 마커를 기다릴 수 있다. 기본 전송은 기존 Codex scribe·worker와 Claude reviewer의 Herdr pane을 쓴다. 실험 중단 요청은 현재의 유한 청크가 종료된 뒤 다음 작업을 시작하기 전에 반영된다.

## 사용한 pstack

[Lauren Tan의 공식 Claude 어댑터](https://github.com/cursor/plugins/tree/7a583913eb1b8d1a0ee76753d1a2cf072e7b54f9/harness/pstack/claude-code)를 revision과 작업 트리 상태로 검증한다. 전체 플러그인은 `.pstack/upstream/harness/pstack/claude-code/`에 있다. 열린 세션은 절대 경로로 원문을 읽는다. Claude의 native 로더로 같은 디렉터리를 검증하는 명령은 다음과 같다.

```sh
claude --plugin-dir "$PWD/.pstack/upstream/harness/pstack/claude-code" plugin list --json
```

해당 invocation에서 `pstack@inline`, `scope=session`으로 로드된다. 이 방식으로 시작한 Claude 세션의 명령은 `/pstack:sharpen`, `/pstack:poteto-mode`다. 실제 기존 Claude pane은 받은 파일 지침을 사용한다. Codex도 동일 원문을 읽고, pane 배정·대기·재개는 Herdr가 수행한다.

원본 sharpen의 네 질문에서 복구 검증 요청을 도출했다. 전문가는 체크포인트 출판과 알림 전달 사이의 중단을 재현한다. 원자료는 stdout 마커, 실제 optimizer·체크포인트 SHA, TensorBoard, health, 역할별 영수증이다. subprocess 중단 및 중복 전달을 재생하고, 구현에 참여하지 않은 검증자가 B2 원본 SHA와 분기를 대조한다. 작업 요청은 “각 중단 지점을 두 번 처리해도 동일한 정상점·하나의 결과 통지로 수렴하는지 실행으로 보이라”다. Make Operations Idempotent 원칙은 실행 전 명령·인계 예약에, Prove It Works는 재생·실제 pane 스모크의 구분에 적용했다. 각 kickoff에는 공식 worker.md 첫 줄, poteto-mode 및 autopilot-full 경로, 단일 담당과 증거를 넣는다.

## 승인 입력

지휘자는 기존 승인에 따라 활성 run ID와 phase를 지정한다. scribe는 승인 근거를 `state/approved-runs/<run>.json`에 옮긴다. 해당 파일과 활성 상태가 일치해야 train이 작업을 수락한다. 다음은 필드 예시이며 실제 승인이나 실행 입력은 아니다.

```json
{
  "approved": true, "run": "approved-card-commit", "idea": "approved-card",
  "commit": "<full git SHA>",
  "decision": {"path": "decisions/<approval>.json", "sha256": "<digest>"},
  "card": {"path": "<machine-readable card health rules>.json", "sha256": "<digest>"},
  "task": "mini_cheetah_allgaits", "seed": 40, "seeds": [40,41,42],
  "lr": 0.001, "chunk": 1, "screen": 2, "full": 4,
  "options": {"rl_device": "cpu", "num_envs": 4}, "inputs": [],
  "evaluate": {"script": {"path": "<approved evaluator>.py", "sha256": "<digest>"},
               "args": ["--checkpoint", "{checkpoint}", "--seed", "{seed}", "--out", "{report}", "--run", "{run}", "--step", "{step}"]},
  "confirm": {"script": {"path": "<approved replication protocol>.py", "sha256": "<digest>"},
               "args": ["--checkpoint", "{checkpoint}", "--seed", "{seed}", "--out", "{report}", "--run", "{run}", "--step", "{step}"]}
}
```

`screen/full`은 절대 PPO 완료 step이며 `full=screen`이면 추가 학습 예산이 없다. 기존 모델에서 시작할 때 `baseline`에 실제 `step`, 해시가 있는 `checkpoint`·`config`(인접 run_config.json)를 지정한다. 기존 참조 run 자체를 재개하도록 승인했다면 `baseline.physical` 및 해당 step에서 보관한 정상 `baseline.health` 파일의 경로·SHA도 필요하다. 외부 baseline의 체크포인트만 주면 새 run으로 분기한다. 변경된 추적·미추적 학습 소스, 로봇 자산, 실제 사용하는 설정과 평가 의존성을 `inputs`에 같은 경로·SHA로 넣는다. 승인된 삭제는 SHA가 null이다.

기존 카드·평가기가 정의한 기준만 사용한다. `card`의 JSON 형식은 `tools/health_check.py` 모듈 설명에 있다. 평가 스크립트와 전체 argv는 승인으로 고정되고 셸 확장을 거치지 않는다. evaluate는 SCREEN·FULL 끝에서 실행한다. 매 청크 평가가 승인된 경우에만 evaluate.when을 each_chunk로 둔다. 평가기는 지정된 새 경로에 `run_id, step, seed, checkpoint, passed`를 쓴다. 결과 통지에는 `metric, value, control`도 필요하다. 승인된 판정기가 과학적으로 보고할 사안을 식별하면 `finding`(supported/refuted/discuss), `question`을 함께 쓸 수 있다. 기존 스크립트가 디렉터리에 JSON을 쓰는 경우 argv에 `{out}`을 쓰고 `native: {"file":"report.json","fields":{"passed":"verdict.passed","metric":"comparison.metric","value":"comparison.value","control":"comparison.baseline"}}`를 지정하면 원래 값을 그대로 읽는다. seed·체크포인트별로 원본·argv·SHA를 남긴다. `confirm`에는 카드가 승인한 재현 단위와 세 seed를 지정한다. 이 프로토콜이 없으면 goal에서 승인 대기로 전환한다.

시작할 때 확인한 외부 GATE와 Claude 호출의 근거는 `inbox/1-loopbaseline-scribe.md`다. 이미 사용한 아이디어 1회·전체 1회, 2026-11-23 KST Claude 1회를 이관 기본값으로 둔다. 이후 scribe는 루프 밖에서 사용한 몫을 `state/research-budget.json`의 `{"total_gates":1,"idea_gates":{"I1-tension":1},"claude_calls":{"2026-11-23":1}}` 형식으로 갱신한다. 지휘자의 당일 `claude_calls_today`도 외부 사용량의 하한으로 반영한다. `claude_calls_date`가 없으면 기존 상태 파일의 KST 수정일을 쓴다. 이 서비스가 예약한 몫은 `runs/.research-loop/budget.json`에 별도로 남는다. 같은 호출을 외부 사용량에 더하면 먼저 대기열로 넘어가게 된다.

## 분기와 영수증

| 입력 | 다음 담당과 증거 |
| --- | --- |
| CHUNK_DONE, RUN_FINISHED 또는 RUN_CRASHED | train이 제한된 한 청크를 실행하고 같은 체크포인트의 health를 검사한다. scribe는 보관한 health와 마커를 대조하고 RESULT 첫 줄과 수치·추세를 반환한다. |
| ok | 다음 청크. SCREEN 끝에서 승인된 판정이 통과하면 같은 run을 resume auto로 FULL 예산까지 진행한다. 탈락·kill은 reviewer CLOSE, 결정 파일, scribe 기록·다음 승인 후보 순서다. |
| crash | worker 원인과 교정 → train의 별도 1-update 스모크 → scribe 독립 확인 → 재개. 반복 실패는 reviewer다. 승인된 코드가 바뀐 경우 정확한 수정 commit의 지휘 승인 근거를 기다린다. |
| nan 또는 unstable | worker가 마지막 정상 SHA를 확인하고 train이 그 체크포인트의 실제 optimizer lr의 절반을 전달한다. 불량 청크가 최신이면 별도 run으로 분기한다. 연속 2회 또는 plateau이면 reviewer다. |
| goal | 카드의 재현 절차를 seed 3개에서 실행한다. scribe가 각 결과와 대조값을 확인한 뒤 결과 한 건을 보고하고 멈춘다. |
| 승인·예산 경계 | 카드 밖 변경은 승인 대기. GATE는 아이디어 6회·전체 20회, 버그 수정은 아이디어 집계에서 제외한다. reviewer 직전 /clear, 일일 15회 소진 시 state/review_queue.md에 동일 ID로 한 번 기록하고 다음 KST 날짜에 재검사한다. |

수정 commit을 허가하는 파일은 `state/approved-repairs/<worker-repair-task-id>.json`이다. 필드는 `approved, run, base, commit, inputs, decision`이며 decision은 승인 증거의 경로·SHA다. 원 승인 카드·프로토콜·예산은 그대로 적용된다. 복구점과 다른 체크포인트가 이미 발행된 run은 덮어쓰지 않는다.

`runs/.research-loop/<run>/state.json`은 run/step/시도, 마지막 정상 체크포인트, 소유자, 선행 작업, 응답과 독립 검증을 보관한다. 각 `attempt-*/`에는 시작 명령·stdout·종료코드·health·평가 원본, `tasks/<id>/`에는 구조화된 입력과 응답이 있다. 답변의 유일한 진입점은 지시 안의 `reply` 명령이다. 해당 작업의 일회성 전달 권한은 HERDR_ENV가 빠진 Codex 도구 셸에서도 유효하다. 격리 smoke는 기존 연구 기록에 손대지 않는다.

명령 종료가 불확실하면 동일 명령을 다시 실행하기 전에 자식이 상속한 잠금과 출판된 증거를 확인한다. 파일에 예약된 Herdr 프롬프트의 송달 여부가 불확실하면 지휘자가 현재 작업의 수신 여부를 확인한다. 수신되지 않았고 작업이 종료된 경우에만 지휘 pane에서 `tools/research_loop.py retry <run> <old-task-id>`를 프로젝트 Python으로 실행해 새 task-id를 부여한다. 이미 작업 중인 Codex 담당자는 배정된 ID를 받아 프로젝트 Python으로 `tools/research_loop.py pickup <run> <task-id> worker`(또는 scribe)을 실행하고 출력된 prompt.md로 인수할 수 있다. 권한은 해당 run의 현재 대기 작업에 한정된다. 역할 셸을 직접 제어할 수 없는 경우 `--transport mailbox`는 각 작업의 `prompt.md`를 발행한 뒤 답변을 기다린다. reviewer의 별도 `delivery.md`에는 지시 직전 /clear가 명시된다.

사람이 확인할 연구 결과는 `inbox/<run>-result.md` 한 건이다. 전체 seed·수치·대조값·재현 경로는 인접 JSON에 있다. 기본 전송은 내구성 있는 게시 후 Herdr 알림을 한 번 예약한다. 알림 전송 도중 시스템이 중단되면 inbox가 인수 원본이며 불확실한 토스트를 재전송하지 않는다. 승인 경계에는 별도 `inbox/<run>-approval.md`가 생긴다.

## 격리 검증

```sh
.venv/bin/python -m unittest discover -s tests -p test_research_loop.py -v
```

테스트는 임시 디렉터리의 모의 프로세스·역할별 영수증으로 재시작, 중복, 예산, 복구, 승격, 확인과 알림을 검사한다. 기존 B2가 있으면 실제 로그와 체크포인트 SHA도 읽어 대조한다. 새 PPO·health·실제 pane 인계의 근거는 맨 위 스모크가 생성한 run에 있다.
