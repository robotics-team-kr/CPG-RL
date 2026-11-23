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

지휘자가 직접 지정한 활성 run과 아래의 승인 후보 목록을 모두 지원한다. 직접 지정할 때에는 기존 승인에 따라 run ID와 phase를 지정한다. scribe는 승인 근거를 `state/approved-runs/<run>.json`에 옮긴다. 해당 파일과 활성 상태가 일치해야 train이 작업을 수락한다. 다음은 필드 예시이며 실제 승인이나 실행 입력은 아니다.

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

연구 결과 요약은 `inbox/<run>-result.md`에 남긴다. goal의 세 seed, 유의미한 반박, 논의할 예외, 명시적 카드 변경 요청만 사용자에게 전달한다. 일반 선별 탈락·기술 오류·예산 대기는 운영 기록에 남는다. train 서비스는 Herdr의 실제 `shown=true` 응답을 확인한다. 표시가 비활성화되었거나 전경 클라이언트가 없는 등 명확한 거절이면 기존 지휘 pane w1:p1이 idle일 때 같은 근거와 질문을 전송한다. 마커별 본문·응답은 `notifications/<event>/`에 있다. 수락이 불확실한 전송은 `uncertain.json`에 남기고 종결을 기다린다. Herdr에는 과거 토스트의 사람 열람 여부를 조회하는 영수증이 없다.

## 종결과 다음 승인 후보

CLOSE와 3-seed goal 모두 마지막 측정·seed별 비교·결정의 SHA를 `runs/.research-loop/<run>/result.json`에 고정하고 scribe에게 고유한 record 작업을 준다. scribe는 `runs/<run>/report.md`에 outcome, measurements 및 증거 경로를 쓰고 journal·STATUS에 record ID·종결 상태·보고서 경로를 한 줄로 연결한다. backlog가 있으면 해당 항목도, 결정에 lesson이 있으면 lessons도 갱신한다. 서비스가 보고서의 수치, 증거 해시, 각 파일의 실제 항목을 읽어 대조한다. `state.json.records`와 `settled.json`이 인수 증거다.

승인 담당자가 기존 결정의 범위를 구조화할 때 `state/approved-candidates.json`의 `candidates` 배열에 승인 레코드의 경로·SHA를 우선순위대로 넣는다. 예시는 실제 승인과 독립적이다.

```json
{"candidates":[{"path":"state/candidate-approvals/candidate-A.json","sha256":"<approval SHA>"}]}
```

`state/candidate-approvals/candidate-A.json`의 예시다.

```json
{"id":"candidate-A","idea":"A","start":"prepare",
 "basis":{"path":"decisions/<existing-authorization>.json","sha256":"<SHA>"},
 "card":{"path":"ideas/A.md","sha256":"<SHA>"},
 "after":"<predecessor-run>","after_phase":"REPORTED",
 "grant":{"path":"state/grants/<approved-run>.json","sha256":"<SHA>"}}
```

`start=card`는 reviewer CARD → worker 준비, `prepare`는 기존 카드에서 worker 준비, `ready`는 준비된 grant의 scribe 등록으로 시작한다. 구조가 바뀌면 reviewer가 준비 commit을 확인한다. `after`는 선행 run의 검증 완료를, 선택적인 `after_phase`는 CLOSED 또는 REPORTED라는 승인 조건을 표현한다. 준비만 승인된 후보는 grant를 생략하며 PREPARED에서 정지한다. 이후 독립된 실행 승인이 이미 확보되면 같은 항목에 정확한 grant 핀을 추가하고 목록 핀을 갱신한다. 실행 승인이 있는 후보는 scribe 영수증 후 자동으로 `state/approved-runs/<run>.json`에 등록되고 활성화된다. 이전 run의 `next` 문장과 backlog 순위에는 실행 권한이 없다. `NEEDS_APPROVAL`을 유지 중인 지휘 상태에서 큐는 대기한다. 활성화 시 서비스는 `state/loop.json.lock`을 사용하므로 동시에 상태를 편집하는 지휘 도구도 같은 잠금을 사용한다.

후보별 업무·권한·재송달 기록은 `runs/.research-loop/handoff-<id>/`에 남는다. 서비스 재시작 시 영수증과 담당 pane 상태를 먼저 확인한다. 미확인 인계는 동일 논리 업무에 새 task-id로 송달할 수 있다. 활성 run이 없는 기동은 지휘 상태가 IDLE 또는 WAIT_APPROVED일 때 준비된 목록을 처리한다.

### 조건부 후보를 미리 등록하는 예

아래 두 객체는 **준비 전용 예시**다. 승인 범위의 출처는 `inbox/0-b2verify-scribe.md`, 판정 원문은 `ideas/I1-tension.md` §7·§9·§10, `ideas/backlog.md` 및 `docs/research/experiment_log.ko.md` §45 단계 표다. I1의 공칭 높이 변경은 승인 대기이고 예정 SCREEN은 0/63셀이다. 아래 예에서 I1의 ID와 해시는 이 카드 버전에만 해당한다.

```json
{"id":"i2-after-i1","idea":"I2-warmup","start":"card",
 "basis":{"path":"inbox/0-b2verify-scribe.md","sha256":"6d927fd51d2f39f3dbcdf83c50cd7a1b571e58d1f855a5747eb3f11f645e26e9"},
 "requires":[{"run":"I1-tension-a1b08f9b3f0a","card":{"path":"ideas/I1-tension.md","sha256":"cf9260e7382562db67dcb610cf4237a0f9587d34210c0ebacfb58f8593a3009b"},
              "gates":["i1-1","i1-2","i1-3"]}],
 "readiness":["synthetic-trace","stage-batch","iteration-time","b2-exit-zero"]}
```

```json
{"id":"i3-after-i2","idea":"I3-objective","start":"card",
 "basis":{"path":"inbox/0-b2verify-scribe.md","sha256":"6d927fd51d2f39f3dbcdf83c50cd7a1b571e58d1f855a5747eb3f11f645e26e9"},
 "requires":[{"candidate":"i2-after-i1","gates":["i2-lambda","i2-final-task","i2-falls"]}]}
```

1. scribe는 기존 승인에 따라 각 객체를 `state/candidate-approvals/<id>.json`에 등록하고 그 파일의 경로·SHA-256을 목록에 넣는다. 현재 hold에서는 역할 송달도 없다. 카드나 run이 바뀌면 기존 증거를 재사용해 승인한 것으로 간주할 수 없다. 변경이 승인된 후 새 ID와 그에 맞는 핀·후속 참조를 사용한다. 기존에 `after`만 쓰는 큐의 종결 후 인계는 그대로 쓸 수 있다.
2. `i1-1/2/3`은 원 카드 §7의 ①·②·③이다. ①은 완주 차 CI 하한과 세 seed의 평지 에너지 방향, ②는 세 교란 중 하나 이상의 넘어짐, ③은 **실측** task 기준의 0.95배를 만족하는 높이에서 더 낮은 에너지를 확인한다. scribe가 원자료의 수치와 대조값을 요약하고 reviewer가 카드와 63셀 원자료에 각 판정을 묶는다. 종결 시 `decisions/<run>.json`과 서비스 `result.json`에 카드 핀과 `gates`가 남는다. `CLOSED`는 명시적인 `action=advance`, `REPORTED`는 `action=goal`이어야 하며, 양쪽 모두 해당 기준 각각에 `passed=true`, 판단 이유와 검증 가능한 측정 핀이 필요하다.
3. I1 통과 후 I2의 CARD·준비에서 worker는 0″의 합성 trace 분화 분석 검증, stage 묶음 스크립트, 실측 iteration당 시간, 별도 B2의 종료코드 0을 기존 자료와 대조한다. 최초 B2 종료 증거는 `inbox/0-b2verify-scribe.md`에 있다. 준비 JSON에 인수받은 `requires` 영수증과 `checks`를 쓴다. 각 ID의 값은 `{"passed":true,"reason":"<측정값과 근거>","sources":[{"path":"<원자료>","sha256":"<실측 SHA>"}]}`다. scribe가 독립 확인하면 준비를 마친다. 별도 범위 권한이 있는 I2·I3의 지휘 인계는 아래 절차를 따른다. 준비용 명령이나 파일명만으로 통과 처리하지 않는다.
4. I3의 참조는 실제 활성화된 I2 후보의 승인 grant에서 run·과학 카드 핀을 가져온다. PPO의 과학 카드는 `inputs`에 `ideas/I2-warmup.md`를 핀한다. I2의 seed 40, warm-up 0 대 10 비교에서 채택할 설정에 대해 λ가 상한 20에 붙지 않음, 마지막 task ≥ 0.95 × 기준, 넘어짐 ≤ base를 원자료로 판정한다. 두 조건 모두 실패하면 I3은 대기한다. 결과가 여러 run에 흩어져 있으면 승인된 카드 비교 결과에 양쪽 근거를 연결해야 한다. 개별 arm의 종료만으로 다음 카드를 열 수 없다. I3의 s40 선별·나머지 seed 진행 기준은 원 카드 절차를 따른다.
5. 조건을 만족하고 실제 실행 grant가 이미 있으면 등록 담당자는 그 핀을 같은 준비 후보에 추가할 수 있다. 서비스가 scribe 확인 후 활성화한다. 후보를 등록하거나 정상 종결을 기록하는 것만으로 실행 권한이 생기지 않는다.

현재 I2의 카드와 실행 grant는 준비 전이다. I2 준비 담당자는 seed 40에서 두 warm-up 조건을 실행할 구현·호출 규약과 두 조건의 대조 근거를 확인한다.

### I2·I3의 원승인에 따른 지휘 인계

scribe가 이미 등록한 두 후보에는 별도의 지휘 위임 기록이 있다. `configs/loop-execution-scopes/<id>.json`은 등록 파일의 정확한 핀, 운영자의 원승인 기록, `ideas/backlog.md`에서 해당 아이디어의 변수·측정·비용·중단 조건이 담긴 행의 SHA-256을 묶는다. 범위를 준비로 한정한 다른 후보는 기존대로 `PREPARED`에서 멈춘다. I1의 변경을 승인한 뒤 선행 카드나 run이 달라진 경우, 지휘가 같은 등록 담당 scribe에게 후속 참조 갱신을 맡긴다. scribe는 기존 후보의 grant 발급·활성화 이력을 확인하고 미사용 원승인만 새 등록 핀에 연결한다.

1. worker는 실제 과학 카드·커밋·선행 결과를 고정한 준비 파일에 위임 핀 `scope`, 대조한 `limits`, 실행할 `run_plan`을 남긴다. `run_plan`은 `approved`와 `decision`을 제외한 구체적 grant 필드다. 서비스가 기존 실행 규약으로 이 계획을 검사하고, scribe는 실제 입력·구현과 원문 행을 독립 대조한 뒤 `queue_verify_ready`로 회신한다. I2 비용 판단에는 0″ 실측이 필요하다.
2. `PREPARED`에 도달하면 train 서비스가 선행 통과·준비·범위·현재 hold를 재확인하고 기존 지휘 w1:p1에 `queue_issue_grant`를 보낸다. 지휘는 작업의 `grant_path`에 점검한 계획과 동일한 grant를 쓰고 회신한다. scribe가 `queue_register`로 원승인·계획·지휘 영수증과 발급 파일을 대조하면 서비스가 같은 grant를 등록하고 활성화한다. 운영자 판단은 범위 변경에만 요청한다.
3. 수신·회신 증거는 `runs/.research-loop/handoff-<id>/tasks/`, 발급 파일은 `execution-grant.json`, 활성화 영수증은 같은 handoff 디렉터리의 `activation.json`이다. 서비스 재시작은 이미 보낸 지휘 업무의 응답을 기다린다. 송달 여부가 불명확할 때는 기존 `sent.json`·`delivery.json`과 지휘 pane을 대조한다.

## 학습 0회 평가 카드

평가 전용 grant는 PPO 필드 대신 다음 형식을 쓴다. runtime과 driver의 commit은 각각 실제 checkout을 가리킨다. 승인된 결정·카드·설정·체크포인트는 모두 경로와 SHA로 고정한다.

```json
{"mode":"evaluation","approved":true,"run":"<run>","idea":"<idea>","commit":"<runtime commit>",
 "decision":{"path":"decisions/<approval>.json","sha256":"<SHA>"},
 "card":{"path":"ideas/<card>.md","sha256":"<SHA>"},"inputs":[],"seeds":[40,41,42],
 "evaluation":{"format":"seed_reports","driver":{"worktree":".","commit":"<driver commit>",
 "path":"tools/<native evaluation>.py","sha256":"<SHA>"},
 "argv":["--run","{run}","--output","{output}"],"marker":"SCREEN_DONE {run}","output":"screen/result.json"}}
```

파일 `output`은 `runs/<run>/` 아래이며 기존 결과를 덮어쓰지 않는다. `seed_reports`는 네이티브 결과의 run_id와 모든 seed의 metric/value/control을 검증한다. goal은 서로 다른 세 seed의 passed=true와 scribe 검증을 요구한다. 카드가 판정을 위임한 경우 review로 넘긴다. 이 모드는 train·health 진입점 없이 승인된 평가 Python만 호출한다. 그 Python 자체의 동작은 승인된 소스에 따른다.

기존 I1의 형식은 `i1_screen`, worktree `../CPG-RL-I1-tension`, 드라이버 `tools/i1_tension.py`, argv `["screen"]`, marker `I1_SCREEN_DONE {run} 63/63`, output `screen/screen.json`이다. run ID는 `I1-tension-<driver commit 앞 12자리>`다. 원 도구가 산출한 승인 기준 측정 `runs/<run>/smoke/reference.json`, 시나리오, 나머지 입력과 변경된 runtime 소스를 inputs에 고정한다. 세 seed의 63개 고유 셀, 원본 CSV·manifest·종료 마커를 대조한다. scribe가 카드의 세 기준에 필요한 수치를 정리하고 reviewer가 카드로 판정한다. 현재 프로토콜 변경은 여전히 사용자 승인 대기다.

## 커밋 후 worker 자동 송달 스모크

지휘자가 worker idle을 확인한 뒤 유휴 w1:p5에서 `bash tools/smoke_b2.sh --loop --request-id <새 키> --at <커밋>`를 보낸다. 첫 호출은 `b2-loop-<새 키>`를 생성한다. 같은 명령을 다시 보내면 중단한 작업을 잇거나 기존 증거를 검증한다. 이름이 있는 스모크는 worker 수동 pickup을 막고 Herdr의 w1:p3 송달 응답과 worker 영수증을 확인한다. `implementation.json`에는 커밋·실제 소스 SHA, `smoke-result.json`에는 자동 송달·최종 health·체크포인트가 남는다.

## 격리 검증

커밋과 실제 로드된 소스를 대조하는 B2는 지휘자가 worker idle 후 시작한다. 기존 유휴 `serve`가 w1:p5를 점유할 때는 지휘 pane의 명령 환경에서 `.venv/bin/python tools/idle_serve.py`를 실행한다. 이 명령은 원 작업경로, 서비스 잠금 소유자·전경 명령·부모 셸과 승인 상태를 확인한다. `IDLE_SERVE_STOPPED`와 기존 train 셸 프롬프트를 확인한 경우에만 그 셸에서 아래를 실행한다. `<id>`는 이번 요청에만 발급한 키, `<commit>`은 전체 커밋 SHA이다.

```sh
.venv/bin/python tools/committed_smoke.py --request-id <id> --at <commit>
```

같은 명령을 다시 실행하면 동일 체크아웃에서 재개하거나 완료 증거를 재검증한다. 실제 송달 영수증과 run 기록은 `.pstack/committed-smokes/<id>/runs/.research-loop/b2-loop-<id>/`, 역할별 inbox는 해당 체크아웃의 `inbox/`에 남는다. `committed-sources.json`은 supervisor와 train·health 프로세스가 로드한 경로·SHA 및 Git blob을 연결한다. `B2_COMMITTED_OK b2-loop-<id> <commit>`이 완료 마커다. 원 체크아웃의 `.venv/bin/python tools/research_loop.py serve`로 복귀한 후 새 출력의 `LOOP_WAIT_APPROVED`를 확인한다.

```sh
.venv/bin/python -m unittest discover -s tests -p 'test_research*.py' -v
```

테스트는 임시 디렉터리의 모의 프로세스·역할별 영수증으로 재시작, 중복, 예산, 복구, 승격, 확인과 알림을 검사한다. 기존 B2가 있으면 실제 로그와 체크포인트 SHA도 읽어 대조한다. 새 PPO·health·실제 pane 인계의 근거는 맨 위 스모크가 생성한 run에 있다.
