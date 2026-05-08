# HeysoAiForge

`HeysoDiary` 프로젝트용 멀티 AI 에이전트 오케스트레이터. Python + uv + LangGraph
1.x 기반으로, 기존 `Scripts/run-cycle.ps1` 의 흐름을 재구현했다.

## 사이클 흐름

```
plan.md → leader → (be_dev → be_reviewer) ‖ (fe_dev → fe_reviewer)
        → leader_review → [rework loop] → qa → leader_final
        → cycle_summary.{md,json}
```

reviewer는 **be_reviewer / fe_reviewer 로 분리**되며, BE/FE 가 미요구되면 해당
체인은 SKIPPED 마커로 통과한다(fan-in 데드락 방지).

## 실행

```bash
# 기본 실행
uv run heyso-forge run --plan 260417_user_management

# 특정 단계부터 재개 (기존 reports/*.md 가 디스크에 있어야 함)
uv run heyso-forge run --plan 260417_user_management --start-at qa

# LLM 호출 없이 mock 응답으로 흐름만 검증
uv run heyso-forge run --plan sample_forge_smoke --dry-run

# 다른 셸에서 graceful 중단
uv run heyso-forge stop --plan 260417_user_management

# 마지막 Decision 확인
uv run heyso-forge inspect-decision --plan 260417_user_management
```

`--start-at` 가능 값: `leader | be_dev | fe_dev | be_reviewer | fe_reviewer | leader_review | qa | leader_final`

역할별 모델 오버라이드: `--leader-model`, `--be-model`, `--fe-model`,
`--be-reviewer-model`, `--fe-reviewer-model`, `--leader-review-model`,
`--qa-model`, `--leader-final-model`.

## 환경변수

| 변수 | 용도 |
|---|---|
| `ANTHROPIC_API_KEY` / `CLAUDE_API_KEY` | claude-* 모델 호출 |
| `OPENAI_API_KEY` | gpt-* 모델 호출 |

dry-run 모드에서는 모두 불필요.

## BE/FE tool-calling 작업

일반 실행에서 `be_dev` / `fe_dev`는 LangGraph ReAct agent로 동작하며,
각각 `HeysoDiaryBackEnd` / `HeysoDiaryFrontEnd` 안에서만 파일/셸 도구를 사용할 수 있다.
작업 후 `.runtime/git/{be,fe}_dev_diff.patch` 와
`*_changed_files.txt`가 캡처되고, reviewer 입력에는 해당 diff가 자동 포함된다.

## 산출물 위치 (기존 PowerShell 도구와 호환)

```
HeysoDiaryDocs/docs/plans/{PlanName}/
├── plan.md
├── prompt_leader.md, prompt_backend.md, prompt_frontend.md, ...
├── prompt_addendum_*.md, prompt_{role}_addendum_*.md
├── reports/
│   ├── leader_report.md
│   ├── be_dev_report.md / fe_dev_report.md
│   ├── be_reviewer_report.md / fe_reviewer_report.md
│   ├── leader_review_report.md, qa_report.md, leader_final_report.md
│   └── cycle_summary.md
└── .runtime/
    ├── langgraph_checkpoint.sqlite
    ├── STOP                              # graceful 중단 sentinel
    ├── dashboard/cycle_summary.json
    ├── runs/run_<runId>.json
    ├── git/{be,fe}_dev_diff.patch, *_changed_files.txt
    └── logs/...
```

## Owner 지시사항

`plan.md` (또는 다른 요구사항 문서)에서 다음 패턴이 발견되면 **모든 역할 프롬프트
맨 위**에 `OWNER DIRECTIVE` 헤더로 prepend 된다:

```markdown
## 👤 Owner
- 절대 DB 마이그레이션 실행 금지
- 모든 산출물은 한국어
```

또는 인라인:

```markdown
Owner: 보안 검토 필수
```

## Leader 작업지시 슬림화 규칙

`leader / leader_review / leader_final` 프롬프트에는 코드 측에서
"작업지시 작성 규칙" 섹션이 자동 prepend 된다 — 작업자에게 넘기는 지시 문서가
비대해지지 않도록 강제. 사용자가 plan 디렉터리에 별도로 명시할 필요 없음.

## 중단

* `Ctrl+C` 1회 — 현재 노드 마치고 graceful 종료
* `Ctrl+C` 2회 — 즉시 종료
* `heyso-forge stop --plan ...` — sentinel 파일 생성 (다른 셸에서 안전 중단)

## 개발

```bash
uv sync
uv run pytest -q
```
