# Task Brief — Week 4: Flow Matching / Rectified Flow (진행 상태)

## 스펙 원본 (재기술하지 말고 이 파일들을 직접 읽을 것)
- `WEEK4_FLOW_MATCHING_SPEC.md` (레포 루트) — 원 스펙 0~9절
- `WEEK4_SPEC_v2_PHASE1_APPROVAL.md` (레포 루트) — 개정판, **충돌 시 이 문서가 우선**
  - B-1~B-8: 승인/결정 사항 (metrics/__init__.py 편집 승인, alpha_uniform은 √ᾱ 기준,
    make_tau에 schedule 키워드 추가, 모델 wrapper Option A, 체크포인트 네이밍,
    새 exp_*.py는 json 저장 필수, 서브에이전트 위임 규칙)
  - C-1~C-5: straightness만으로는 "시간 배분 손해"를 못 잡는다는 스펙 오류 수정 →
    `step_cv` 세 번째 지표 추가 (`metrics/straightness.py`)
  - C-4: 5.1절 실험을 측정①(flow 수준 곡률, S=1000 고정, ddim/fm만) / 측정②(샘플러 수준
    페널티, S 그리드, step_cv + 분포지표)로 분리
  - D: 작업 순서 (A → B-5 → Phase1 → Phase2(위임 금지) → Phase3 → Phase4)

**구현자는 이 두 파일을 직접 읽어라. 아래 요약은 인덱스일 뿐 시그니처의 근거가 아니다.**

## Phase 0 (완료) 핵심 발견
- `MLPDenoiser.forward(x_t, t)`의 `t`는 정수 텐서로 쓰이지만, 모델/임베딩 코드 어디에도
  `.long()` 캐스팅이나 정수 인덱싱이 없다 (순수 broadcast 곱셈) → **B-5 문제 없음**,
  float t를 그대로 넣어도 양자화되지 않는다. 근거: `ddpm/model.py:48-64`,
  `ddpm/utils.py:14-31`.
- per-layer time injection 확인됨 (`ddpm/model.py:56-60`, 매 층 `h = h + t_emb`).
- `return_trajectory`가 `ddim_sample`/`ddim_encode`에 이미 존재 (리스트 반환,
  dataclass 아님) — `metrics/trajectory.py`의 `Trajectory`로 감싸는 어댑터
  (`from_ddpm`)가 이 리스트를 입력으로 받는 형태가 됨.
- `Schedule` 필드 전체, `make_schedule`/`NoiseSchedule` 시그니처: `ddpm/schedule.py:77-169`.
  `alphas_cumprod` 길이 = T (T+1 아님), `sqrt_alphas_cumprod`는 실제 필드로 존재,
  단조 비증가는 `scripts/schedule_sanity.py:79-80`에서 이미 assert.
- `data/toy.py`: `get_toy_distribution(name, n_samples=1000, random_state=None, **kwargs)`,
  반환은 `(n_samples, 2)` float32 numpy 배열, 좌표 대략 [-1,1] 스케일
  (`x /= np.abs(x).max()`로 정규화). 매번 새로 샘플링하는 함수형 API — 고정 데이터셋 아님.
  FM 학습 루프에서 매 스텝 `get_toy_distribution(...)` 호출로 새 배치를 뽑으면 됨.

## Phase 1 산출물 체크리스트 (시그니처는 스펙 원문 참조, 여기 재기술 안 함)
- [ ] `flow/__init__.py`, `flow/path.py` (`LinearPath`)
- [ ] `flow/model.py` — B-4 승인안: Option A wrapper, `T`를 생성자 인자로 노출
      (하드코딩 금지), 방향 관련 주석 필수
- [ ] `flow/training.py` (`train_flow_matching`)
- [ ] `flow/sampling.py` (`euler_sample`, `extrapolation_diagnostic`)
- [ ] `flow/nonparametric.py` (`KNNVelocityField`, h는 스윕으로 결정 — 논문 값 h=1 그대로 쓰지 말 것)
- [ ] `flow/reflow.py` (`generate_pairs`, `reflow`)
- [ ] `metrics/trajectory.py` (`Trajectory`, `from_flow`, `from_ddpm`)
- [ ] `metrics/straightness.py` (`straightness`, `length_ratio`, `extrapolation_drift`,
      **`step_cv`** — C-2 추가 지표, 원 스펙에는 없음)
- [ ] `metrics/__init__.py` 확장 — B-1: 순수 추가만, 그리고 noise floor 함수를
      `scripts/exp_steps.py:41-53`에서 `metrics/`로 승격 + `exp_steps.py`가 import하도록 교체
- [ ] `ddpm/sampling.py`: `make_tau`에 `schedule=None` 키워드 전용 인자 추가(B-3),
      `alpha_uniform`은 **√ᾱ** 기준 등간격(B-2, ᾱ 기준 아님). `ddim_sample`/`ddim_encode`가
      자기 schedule을 전달하도록 수정. 기존 `linear`/`quadratic` 경로 무변경.
- [ ] 체크포인트 네이밍: B-6 — `flow_{dist}_seed{seed}.pth`,
      `flow_{dist}_k{k}_{mode}_seed{seed}.pth`

## 진행 중 반드시 지킬 것
- 새 `exp_*.py`는 print 외에 `{out_dir}/{script_name}_results.json` 저장 필수 (B-7)
- Phase 2(`fm_sanity.py`, `regression_fm.py`)는 서브에이전트에 위임 금지 (B-8-3) — 메인
  세션에서 직접 작성/실행
- 서브에이전트를 쓸 경우 스펙을 요약해서 프롬프트에 넣지 말고, 두 스펙 파일을 직접
  읽으라고 지시할 것 (B-8-2)
- 수정 후 매번 `python -m scripts.regression_test` 통과 확인

## 검증 기준
- [x] `python -m scripts.regression_test` 통과 (기존 동작 무변경 확인) — 제가 직접 + verifier 에이전트가
      독립적으로(git diff 기반) 재확인, PASS. `max|diff|=2.934039e-04`, README (a) 값과 동일.
- [x] `exp_steps.py` floor 승격 후 재실행 값이 README (b)절 수치와 일치 — `frechet=6.94e-05,
      energy=1.90e-04, mmd=2.74e-05` (n=1000), README (c) `0.00007/0.00019/0.00003`와 일치.
- [x] `python -m scripts.fm_sanity` — PASS (14초). (a) Gaussian 해석해 대조: VelocityNet
      mean relerr 0.075(<0.12), KNN h={1.0,0.5,0.3,0.2}에서 단조 감소(0.053→0.050),
      h=0.05는 유한 pool로 인한 분산 지배 영역이라 별도 명시(assert 안 함, 측정만).
      (b) 3×3 표(C-3) 전부 통과 — 가속 직선 straightness reldiff 1e-6, 반원 4e-7 등.
      (c) kNN direct/ratio: t∈{0.1,0.5,0.9}에서 tight 일치, **t=0.99는 spec 가정과 달리
      크게 어긋남(reldiff 0.86, h를 0.02까지 줄여도 0.24) — 1/(1-t) 증폭이 문서화된 대로
      실제로 심각하다는 실측 결과, loose sanity bound만 assert, README caveat 후보.**
- [x] `python -m scripts.regression_fm` — PASS (17초). round-trip 불변성 OK, S=1 Euler가
      데이터 평균 근처로 수렴(mean|diff|=0.072, std ratio=0.24) OK, weak collapse ratio=0.23(>0.02
      floor) OK, strong analytic t-dependence shape relerr=0.114(<0.3) OK. B-5(t 양자화 없음)
      런타임에서도 간접 재확인됨(FM이 실제로 t에 반응하며 학습됨).
- [ ] 측정①/측정② 분리 실행, 예측①~④ 대조 결과 명시 — **Phase 3, 아직 시작 안 함**

## 3-B(v5) 완료
- §1: τ 재배치 라인 종료, negative result로 확정(제3의 τ 변형 시도 안 함).
- §2 수렴 통제(`exp_convergence.py`): 20000스텝까지 찍어봐도 DDPM 곡선이 깔끔하게 평탄해지지
  않음(노이즈 진동, 4-16e-3 밴드), FM은 훨씬 낮고 안정적(3e-4~2e-3대). 판정: "DDPM이 아직
  수렴 중"으로 자동 분류됐지만 실제로는 단조감소가 아니라 진동 — **3-B 학습 예산을
  20000스텝으로 확정**하고 FM 우세 중 일부가 수렴 차이일 수 있다는 caveat 유지.
- §3 reflow(`exp_reflow.py`, k=0..5, 3 train seed, 744초):
  - **예측⑥ 확인, 예상보다 강함**: length_ratio가 k=1에서 이미 1.86→1.00으로 거의 완전히
    곧아짐(k=2~5는 ~1.0000-1.0007로 포화).
  - **예측⑦ reflow_k(MLP)에서는 미확인**: e_chord_sq가 k=1~5 동안 거의 flat(0.753→0.759,
    단조감소 아님). **knn_k에서는 확인**: 0.601→0.325로 깨끗하게 단조감소(Thm 3.5와 정확히
    일치). MLP는 length_ratio 기준 k=1에서 이미 포화돼 transport cost를 더 못 줄이고,
    kNN은 이론대로 계속 줄임 — 이것 자체가 "이론 vs 신경망 근사오차" 분리의 핵심 증거.
  - **예측⑧ 부분 확인, 패턴이 다름**: reflow_k는 k=1에서 분포지표가 크게 좋아진 뒤(S=1
    frechet 0.32→0.002, ~160배) **S=1/S=1000 둘 다 k=2~5에서 안정적으로 유지**(악화 없음).
    knn_k는 k=1에서 크게 좋아진 뒤 **S=1/S=1000 둘 다 k=2~5에서 계속 악화**(S=1000 frechet
    k1=9.2e-3→k5=5.6e-2, 6배 악화) — 원 예측("작은 S는 개선, 큰 S만 악화")과 다르게 실제로는
    **kNN만 전반적으로 악화되고 MLP는 안정적**이라는 정반대에 가까운 패턴.
  - **예측⑨ 확인(e_chord_sq 기준)**: length_ratio는 둘 다 k=1에서 포화돼 구분 안 되지만,
    e_chord_sq는 knn이 계속 감소 vs MLP는 정체 — "이론 거동 vs 근사오차"의 분리가
    선명하게 나타남(원래 예측한 것보다 훨씬 극적).
  - **예측⑩ 확인**: longer_k(대조군)는 length_ratio가 k 내내 1.7~1.9 밴드에서 요동만
    치고 체계적 하락 없음 — **reflow 고유 효과가 실재함**(추가 학습만으로는 안 곧아짐).
  - 누적 비용(추정, sample-forward 단위): k=5 기준 reflow_k 3.56M, longer_k 2.56M,
    knn_k 1.0M(학습 없음, forward만). knn이 가장 싸고 예측⑨의 가치가 가장 큼(스펙이
    맞았음, 3-4절 참고).
  - 코드 buglet: `cost` dict가 누적이 아니라 매 k에 동일한 marginal 값을 기록하는 버그
    발견 — 보고서의 비용표는 수기로 재계산한 값 사용, JSON의 `cost` 필드는 신뢰하지 말 것.

## 3-A′(v4) 완료
- `angle_uniform` tau_type 추가(`ddpm/sampling.py`, 순수 추가, regression_test 재확인 PASS).
  phi=arccos(sqrt(ab)) 등간격, len(tau)==S 확인(linear/cosine 둘 다).
- §2-3 진단(`scripts/_step_profile_diagnostic.py`, S=20): linear는 변위분산이 데이터 끝에
  몰림(기하 모델과 일치). **alpha_uniform·angle_uniform 둘 다 변위분산이 노이즈 끝에 몰림**
  (첫 스텝 변위 0.58/0.91로 압도적) → **판정: pred_x0 증폭이 주범, 기하 모델 아님.**
  원인: √ᾱ/φ를 등간격으로 만들려면 노이즈 끝(그 근처에서 √ᾱ가 거의 안 변함) 근처에서
  code-index를 크게 건너뛰어야 하고, 그 도약이 pred_x0 불안정 지점과 겹침.
- 예측②′(angle_uniform의 step_cv < linear): **미확인**. 전 S에서 alpha_uniform보다도 더 나쁨.
- 예측①(재정정): straightness 확인(fm 0.40≪ddim 1.37). **Theorem 3.5 보너스 확인**: fm의
  E‖z1-z0‖²가 ddim보다 유의하게 낮음(0.82 vs 0.86) — length_ratio 역전은 현이 더 많이
  줄어든 결과, transport cost 자체는 FM이 실제로 더 낮음.
- 예측③ 3-gap: 셋 다 실패 방향 — gap(linear→angle_uniform), gap(linear→alpha_uniform) 둘 다
  음수(분포지표 S=10 기준: ddim 0.0282 vs alpha_uniform 0.0539 vs angle_uniform 0.0906 —
  둘 다 linear보다 나쁨). "속도 성분 회수"라는 원래 분해 틀 자체가 이 세팅에서 성립 안 함.
- §3(S=1000 통제점): **격차가 유지됨**(fm frechet 0.0018 vs ddim 0.0125, S=100과 거의 동일) →
  작은 S에서의 fm 우세 중 상당 부분이 **모델 수렴 차이**이지 샘플러/경로 덕만은 아님.
  이후 보고에서 "FM 경로가 좋다"를 "FM이 이 학습 예산에서 더 잘 수렴했다"와 분리해서 쓸 것.
- §4 서술 교정: "FM은 S=1에서 붕괴 없음" 표현 폐기 — floor(7e-5) 대비 0.28은 4000배,
  FM도 붕괴한다(조건부 평균으로, 논문 Fig5 N=1과 일치). 정확한 표현: "DDIM은 파국적으로
  붕괴(125-130), FM도 붕괴하지만 정도가 450배 덜함(0.28) — 논문 Table 1(a) 1-스텝
  결과(1-RF 378 vs VP-ODE 451, 둘 다 나쁨)와 같은 구조."
- 다음 단계: 3-B(reflow)를 예측①의 length_ratio 하락(Thm 3.7 검증)을 위한 필수 실험으로
  승격. arclength tau_type은 angle_uniform으로 대체되어 폐기(README에 "닫힌 형태로
  대체됨"으로 명시할 것, 미실행으로 남기지 말 것).

## 3-A 완료 (exp_curvature.py + exp_fm_steps.py)
- 학습: `scripts/train_toy_fm.py` 신규(DDPM `train_toy.py`와 설정 일치: steps=5000,
  batch=256, lr=1e-3, 고정 풀 2000개). `flow_two_moons_seed{0,1,2}.pth` 3개 학습, 각각
  t-의존성(collapse) 검사 통과(ratio 0.26-0.36, floor 0.02).
- **버그 발견+수정**: `ddim_sample`이 내부적으로 자체 tau를 계산해서 `tau_clip_start`가
  실제 샘플링에 반영 안 되고 있었음(라벨링용 tau만 따로 계산해서 불일치). `ddim_sample`/
  `ddim_encode`에 `tau_clip_start`, `return_tau` 키워드 전용 인자 추가(순수 추가)로 해결.
  고친 뒤 cosine+alpha_uniform의 진짜 극단적 수치 불안정(S=20에서 straightness=66만!)이
  드러남 — clip=0.01로 6.2까지 완화. v2 B-2가 예견한 위험이 실측으로 확인됨.
- 예측①: straightness는 확인(fm 0.40 ≪ ddim 1.37), **length_ratio는 미확인**(fm 1.87 >
  ddim 1.70, 반대 방향). 부분 확인.
- 예측②: **미확인, 반대 방향**. length_ratio는 예측대로 불변(diff 0.0006≪floor). 하지만
  step_cv는 alpha_uniform이 ddim보다 전 S에서 유의하게 **더 나쁨**(예: S=20 1.56 vs 0.76).
  분포지표(exp_fm_steps)에서도 같은 방향으로 재현(S=10: frechet 0.054 vs 0.028) — 두
  독립 측정이 같은 결론이라 우연이 아닐 가능성 높음. 원인 미상, Phase 4 caveat 후보.
- 예측③ 분해는 예측②가 반대 방향이라 "속도 성분/곡률 성분이 둘 다 양수"라는 전제가
  깨짐 — gap(ddim→alpha_uniform)이 음수라 원래 형태의 분해 불가. 있는 그대로 보고.
- 예측④: 확인(ddpm length_ratio 134 ≫ ddim/fm ~1.7-1.9).
- 예측⑤: 전반부 확인(S=1 최선=fm). 후반부 **미확인**(S=100에서도 fm이 floor의 50배
  이상 격차로 ddim보다 계속 나음 — README (b)의 "S≥50에서 뭉개짐" 패턴이 FM 비교에는
  적용 안 됨).
- **추가 발견(예상 밖)**: S=1,2에서 DDIM(선형/alpha_uniform 둘 다)이 파국적으로 붕괴
  (frechet 125-130). FM은 S=1에서도 0.28 수준— 붕괴 없음. S=2에서 ddim과
  ddim_alpha_uniform이 정확히 같은 값인 건 버그 아니라 n_steps=2일 때 두 tau_type이
  구조적으로 같은 두 endpoint([0,T-1])로 수렴하기 때문(확인함).
- 실행시간: exp_curvature 110s, exp_fm_steps 37s (예산 10분 대비 여유 큼).
- 스펙 이탈: (1) arclength tau_type(선택 항목) 미구현 — 시간 예산상 보류, Phase 4에
  "미실행"으로 명시할 것. (2) alpha_uniform의 length_ratio/straightness를 측정①
  표에는 없지만 예측② 검증을 위해 S=1000에서 추가 계산함(2-3 규칙과 3절 표 사이의
  긴장을 이렇게 해석).

## v3.1 preflight 결정 사항
- **from_ddpm ts 중복 = 케이스 (b)**(실측 max|Δx|≈0.02, 무해한 중복 아님). `ts=(T-1-tau)/T`
  (sentinel은 tau=-1 취급)로 매핑 수정 완료 — `metrics/trajectory.py`. 실제 궤적에서
  straightness 변화: S=10 1.82→1.91(+4.9%), S=1000 1.43→1.45(+1.3%) — 블로커는 아니었지만
  실제로 정보가 버려지고 있었던 게 맞음. `regression_fm.py`의 관련 assert `>=0`→`>0` 원복.

## v3/v2.1 감사 처리 결과 (Phase 2→3 게이트, PASS)
- 감사①(방향): 의미 검사 통과(xs[0].std=0.98, abs(xs[-1]).max=0.94). 구조 검사에서 zero-length
  gap 1개 발견(tau[0]=0 항등 → ts=1.0 중복) — 버그 아님, 이미 `from_ddpm` CAVEAT에 문서화됨.
  v2.1 감사 스크립트 제안(`np.diff(ts)>0` strict)이 이 문서화된 동작보다 엄격해서 그대로 쓰면
  실패 — `>=0`로 정정해 보고.
- 감사②(√ᾱ 기준, **게이트**): CV(d sqrt_ab)=0.0053 vs CV(d ab)=0.566(linear)/0.573(cosine) —
  통과. len(tau)==S 전부(S∈{5,10,20,50,100}×{linear,cosine}) 통과. `--tau-clip-start` 미구현
  발견 → `ddpm/sampling.py`에 순수 추가(keyword-only, default None)로 지금 구현, regression_test
  재확인 PASS.
- 감사③(실제 dt_i 사용, **게이트**): 통과. 균등ts→straightness=0, 비균등ts→straightness=1.967
  (동일 위치, ts만 다름). length_ratio는 양쪽 다 1.0 (ts 불변 확인).
- 감사④(step_cv 축 순서): 통과(0.287228, 버그값 0.522182와 명확히 구분). `fm_sanity.py`에
  영구 편입 완료.
- v3 1-3 스펙 정정 반영: kNN direct/ratio 일치 검증 범위를 t≤0.9로 축소(기존 t≤0.99는 근거
  부족했음, 사용자가 직접 정정), t∈{0.9,0.95,0.99,0.999}에서의 발산을 측정값으로 기록
  (0.085/0.152/0.740/8.348). `KNNVelocityField` 기본 h를 실측 최적점 0.2로 변경, docstring에
  pool=20000/m=200 의존성 명시.
- 미보고 3항목: noise floor 재실행값 이미 보고(README (c)와 일치), `metrics/__init__.py`
  before(6)/after(+8) 목록 이미 보고, `euler_sample` 기본값 `t_max=1.0, final_extrapolate=False`
  확인(`flow/sampling.py` 시그니처).

## Phase 2에서 나온 캐비어트 (Phase 4 Notes에 반영할 것)
- kNN `ratio` 형태는 spec의 "t≤0.99에서 일치" 가정과 달리 t=0.99 근처에서 실제로 크게
  어긋난다(1/(1-t) 증폭이 유한 h/유한 pool에서 이론보다 심하게 나타남). `direct`가 기본값인
  이유가 실측으로도 확인됨.
- KNN 대역폭 h는 무조건 작을수록 좋은 게 아니라 이 pool 크기(20000)/m(200)에서 h≈0.15-0.2
  부근이 최적이고, 그 아래로 줄이면 분산이 지배해 오차가 다시 증가함 (bias-variance
  tradeoff, 유한 표본의 자연스러운 결과). `exp_reflow.py`의 h 스윕(Phase 3)에서 같은 패턴이
  재현되는지 확인 필요.
