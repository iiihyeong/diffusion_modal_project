# Phase 3 지시서 · 스펙 개정 v3

> Claude Code에 붙여넣는다. 이전 문서들을 부분 개정한다. 충돌 시 **이 문서가 우선**.
> 선행 문서: `WEEK4_FLOW_MATCHING_SPEC.md` (원 스펙) → `WEEK4_SPEC_v2_PHASE1_APPROVAL.md` (v2) → `WEEK4_SPEC_v2.1_PHASE1_AUDIT.md` (v2.1)

---

## 0. 장비 결정 — CPU로 간다

GPU(VESSL) 세팅은 하지 않는다. 근거:

- 모델이 `data_dim=2, hidden=128, layers=4` MLP다. 이 규모에서는 커널 런치 오버헤드가 연산량을 압도해서 **GPU가 CPU보다 느릴 수도 있다**
- Phase 2 세 스크립트가 CPU 35초에 끝났다. Phase 3에서 가장 무거운 reflow(k=10 × 3 seed)도 CPU 한두 시간이면 되고, 이건 백그라운드 1회 실행으로 해결된다
- GPU가 실제로 필요해지는 건 5·6주차 LDM(VAE + latent diffusion, MNIST→CIFAR)이다

단, 그때 전환이 공짜가 되도록 **지금 보험만 들어둔다**:

- 모든 새 스크립트에 `--device` 인자 추가, **기본값 `"cpu"`**
- 모델/텐서 생성 지점에 `.to(device)` 를 넣되, **GPU 전용 최적화 경로는 만들지 마라** (원 스펙 7절 유지)
- numpy를 쓰는 지점(`metrics/`, `KNNVelocityField`)은 그대로 둔다. 억지로 torch로 옮기지 마라

---

## 1. Phase 2 인수 조건 — Phase 3 착수 전에 답할 것

### 1-1. 임계값 보정의 성격을 구분해서 보고하라

Phase 2 보고에 이렇게 적었다:

> 스펙 문서의 가정을 그대로 assert하지 않고, 실제로 돌려서 나온 숫자에 맞춰 조정했습니다

여기에는 **정당한 것과 부당한 것이 섞여 있을 수 있다.**

- **정당함**: *허용 오차(tolerance)* 를 실측으로 캘리브레이션. 반원의 `straightness` 가 S=100에서 해석값과 `1e-3` 까지 맞을지 `1e-2` 까지 맞을지는 미리 알 수 없다. 이산화 오차의 크기는 재봐야 안다
- **부당함**: *기대값(expected value)* 자체를 실측에 맞춰 이동. 이러면 테스트가 구현을 검증하지 않고 구현을 기록하게 된다

**`fm_sanity.py` / `regression_fm.py` 의 assert를 전부 훑어서 아래 형식으로 표를 만들어 보고하라.**

| assert 위치 | 기대값 | 출처 | tolerance | tolerance 근거 |
|---|---|---|---|---|
| (예) 반원 straightness | `r²(π²−4)` | v2 C-3 (해석) | `rtol=2e-2` | S=100 이산화 오차 실측 1.1e-2 |

- **v2 C-3 표의 9개 값은 해석적으로 확정된 수다. 기대값이 이 값에서 벗어나 있으면 되돌려라.** 이산화 오차는 tolerance로 흡수해야 한다
- 4.1(a) 해석적 가우시안 속도장의 계수 `(tσ² − (1−t)) / (t²σ² + (1−t)²)` 도 마찬가지로 확정값이다
- 반면 "kNN 두 형태 일치" 같은 항목은 애초에 내 가정이 틀렸다 (→ 1-3 참조). 기대값을 고치는 게 맞다

### 1-2. v2.1 감사 ①~④를 소급 실행하라

`WEEK4_SPEC_v2.1_PHASE1_AUDIT.md` 가 Phase 1·2 완료 시점에 반영되지 않았을 가능성이 높다. 그 문서를 지금 읽고 감사 ①~④를 실행해서 **실측 숫자를 보고하라.**

특히 아래 둘은 **Phase 3의 예측 ②·③이 성립하는지 판정하는 데 직접 필요하다.** 통과 확인 없이 Phase 3에 들어가면 실험 결과를 해석할 수 없다:

- **감사 ②** — `np.diff(sqrt_alphas_cumprod[tau])` 가 거의 일정하고 `np.diff(alphas_cumprod[tau])` 는 아닐 것. 반대면 ᾱ 기준으로 잘못 구현된 것
- **감사 ③** — 균등 위치 + 비균등 `ts` 에서 `straightness > 0`. 정확히 `0` 이면 `dt = 1/S` 하드코딩 버그

감사 ①(어댑터 방향)과 ④(`step_cv` 축 순서)도 함께 실행하고, ④의 판별 테스트(기대 `0.2872` vs 버그 `0.5222`)는 **`fm_sanity.py` 에 영구 편입**하라. v2.1에서 설명했듯 C-3의 3×3 표는 이 버그를 잡지 못한다.

v2.1 2절의 미보고 항목도 함께:

- [ ] noise floor 승격 후 `python -m scripts.exp_steps` 재실행 값 vs README (b)절 수치
- [ ] `metrics/__init__.py` before/after export 목록
- [ ] `euler_sample` 의 `t_max` / `final_extrapolate` 기본값

### 1-3. 스펙 정정 — 내 4.1(c) 가정이 틀렸다

보고한 실측이 맞다. 내가 "`t ≤ 0.99` 에서 두 kNN 형태가 일치할 것"이라고 쓴 것은 무리한 가정이었다 — `t = 0.99` 는 `1/(1-t) = 100` 인 지점이고, 이웃 선택이 조금만 달라도 증폭되어 벌어진다.

**정정:**

- 두 형태의 **일치 검증은 `t ≤ 0.9` 구간에서** 한다. 이 구간에서 일치하지 않으면 그건 진짜 버그다
- `t ∈ {0.9, 0.95, 0.99, 0.999}` 에서의 **상대 오차 발산 자체를 측정값으로 기록**하라. 이건 실패가 아니라 `direct` 형태를 기본값으로 둔 **근거**다. Phase 4 README에 그렇게 쓴다
- `h` 최적점이 `≈0.15–0.2` 라는 발견도 좋다. v2.1에서 지적했듯 논문의 `h=1` 은 이 데이터(`[-1,1]` 스케일)에 전혀 안 맞고, 실측이 그것을 확인해줬다. **`KNNVelocityField` 의 기본 `h` 를 실측 최적점으로 바꾸고, pool 크기 20000 / m=200 에 의존하는 값이라는 것을 docstring에 명시**하라

---

## 2. Phase 3 공통 설계 규칙 — 여기가 실험의 성패를 가른다

### 2-1. 학습 설정 일치 (교란 변수 제거)

"FM이 DDIM보다 곧다"가 "FM을 더 오래 학습했다"의 결과가 되면 안 된다.

**`scripts/train_toy.py` 의 학습 설정을 읽어서 보고하고, FM 학습을 그것과 정확히 일치시켜라**: 학습 스텝 수, batch size, lr, optimizer, 스케줄러 유무, weight decay, 네트워크 크기(`hidden_dim`, `num_layers`, `time_embed_dim`).

- 일치시킬 수 없는 항목이 있으면(예: FM에 없는 하이퍼파라미터) **그 항목과 이유를 명시**하라
- **train seed는 `{0,1,2}`** — `exp_schedule.py` 의 관례를 따른다

### 2-2. 분산 분해 — README (c)절의 방식을 그대로 쓴다

이 저장소는 이미 training variance와 sampling variance를 분리해서 보고하는 전례가 있다(README (c)). 곡률 지표에도 **같은 것을 한다.**

```
3 train seeds × 3 sampling seeds
→ training variance : sampling seed 고정, train seed 간 std
→ sampling variance : train seed 고정, sampling seed 간 std
```

- **조건 간 차이(FM vs DDIM)가 이 두 분산보다 큰지가 유일한 판정 기준이다.** 크지 않으면 "유의하지 않다"고 쓴다
- README (c)절에 이미 전례가 있다: 단일 seed에서 15배 차이가 보였다가 seed 반복 후 완전히 사라진 사례. 같은 함정을 반복하지 마라
- 곡률 지표에는 분포 지표 같은 "두 독립 draw 사이의 floor"가 없다. **sampling variance가 그 역할을 한다.** 그림에 기준선으로 그려라

### 2-3. S에 대한 비교 금지 규칙 — 새로 추가하는 규칙

**이건 v2에 없던 방법론적 함정이다. 반드시 지켜라.**

- **`length_ratio` 를 서로 다른 `S` 사이에서 비교하지 마라.** 이산 궤적의 다각형 길이는 항상 참 곡선 길이보다 **짧다**(현 ≤ 호). 따라서 `S` 가 작아질수록 `length_ratio` 는 1쪽으로 **편향된다**. `S=1` 에서는 항상 정확히 1이다. 즉 작은 `S` 에서는 **무엇이든 더 곧아 보인다**
- 같은 이유로 `length_ratio` 와 `straightness` 는 **측정①의 고정 `S=1000` 에서만** 읽는다
- `step_cv` 도 `S` 에 의존한다(v2 C-2에 명시됨). **같은 `S` 끼리만 비교**하고, `S ≤ 2` 에서는 정의상 무의미(`S=1` 이면 std=0)하므로 계산하지 마라
- 결과 json에 각 값의 `S` 를 반드시 함께 기록하라

### 2-4. 역할 분담 (중복 구현 방지)

v2 C-4와 원 스펙 5.2가 분포 지표에서 겹친다. 확정한다:

- **`exp_curvature.py`** → 기하 지표만 (`length_ratio`, `straightness`, `step_cv`)
- **`exp_fm_steps.py`** → 분포 지표만 (Fréchet / energy / MMD)
- 두 스크립트가 궤적 생성 코드를 공유하도록 `flow/sampling.py` 또는 공용 헬퍼로 뽑아라. 샘플링 로직을 두 벌 쓰지 마라

### 2-5. DDIM baseline의 스케줄

README (c)절이 이미 2D에서 linear vs cosine 차이가 유의하지 않다고 확립했다. 따라서:

- **주 비교는 `linear`** 로 한다
- **`alpha_uniform` 만은 linear와 cosine 양쪽에서 돌려라.** cosine의 `ᾱ_{T-1} ≈ 2.4e-9` 극단값이 `√ᾱ` linspace 하한을 지배할 수 있다(v2 B-2). `--tau-clip-start` 민감도를 여기서 실측한다

---

## 3. `scripts/exp_curvature.py` — 측정 ① / ② 분리

### 측정 ① flow 수준 곡률 (고정 `S = 1000`)

- 대상: `ddim`(η=0, linear τ), `fm`
- 제외: `ddpm`(확률적이므로 flow가 아님), `ddim_alpha_uniform`(같은 flow의 다른 구적법이므로 여기서 중복)
- 지표: `length_ratio`, `straightness`(정규화 버전 포함)
- 3 train × 3 sampling seed, 2-2의 분산 분해 적용
- 기준선: 해석적 하한(등속 직선 = `length_ratio 1.0`, `straightness 0.0`)

> **예측 ①**: `fm` 의 `length_ratio` 와 `straightness` 가 `ddim` 보다 낮다.

### 측정 ② 샘플러 수준 (S 그리드)

- 대상: `ddim`, `ddim_alpha_uniform`, `fm`. `ddpm` 은 **별도 표**로 분리
- `S ∈ {5, 10, 20, 50, 100}`
- 지표: `step_cv` 만 (기하 곡률은 측정①에서 읽는다 — 2-3 규칙)

> **예측 ②(수정판)**: `ddim_alpha_uniform` 은 `ddim` 대비
> - 측정①의 `length_ratio` / `straightness` → **거의 불변** (같은 flow다)
> - `step_cv` → **유의하게 감소** (sampling variance를 넘어서)

> **예측 ④**: `ddpm` 의 `length_ratio` 는 매우 크고, 그 값은 곡률이 아니라 확률적 노이즈에 지배된다. 다른 조건과 같은 축에서 비교하지 말고 별도 표 + caveat.

### 예측 ③ — v2에서 재정의한다

v2에서 나는 "`step_cv` 가 0까지 안 내려가고 그 잔차가 `β_t ≠ 1−α_t` 탓"이라고 썼다. **이건 잘못된 귀속이다.** 어떤 곡선이든 완벽하게 재매개변수화하면 `step_cv → 0` 이 된다. 즉 `step_cv` 의 잔차는 곡률이 아니라 "`√ᾱ` 등간격이 호길이 등간격의 근사로서 얼마나 좋은가"를 잰다.

**올바른 분해는 이것이다:**

| 성분 | 무엇으로 잡는가 | 재매개변수화로 고칠 수 있나 |
|---|---|---|
| **속도 불균일** | `step_cv`, 그리고 `ddim → ddim_alpha_uniform` 의 분포 지표 개선분 | **가능** (τ 재배치) |
| **경로 곡률** | `length_ratio`(측정①), 그리고 `ddim_alpha_uniform → fm` 의 남은 격차 | **불가능** — 보간 경로 자체를 바꿔야 한다(= FM) |

> **예측 ③(수정판)**: `alpha_uniform` 은 `step_cv` 를 줄이지만 측정①의 `length_ratio` 는 **줄이지 못한다.** 그리고 작은 `S` 에서 분포 지표의 격차를
> - `gap(ddim → ddim_alpha_uniform)` = **속도 성분**
> - `gap(ddim_alpha_uniform → fm)` = **곡률 성분**
> 으로 분해했을 때, 후자가 sampling variance를 넘어 남아 있을 것.

**이 분해가 이번 주의 핵심 결과물이다.** Rectified Flow 논문은 이 분리를 toy 그림으로만 보여주고 정량화하지 않았다(리뷰 문서 6.6절 "빠진 칸 ①"). 우리는 숫자로 낸다. 두 gap의 크기를 sampling variance와 나란히 표로 보고하라.

### (선택, 권장) `arclength` τ — 분해를 조이는 상한

`gap(ddim → ddim_alpha_uniform)` 은 "`√ᾱ` 등간격으로 회수 가능한 만큼"이다. **재매개변수화로 회수 가능한 최대치**를 알면 분해가 훨씬 단단해진다.

- `tau_type="arclength"`: 먼저 `S=1000` 으로 궤적을 구해 누적 호길이를 계산하고, 호길이가 등간격이 되는 `S` 개 지점의 τ를 고른다 (2-pass)
- 샘플별로 호길이가 다르므로 **배치 평균 호길이로 단일 τ를 정의**하고, 그 사실을 명시하라
- 이러면 `step_cv ≈ 0` 이 되고, `gap(ddim → ddim_arclength)` 가 속도 성분의 **상한**이 된다
- **이건 논문에 없는 우리 추가다.** README에 그렇게 표시하라

---

## 4. `scripts/exp_fm_steps.py` — 분포 지표

- 대상: `ddim`, `ddim_alpha_uniform`, `fm` (+ 선택 `ddim_arclength`), `ddpm` 은 별도
- `S ∈ {1, 2, 5, 10, 20, 50, 100}`
- 지표: Fréchet / energy / MMD (`metrics/` 재사용)
- **measurement noise floor 필수** — B-1에서 승격시킨 `metrics/floor.py` 를 쓴다. README (b)절과 **같은 `n`** 을 쓰고 `n` 을 명시하라. floor가 `n` 에 의존한다는 README caveat을 유지
- 3 train × 3 sampling seed, 2-2 분산 분해

> **예측 ⑤**: 작은 `S` 에서 `fm` 이 유리하고, `S ≥ 50` 부근에서 조건 간 차이가 floor 근처로 뭉개진다. README (b)절이 이미 `S ≥ 50` 에서 sampler 선택 차이가 해석 불가라고 보고했으므로, **그 결론이 FM에서도 성립하는지**가 관심사다. 유의한 차이가 없으면 "없다"고 쓴다.

- `S=1` 에서 `fm` 이 데이터 평균 근처로 뭉치는 것은 **정상**이다(Phase 2 regression에서 이미 확인). 분포 지표는 당연히 나쁘게 나온다. 버그로 취급하지 말고 그렇게 쓰라

---

## 5. 선택 실험 (Phase 3 필수 항목 완료 후)

우선순위 순:

1. **`exp_reflow.py`** — 가장 값어치가 크다. `k = 0…10`, `KNNVelocityField`(h는 1-3에서 정한 실측 최적점) 버전과 MLP 버전 **둘 다**. reflow 1회의 비용(쌍 생성 forward 호출 수 + 재학습 스텝 수)을 표에 명시. **직선성은 계속 좋아지는데 분포 품질이 무너지는 `k`** 를 찾는 것이 목표 — 논문이 안 한 실험이다
2. **`exp_extrapolation.py`** — DDIM 쪽은 기존 `pred_x0` 를 재사용하라(README (e)절). `pred_x0` 증폭 관찰(t=T−1에서 약 160배)과 이 진단의 관계를 한 문단
3. **`exp_smoothness.py`** — `weight_decay ∈ {0, 1e-4, 1e-3, 1e-2}`, 논문 Figure 7 재현. 저비용

시간이 부족하면 1번만 하고 2·3은 Phase 4에서 "미실행"으로 명시하라. **하지 않은 것을 한 것처럼 쓰지 마라.**

---

## 6. 보고 요구사항

Phase 3 완료 보고에 아래를 숫자와 함께:

- [ ] 1-1의 assert 감사 표
- [ ] 1-2의 v2.1 감사 ①~④ 실측값 + 미보고 3항목
- [ ] 2-1의 학습 설정 대조표 (DDPM vs FM, 불일치 항목과 이유)
- [ ] 측정① 결과표 (조건 × 지표, mean ± training std / sampling std)
- [ ] 측정② 결과표 (조건 × S × `step_cv`)
- [ ] 분포 지표 결과표 + floor
- [ ] **예측 ①~⑤ 각각 맞았는지 틀렸는지 명시.** 특히 예측 ③의 두 gap 크기와 sampling variance 대조
- [ ] `alpha_uniform` 의 `--tau-clip-start` 민감도 (linear/cosine 양쪽)
- [ ] 실행 시간 (스크립트별 CPU 초)
- [ ] 스펙에서 벗어난 지점과 그 이유

**예측이 틀렸으면 틀렸다고 그대로 보고하라.** 특히 예측 ②가 틀리면(τ 재배치가 `straightness` 도 같이 움직이면) 내 v2 C-1 개정 자체가 틀렸다는 뜻이므로, 결과를 고치지 말고 그 사실을 보고하라. 이 저장소는 negative result를 정식 결과로 취급한다(README (c)절).
