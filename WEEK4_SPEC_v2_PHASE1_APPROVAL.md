# Phase 0 검토 결과 · Phase 1 조건부 승인 · 스펙 개정 (v2)

> 이 문서를 Claude Code에 그대로 붙여넣는다. `WEEK4_FLOW_MATCHING_SPEC.md` 를 이 문서로 부분 개정한다.
> 충돌 시 **이 문서가 우선**한다.

---

## A. 먼저 답할 것 두 개 (Phase 1 착수 전, 5분 이내)

### A-1. 스케줄 필드 직접 검증

Phase 0 보고에서 스케줄 인터페이스만 "직접 검증은 안 했고 서브에이전트 인용을 신뢰"라고 적었다. 그런데 `alpha_uniform` 구현이 직접 의존하는 항목이 정확히 그것이다. **`ddpm/schedule.py` 를 직접 읽고 아래를 확인해서 보고할 것.**

- `Schedule` dataclass의 필드명 전체와 각 필드의 dtype/shape
- `alphas_cumprod` 의 길이가 `T` 인지 확인 (`T` 인가 `T+1` 인가)
- `sqrt_alphas_cumprod` 가 실제로 존재하는지, 아니면 `alphas_cumprod.sqrt()` 를 직접 불러야 하는지
- `alphas_cumprod` 가 인덱스에 대해 **단조 감소**인지 (`schedule_sanity.py` 가 이미 assert하고 있다면 그 근거를 인용)
- cosine 스케줄에서 말단 clip(0.999)이 어디서 적용되는지 — README (a)절이 `ᾱ_{T-1} ≈ 2.4e-9` 라고 보고했으므로, `alpha_uniform` 의 `linspace` 하한이 이 극단값에 지배될 위험이 있다 (→ B-2에서 다룸)

### A-2. `data/toy.py` 인터페이스 (Phase 0에서 누락)

`flow/training.py` 의 `data_sampler` 를 설계하려면 필요하다.

- toy 분포 생성 함수의 이름과 시그니처, 반환 dtype/shape/스케일
- 좌표 범위가 대략 얼마인지 (kNN 대역폭 `h` 를 정할 때 쓴다)
- 매번 새로 샘플링하는 방식인가, 고정 데이터셋을 만들어 재사용하는 방식인가 (FM 학습 루프는 매 스텝 새 배치 + 새 노이즈가 필요하다)

---

## B. 승인 및 결정 사항

### B-1. `metrics/__init__.py` 편집 — **승인**

단, 조건이 있다.

- **순수 추가만.** 기존 export 이름·시그니처를 지우거나 바꾸지 마라
- **noise floor 함수를 승격시켜라.** 현재 `scripts/exp_steps.py:41-53` 에 로컬 함수로만 있는 것을, `metrics/` 로 옮기고 **`exp_steps.py` 가 그것을 import하도록 고쳐라.** 구현이 두 벌 존재하는 상태를 만들지 마라
- 승격 후 **`python -m scripts.exp_steps` 를 다시 돌려서 floor 값이 README (b)절에 보고된 값과 일치하는지 확인하고 보고할 것.** 리팩터링이 숫자를 바꾸지 않았다는 증거가 필요하다
- 이건 `scripts/exp_steps.py` 수정을 요구하므로 원래 스펙 7절의 "기존 코드 수정 금지"에 대한 **명시적 예외 승인**이다. 승인 범위는 딱 이 import 교체까지다

### B-2. `alpha_uniform` 의 정의 — **√ᾱ 기준으로 못 박는다**

여기서 갈릴 수 있으니 확정한다. **`ᾱ` 가 아니라 `√ᾱ` 를 등간격으로 만든다.**

```
목표값 = linspace(sqrt(ab[T-1]), sqrt(ab[0]), n_steps)
tau_i  = sqrt(ab) 배열에서 각 목표값에 가장 가까운 인덱스 (searchsorted, 단조성 이용)
→ 중복 제거 + 정렬
```

근거: Rectified Flow 논문의 `α_t` 는 **데이터에 붙는 신호 계수**이고, DDPM 파라미터화에서 그에 대응하는 양이 `√ᾱ` 다 (`x_t = √ᾱ·x_0 + √(1-ᾱ)·ε`). 논문 Figure 5 마지막 열이 바꾼 것은 `α_t` 를 지수형에서 `α_t = t` 로 만든 것이므로, 이산 대응물은 **`√ᾱ` 가 등간격이 되게 τ를 놓는 것**이다. `ᾱ` 를 등간격으로 하면 다른 조건이 된다.

**말단 극단값 주의**: cosine에서 `ᾱ_{T-1} ≈ 2.4e-9` → `√ᾱ_{T-1} ≈ 4.9e-5` 다. `linspace` 하한을 그 값으로 잡아도 linear(`√ᾱ_{T-1} ≈ 6.3e-3`)와 큰 차이는 없지만, 첫 스텝 하나가 나머지와 성격이 달라질 수 있다. `--tau-clip-start` 같은 옵션으로 하한을 `√ᾱ_{T-1}` 대신 조금 안쪽으로 잡는 변형을 시도해보고, 결과가 민감하면 README caveat에 남길 것. 민감하지 않으면 그것도 한 줄로 적어라.

### B-3. `make_tau` 시그니처 — 키워드 추가 방식으로

Phase 0 보고에 빠진 문제다. `make_tau(n_steps, T, tau_type)` 에는 schedule 인자가 없는데 `alpha_uniform` 은 ᾱ 가 필요하다. 처리 방식:

```python
def make_tau(n_steps, T, tau_type="linear", *, schedule=None):
    ...
    if tau_type == "alpha_uniform":
        if schedule is None:
            raise ValueError("tau_type='alpha_uniform' requires schedule=... (needs alphas_cumprod)")
        ...
```

- **키워드 전용 인자 + 기본값 `None`** 으로 추가한다. 기존 위치 인자 호출부는 전혀 영향받지 않는다
- `ddim_sample` 이 자기 `schedule` 을 `make_tau` 로 전달하도록 한 줄 추가
- `ddim_encode` 도 `make_tau` 를 쓴다면 동일하게 전달
- **`schedule=None` 인데 `alpha_uniform` 을 요청하면 조용히 fallback하지 말고 예외를 던져라.** 조용한 fallback은 실험 결과를 오염시킨다
- 수정 후 `python -m scripts.regression_test` 통과 확인 (보고에 결과 포함)

### B-4. 모델 wrapper — Option A 승인, 단 문서화 조건

`t_float → t_float * (T-1)` 스케일 후 기존 sinusoidal embedding 재사용. 주파수 대역이 `[0, T-1]` 에 캘리브레이션되어 있다는 분석에 동의한다.

**추가 요구 두 개:**

1. **`T` 를 wrapper의 생성 인자로 노출하고 기본값을 하드코딩하지 마라.** `VelocityNet(base_mlp, t_scale=999)` 처럼 명시적으로 받아라. 나중에 `T` 가 다른 실험을 하면 조용히 어긋난다
2. **시간축 방향에 대한 주석을 반드시 달아라.** FM의 `t=0`(노이즈)이 스케일 후 DDPM 인덱스 0(데이터쪽)에 대응된다. **이건 기능적으로 문제가 없다** — 임베딩은 위치 인코딩일 뿐이고 네트워크가 알아서 학습한다. 하지만 나중에 "같은 t에서 두 모델의 v를 비교"하려 할 때 반드시 헷갈린다. 그래서:
   - 주석으로 "임베딩 인덱스는 의미가 없고 단조 좌표일 뿐이다. FM의 t=0(노이즈)이 임베딩 인덱스 0에 간다. 이걸 DDPM과 맞추려고 뒤집지 마라 — 얻는 게 없고 혼란만 늘어난다" 를 명시
   - DDPM 체크포인트에서 FM을 초기화하는 시도는 하지 마라 (임베딩 정렬이 어긋난다)

### B-5. `t` dtype

기존 `MLPDenoiser.forward(x_t, t)` 의 모든 호출부가 `torch.long` 을 넘긴다고 보고했다. FM은 float를 넘겨야 한다.

- **`ddpm/model.py` 안에서 `t` 를 `.long()` 으로 캐스팅하거나 인덱싱에 쓰는 코드가 있는지 확인하고 보고할 것.** 있으면 wrapper에서 float를 넘기는 순간 조용히 양자화된다 (t가 999개 정수로 뭉개짐 → FM의 연속시간이 죽는다)
- 있으면: wrapper가 embedding 함수를 **직접** 호출해서 trunk에 주입하는 경로를 쓰거나, `ddpm/utils.py` 에 연속시간 옵션을 순수 추가하는 Option C로 전환. 이 경우 다시 보고하고 승인받아라
- **이건 조용히 실패하는 종류의 버그다.** 손실은 잘 떨어지고 샘플도 그럴듯한데 곡률만 이상하게 나온다. 반드시 확인해라

### B-6. 체크포인트 네이밍

기존 `model_{schedule}_seed{seed}.pth` 와 충돌하지 않게:

```
flow_{dist}_seed{seed}.pth              # k=0 (원래 FM)
flow_{dist}_k{k}_{mode}_seed{seed}.pth  # reflow, mode ∈ {finetune, scratch}
```

### B-7. 결과 저장 — 새 스크립트는 json 필수

기존 `exp_*.py` 가 print만 한다고 보고했다. 4주차는 조건이 4개 × 스텝 5~7개 × seed 3개라 print만으로는 README를 쓸 수 없다.

- **새 `exp_*.py` 는 `{out_dir}/{script_name}_results.json` 을 항상 남긴다** (조건·seed별 raw 값 + mean/std + floor 포함)
- 기존 스크립트에 json 저장을 추가하지는 마라 (B-1의 import 교체 외에는 손대지 않는다)

### B-8. 서브에이전트 위임 규칙 — 이게 가장 중요하다

Phase 0에서 서브에이전트에 스펙 2~9절을 **요약 형태로** 넘겼고, 에이전트가 원문 누락을 지적했다고 보고했다. Phase 1~2에서 같은 일이 반복되면 작업이 망가진다. 이 스펙의 가치는 전부 디테일에 있다:

- 4.1(a)의 해석적 속도장 계수 (`(tσ² − (1−t)) / (t²σ² + (1−t)²)`)
- 4.1(b)의 합성 궤적 세 개와 **정확한 기대값**
- kNN 대역폭 `h` 를 논문 값 그대로 쓰지 말라는 지시
- reflow `k` 를 5~10까지 밀라는 지시
- 표기 규약 2절 전문

요약으로 넘기면 이 중 무엇이 날아갔는지 아무도 모른다.

**규칙:**

1. `WEEK4_FLOW_MATCHING_SPEC.md` 와 이 개정 문서를 **레포 루트에 파일로 저장**하라 (`.gitignore` 에 넣을지는 나중에 결정)
2. 서브에이전트를 쓸 경우 **"이 두 파일을 읽어라"** 라고 지시하고, 내용을 요약해서 프롬프트에 재기술하지 마라
3. **Phase 2(sanity/regression)는 위임하지 마라.** 해석해 대조와 단위 테스트 기대값은 요약 손실에 가장 취약한 부분이고, 여기가 틀리면 Phase 3 전체가 무의미해진다
4. `TASK_BRIEF.md` 를 유지할 거라면, 스펙을 재기술하는 대신 **스펙 파일을 참조**하고 진행 상태만 기록하는 문서로 만들어라

---

## C. 스펙 개정 — 내가 틀린 부분을 고친다

### C-1. 원래 스펙 5.1절의 예측 2는 근거가 약했다

내가 이렇게 썼다:

> `ddim_alpha_uniform` 은 `ddim` 대비 `length_ratio` 는 거의 그대로, `straightness` 는 떨어질 것

**이 예측의 후반부는 성립할 이유가 약하다.** 이유:

- `S(Z)` 는 **연속 flow + 그 시간 매개변수화**의 성질이다. τ 선택은 그 적분을 추정하는 **구적법(quadrature)** 선택에 가깝다
- 이산 근사는 `Σ dt_i · ‖Δ − Δz_i/dt_i‖²` 인데, τ를 바꾸면 `Δz_i` 와 `dt_i` 가 **같이** 변한다. 비율 `Δz_i/dt_i` 는 상쇄 방향으로 움직인다
- 따라서 linear τ와 alpha_uniform τ는 **같은 연속 `S(Z)` 값을 다른 구적법으로 추정**하는 것에 가깝고, 차이는 주로 이산화 편향이다

즉 `S(Z)` 로는 "시간 배분이 나빠서 손해"를 잡아낼 수 없다. 지표가 하나 부족하다.

### C-2. 세 번째 지표 추가 — `step_cv`

`metrics/straightness.py` 에 추가한다.

```python
def step_cv(traj: Trajectory) -> float:
    """
    스텝별 이동거리의 변동계수 (coefficient of variation).

        d_i = ||xs[i+1] - xs[i]||           (i = 0..S-1, 샘플별)
        cv  = std_i(d_i) / mean_i(d_i)      (샘플별로 계산 후 배치 평균)

    - 등속 주행(경로 모양과 무관)이면 0
    - ts 를 전혀 사용하지 않으므로 시간 매개변수화와 완전히 무관하다
    - 오일러 오차가 어디에 집중되는지를 직접 예측한다:
      한 스텝이 유독 길면 그 스텝에서 오차가 몰린다

    주의: S(스텝 수)에 의존한다. 같은 S 끼리만 비교할 것.
    """
```

**세 지표의 역할 분담이 이제 명확해진다:**

| 지표 | 무엇을 재는가 | `ts` 사용 | 무엇의 성질인가 |
|---|---|---|---|
| `length_ratio` | 경로의 기하적 곡률만 | 사용 안 함 | flow |
| `straightness` S(Z) | 곡률 + 시간 매개변수화 (논문 지표) | 사용 | flow + 시간 정의 |
| `step_cv` | 주행의 균일성만 | 사용 안 함 | **샘플러(τ)** |

### C-3. 4.1(b) 단위 테스트 확장 — 세 지표가 서로 직교함을 못 박는다

합성 궤적 세 개 × 지표 세 개. `S` 스텝, 균등 `t` 격자에서:

| 합성 궤적 | `length_ratio` | `straightness` | `step_cv` |
|---|---|---|---|
| 등속 직선 `z₀ + t·Δ` | `1` | `0` | `0` |
| **직선인데 가속** `z₀ + t²·Δ` | `1` | `‖Δ‖²/3` | `sqrt((S²−1)/3)/S`  → `1/√3 ≈ 0.5774` |
| **반원**(등각속도), 반지름 `r` | `π/2 ≈ 1.5708` | `r²(π²−4) ≈ 5.8696 r²` | `0` |

`step_cv` 의 가속 직선 값 유도: `d_i ∝ (i+1)² − i² = 2i+1`, `i = 0..S-1`. 값 집합 `{1,3,…,2S−1}` 의 평균은 `S`, 모분산은 `4·Var(i) = (S²−1)/3`. 따라서 `cv = sqrt((S²−1)/3)/S`. `S=10` 이면 `sqrt(33)/10 ≈ 0.5745`.

**이 표가 왜 중요한가**: 2행과 3행이 **서로 반대로** 걸린다. 가속 직선은 `length_ratio=1`인데 `step_cv`가 크고, 반원은 `length_ratio`가 큰데 `step_cv=0`이다. 즉 두 지표가 독립적인 실패 모드를 잡는다는 것이 코드로 증명된다. 세 값 모두 assert할 것 (이산화 허용 오차 명시).

### C-4. 5.1절 실험 재설계 — flow 수준과 샘플러 수준을 분리

원래 스펙의 "조건 4개 × S 5개 그리드"를 아래 **두 개의 측정**으로 나눈다. 섞으면 해석이 불가능해진다.

**측정 ① flow 수준 곡률 (고정 S = 1000, 이산화 오차 최소화)**

- 대상: `ddim`(η=0), `fm`. **`ddpm` 은 제외** (확률적이므로 flow가 아님), `ddim_alpha_uniform` 도 제외 (같은 flow의 다른 구적법이므로 여기서는 중복)
- 측정: `length_ratio`, `straightness`(정규화 포함)
- 이게 "FM의 경로가 DDIM보다 기하적으로 곧은가"에 대한 답이다
- **예측 ①**: `fm` 의 `length_ratio` 와 `straightness` 가 `ddim` 보다 낮다

**측정 ② 샘플러 수준 페널티 (S ∈ {5,10,20,50,100})**

- 대상: `ddim`, `ddim_alpha_uniform`, `fm` (+ `ddpm` 은 별도 표시)
- 측정: `step_cv`, 그리고 **분포 지표**(Fréchet/energy/MMD, 5.2절과 공유)
- **예측 ②(수정판)**: `ddim_alpha_uniform` 은 `ddim` 대비
  - `length_ratio`, `straightness` (측정 ①의 값) → 거의 불변 (같은 flow다)
  - **`step_cv` → 유의하게 감소**
  - **작은 `S` 에서 분포 지표 개선**
- **예측 ③**: `step_cv` 가 0까지는 안 내려간다. 잔차가 남는다
  - 근거: `√ᾱ` 를 등간격으로 만들면 신호 항의 이동은 균등해지지만, 노이즈 항 `√(1−ᾱ) = √(1−α²)` 의 증분은 여전히 불균등하다 (원호 형태). Rectified Flow 논문이 지적한 "VP의 `β_t = √(1−α²) ≠ 1−α_t` 자체가 곡률의 원인이고 재매개변수화로 못 고친다"가 정확히 이 잔차다
  - **이 잔차의 크기를 정량으로 보고할 것.** 맞으면 "재매개변수화로 고칠 수 있는 부분과 고칠 수 없는 부분을 toy에서 분리했다"는 결과가 된다

**예측 ④(기존 유지)**: `ddpm` 의 `length_ratio` 는 매우 크고, 그 값은 곡률이 아니라 확률적 노이즈에 지배된다. 다른 셋과 같은 축에서 비교하지 말고 별도 표시 + caveat.

### C-5. `step_cv` 를 README에 어떻게 쓸 것인가

Notes/caveats에 항목 하나 추가:

> `length_ratio` / `straightness` / `step_cv` 는 각각 다른 것을 잰다. 앞의 둘은 flow의 성질이고 마지막은 샘플러(τ 배치)의 성질이다. τ를 바꿔도 `straightness` 는 거의 안 변한다 — 같은 적분을 다른 구적법으로 추정하는 것이기 때문이다. 이 셋이 독립적인 실패 모드를 잡는다는 것은 `scripts/fm_sanity.py` 의 합성 궤적 단위 테스트로 검증한다 (가속 직선: `length_ratio=1`이지만 `step_cv≈0.577` / 반원: `length_ratio=π/2`이지만 `step_cv=0`).

---

## D. Phase 1 착수 승인

A-1, A-2를 보고한 뒤 **바로 Phase 1을 시작해도 좋다.** 단 B-5(`t` dtype 캐스팅 확인)에서 문제가 발견되면 그 시점에 멈추고 다시 보고하라.

수정된 작업 순서:

```
A     스케줄 필드 + data/toy.py 직접 확인 → 짧게 보고 (승인 대기 없음)
B-5   ddpm/model.py 의 t dtype 처리 확인 → 문제 있으면 멈추고 보고
Phase 1  flow/ 패키지 + metrics/ 확장(step_cv 포함) + make_tau 키워드 추가 + noise floor 승격
         → regression_test 통과 + exp_steps floor 값 일치 확인 후 보고
Phase 2  fm_sanity.py (3×3 단위 테스트 표 전부), regression_fm.py  ← 위임 금지
Phase 3  측정 ① / 측정 ② 분리 실행 → 예측 ①~④ 대조
Phase 4  README 갱신 + 최종 보고
```

최종 보고에는 원래 스펙 8절 항목에 더해 다음을 포함할 것:

- 예측 ②의 핵심: τ 재배치가 `straightness` 는 그대로 두고 `step_cv` 만 움직였는가 (그렇지 않으면 내 개정도 틀렸다는 뜻이니 그대로 보고하라)
- 예측 ③의 잔차 크기
- B-5 확인 결과 (t가 양자화되고 있었는지 여부)