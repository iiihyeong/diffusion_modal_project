# Week 4 — Flow Matching / Rectified Flow 구현 지시서

> 이 문서를 Claude Code에 그대로 붙여넣는다. 저장소 루트(`diffusion/`)에서 실행할 것.

---

## 0. 역할과 대전제

너는 이 저장소(`diffusion_modal_project/`)에 **4주차 작업 = Flow Matching(Rectified Flow) 구현과 궤적 비교 실험**을 추가한다.

이 저장소는 1·2주차(DDPM, DDIM + 노이즈 스케줄)까지 완성되어 있고, README에 실험 결과가 정리되어 있다. **README를 먼저 처음부터 끝까지 읽어라.** 그 README에 드러난 실험 규율이 이 작업의 품질 기준이다. 구체적으로:

- 지표를 믿기 전에 **measurement noise floor를 먼저 만든다**
- 단일 실행 결과를 믿지 않고 **seed를 반복해서 error bar를 붙인다**
- 차이가 유의하지 않으면 **"유의하지 않다"고 그대로 쓴다** (README (c)절의 linear vs cosine이 그 예)
- 이론적 예측이 있으면 **정량적으로 확인한다** (README (d)절의 log-log 기울기 −1.995)
- 자기 주장에 반례가 있으면 **caveat으로 남긴다** (README (a)절의 cosine 말단 교차)

**이 규율을 4주차 결과물에서도 유지해라. 새 실험에서 "FM이 DDIM보다 곧다"는 결과가 나와도, noise floor를 넘지 못하면 그렇게 쓰지 마라.**

### 환경 제약

- **CUDA 없음** (AMD Radeon 860M). 전부 CPU. 실험 스크립트 하나당 CPU 10분 이내로 끝나게 설계할 것
- 데이터는 2D toy만 (`data/toy.py`). 이미지로 올라가지 않는다
- `diffusers`, `einops` 금지 (저장소 원칙)
- 스크립트는 반드시 `python -m scripts.xxx` 로 실행되게 (README Usage 참조)

---

## 1. Phase 0 — 먼저 코드베이스를 파악하고 보고할 것

**구현을 시작하기 전에** 아래를 읽고 조사 결과를 보고해라. 나는 그 보고를 보고 승인/수정한 뒤 Phase 1을 지시한다. **추측으로 진행하지 마라.**

읽어야 할 파일:

```
README.md
ddpm/schedule.py  ddpm/model.py  ddpm/diffusion.py  ddpm/sampling.py  ddpm/utils.py  ddpm/__init__.py
metrics/__init__.py  metrics/frechet.py  metrics/features.py  metrics/divergence.py
data/toy.py
scripts/train_toy.py  scripts/exp_steps.py  scripts/exp_reconstruction.py  scripts/regression_test.py
requirements.txt
```

보고에 반드시 포함할 것 (각 항목마다 근거가 되는 파일·함수·시그니처를 인용):

1. **모델 인터페이스**
   - `ddpm/model.py` 의 네트워크 클래스명, `__init__` 인자, `forward(x, t)` 의 `t` 자료형 (정수 timestep tensor? float?), 출력 shape
   - `ddpm/utils.py` 의 sinusoidal time embedding 함수 시그니처. **float `t` 를 받을 수 있는가?** 정수 인덱스 전제인가?
   - **시간 조건 주입 방식**: t embedding이 첫 레이어에서만 더해지는가, 아니면 레이어별로 주입되는가? (1주차에 network collapse를 겪고 per-layer time injection으로 고쳤다는 이력이 있다. 현재 코드가 그 구조인지 확인하고 정확히 보고할 것)

2. **스케줄 인터페이스**
   - `Schedule` dataclass의 필드명 전체 (`alphas_cumprod`? `ab`? `betas`?), `make_schedule` 시그니처와 지원 종류
   - `alphas_cumprod`가 텐서인지 numpy인지, 인덱스 0이 데이터쪽인지 노이즈쪽인지

3. **샘플러 인터페이스**
   - `ddpm/sampling.py` 의 통합 샘플러 함수명과 시그니처 (η, S, τ type을 어떻게 받는가)
   - **τ striding 구현 위치와 방식** (linear / quadratic이 어떻게 인덱스를 고르는가)
   - **중간 궤적을 반환하는 옵션이 이미 있는가?** (`return_trajectory` 같은 인자) 없으면 없다고 보고
   - `ddim_encode` 시그니처

4. **metrics 인터페이스**
   - `metrics/__init__.py` 가 export하는 이름들
   - Fréchet / energy / MMD 함수 시그니처, 샘플에서 바로 계산하는 진입점
   - README (b)절의 "measurement noise floor" 를 계산하는 코드가 어디에 있는가 (`metrics_sanity.py`? `exp_steps.py` 안에 인라인?) — **재사용할 수 있게 함수로 뽑혀 있는지** 확인

5. **실험 스크립트 관례**
   - `exp_steps.py` / `exp_schedule.py` 의 구조: argparse 인자 이름, seed 반복 루프 방식, 결과를 어디에 어떻게 저장하는지 (json? csv? print만?), 그림 저장 경로와 파일명 규칙
   - 체크포인트 파일명 규칙 (README에 "checkpoint per (schedule, seed)" 라고 되어 있음 — 실제 포맷 확인)

6. **재사용 가능 여부 판정**
   - 4주차의 velocity 네트워크는 1주차 MLP를 **재사용**해야 한다. 그런데 FM은 `t ∈ [0,1]` 연속시간이고 DDPM은 정수 timestep이다. 아래 셋 중 어느 쪽이 가장 침습이 적은지 판단해서 **추천안 하나와 그 이유**를 보고할 것:
     - (A) `flow/model.py` 에 얇은 wrapper를 두고 `t_float → t_float * (T-1)` 로 스케일해서 기존 embedding에 넣는다
     - (B) 기존 embedding 함수가 이미 float를 처리하면 그대로 쓴다
     - (C) `ddpm/utils.py` 에 연속시간 옵션을 **추가**한다 (기존 동작은 절대 바꾸지 않음)

7. **위험 목록**
   - 내가 아래 Phase 1에서 요구하는 것 중, 기존 코드와 충돌하거나 기존 테스트(`regression_test.py`)를 깨뜨릴 수 있는 지점을 미리 지적할 것

> **Phase 0 보고 후 멈춰라.** 승인 없이 Phase 1로 넘어가지 마라.

---

## 2. 표기 규약 — 협상 불가

4주차에서 가장 사고가 잘 나는 지점이다. **아래를 그대로 따르고, 예외를 만들지 마라.**

### 2.1 Flow Matching 쪽 규약 (Rectified Flow 논문 기준)

```
t = 0  ↔  노이즈    X_0 ~ pi_0 = N(0, I)
t = 1  ↔  데이터    X_1 ~ pi_1 = data
X_t = t * X_1 + (1 - t) * X_0
target velocity = X_1 - X_0        # 노이즈 → 데이터 방향
샘플링 방향 = t: 0 → 1
```

- 이유: Rectified Flow 논문, Lipman의 Flow Matching 논문, 공개 저장소, 후속 연구(InstaFlow, SD3)가 모두 이 규약이다. 장기적으로 이쪽으로 통일하는 편이 이득이다
- **주의**: 이 규약은 이 저장소의 DDPM 코드와 **시간축이 정반대**다. DDPM은 `t=0`이 데이터, `t=T-1`이 노이즈다. 절대 섞지 마라

### 2.2 궤적 비교를 위한 정규 좌표계 (canonical trajectory)

DDPM · DDIM · FM의 궤적을 같은 자리에서 비교하려면 공통 표현이 필요하다. 다음을 **유일한 정규형**으로 정의한다.

```python
@dataclass
class Trajectory:
    xs: np.ndarray   # shape (S+1, N, D)  — 궤적 상의 점들
    ts: np.ndarray   # shape (S+1,)       — [0, 1] 범위, 단조 증가, ts[0]=0(노이즈) ts[-1]=1(데이터)
    name: str
```

- FM 샘플러는 자연히 이 형태로 나온다
- DDPM/DDIM 샘플러는 `t: T-1 → 0` 순으로 진행하므로, **기록 순서 그대로가 노이즈→데이터 순서**다. 시간축만 뒤집어 매핑한다:
  `ts = 1 - (tau / (T - 1))`, 그리고 단조 증가하도록 정렬
- **`ts`의 매핑 방식이 결과를 바꾼다.** DDPM/DDIM의 τ 인덱스를 `[0,1]`에 어떻게 얹느냐가 곧 "시간 배분"이고, 그것이 3절 straightness 지표에 직접 반영된다. 이건 버그가 아니라 **측정 대상**이다. 코드에 그렇게 주석으로 명시할 것

### 2.3 명명 규칙

- 기존 저장소 관례를 따른다: `alpha_bar` / `ab_*` 로만 쓰고 bare `alpha` 는 쓰지 않는다 (README Notes 참조)
- FM 쪽 변수는 `x0_noise`, `x1_data`, `xt`, `v_target`, `v_pred` 처럼 **어느 쪽이 데이터인지 이름에 드러나게** 쓴다. `x0`, `x1` 만 쓰지 마라 — 이 저장소 안에 정반대 규약이 공존하므로 이름이 유일한 방어선이다
- 새 파일 최상단에 규약 요약 docstring을 넣는다:
  ```python
  """
  NOTATION (Rectified Flow convention, OPPOSITE to ddpm/):
      t=0 -> noise (pi_0 = N(0,I)),  t=1 -> data (pi_1)
      x_t = t*x1_data + (1-t)*x0_noise,  v_target = x1_data - x0_noise
  See ddpm/ for the DDPM convention (t=0 -> data). Do not mix.
  """
  ```

---

## 3. Phase 1 — 구현 명세

### 3.1 새 패키지 `flow/`

```
flow/
├── __init__.py
├── path.py            # 보간 경로
├── model.py           # velocity network (1주차 백본 재사용)
├── training.py         # Rectified Flow 학습 (논문 Algorithm 1/2)
├── sampling.py        # Euler ODE 샘플러 + 궤적 기록 + 외삽 진단
├── nonparametric.py   # kNN 커널 속도장 (논문 식 (5))
└── reflow.py          # 쌍 생성 + reflow 루프
```

#### `flow/path.py`

```python
class LinearPath:
    """x_t = t*x1 + (1-t)*x0,  xdot_t = x1 - x0  (t-independent)"""
    def interpolate(self, x0_noise, x1_data, t) -> xt
    def target(self, x0_noise, x1_data, t) -> v_target
```

- `t` 는 shape `(N, 1)` 로 브로드캐스트한다. **배치 공통 스칼라 t를 쓰지 마라** — 샘플별로 독립하게 뽑아야 한다
- (stretch) `AlphaBetaPath(alpha_fn, beta_fn)` 를 같은 인터페이스로 추가해두면 5주차 이후 확장이 쉽다. 필수는 아님

#### `flow/model.py`

- Phase 0에서 추천한 방식으로 1주차 MLP를 재사용한다. **`ddpm/model.py` 를 수정하지 말고 wrapper로 감싸는 것을 우선 검토**
- **per-layer time injection 구조를 반드시 유지**한다. Phase 0에서 현재 구조가 그렇지 않다고 확인되면 보고할 때 그 사실을 명시하고, wrapper 단계에서 어떻게 보장할지 제안할 것
- 이유: FM의 회귀 타깃 `x1 - x0` 는 독립 커플링에서 조건부 평균이 완만하기 때문에, **모델이 t를 무시해도 손실이 크게 오르지 않는다.** 즉 1주차의 collapse가 여기서는 더 잘 숨는다. 이건 4.3절의 진단 스크립트로 반드시 검증한다

#### `flow/training.py`

```python
def train_flow_matching(model, data_sampler, *, steps, batch_size, lr,
                        weight_decay=0.0, seed=0, t_eps=0.0, log_every=...):
    """
    for each step:
        x1_data = data_sampler(batch_size)
        x0_noise = randn_like(x1_data)
        t = rand(batch_size, 1) * (1 - 2*t_eps) + t_eps
        xt = t*x1_data + (1-t)*x0_noise
        loss = mse(model(xt, t), x1_data - x0_noise)
    """
```

- 손실은 **평범한 MSE**다. 가중치 `w_t` 없음 (논문 기본값)
- `weight_decay` 를 인자로 노출할 것 — 4.6절 실험(논문 Figure 7 재현)에서 쓴다
- 학습 로그를 기존 `train_toy.py` 와 같은 형식으로 남기고, 체크포인트 파일명은 Phase 0에서 확인한 규칙에 맞춘다

#### `flow/sampling.py`

```python
def euler_sample(model, x0_noise, *, S, t_max=1.0, return_trajectory=False,
                 final_extrapolate=False) -> x1 | Trajectory
```

- 기본 업데이트: `z = z + v(z, t) * dt`, `dt = t_max / S`, `t = i * dt`
- **`t = 1` 에서 속도장을 평가하지 마라.** 최적 속도장은 `1/(1-t)` 인자를 갖고 있어 `t → 1` 에서 정칙성이 깨진다 (논문 식 (4)). 두 가지 처리를 모두 제공하고 기본값을 명시할 것:
  - `t_max = 1 - 1e-3` 로 잘라내기
  - `final_extrapolate=True`: 마지막 스텝을 `z_hat_1 = z_t + (1 - t) * v(z_t, t)` 로 외삽
- **이 선택이 곡률 수치를 눈에 띄게 바꿀 수 있다.** 어떤 설정을 썼는지 실험 결과에 반드시 기록할 것

```python
def extrapolation_diagnostic(model, x0_noise, *, S) -> np.ndarray
    """
    궤적 위 각 z_t 에서 z_hat_1(t) = z_t + (1-t) * v(z_t, t) 를 계산해서 반환.
    경로가 완전한 직선이면 z_hat_1 은 t 에 무관해야 한다 (논문 Figure 10).
    반환 shape: (S+1, N, D)
    """
```

#### `flow/nonparametric.py`

논문 식 (5)의 커널 추정량. **이게 이번 주 작업에서 가성비가 가장 높은 부분이다** — 신경망 없이 이론적 거동을 정확히 재현할 수 있어서, "곡률이 예상보다 안 줄어든다"가 이론 문제인지 우리 MLP의 근사 오차인지 판별해준다. 논문의 Figure 2·3·4·5는 전부 이걸로 그려졌다.

```python
class KNNVelocityField:
    """
    v(z, t) ~= sum_i w_i * (x1_i - x0_i) / sum_i w_i
        w_i = exp(-||x_t_i - z||^2 / (2 h^2)),  x_t_i = t*x1_i + (1-t)*x0_i
        i 는 z 에 가장 가까운 x_t_i 상위 m 개 (kNN)
    """
    def __init__(self, x0_noise_pool, x1_data_pool, *, h=0.1, m=100)
    def __call__(self, z, t) -> v      # model 과 동일한 호출 규약
```

- **두 등가 형태가 있다.** 논문 본문은 `(X_1 - z)/(1-t)` 형태를 쓰지만, `X_t = z` 조건에서 `X_1 - X_0 = (X_1 - z)/(1-t)` 이므로 **직접 선분 방향 `x1_i - x0_i` 를 가중평균하는 형태가 수치적으로 안전하다** (`1/(1-t)` 폭발이 없다). 후자를 기본으로 구현하고, 전자는 옵션으로 두고 두 형태가 `t ≤ 0.99` 에서 일치하는지 sanity check에 넣을 것
- 대역폭 `h` 의 논문 기본값(1)은 two-moons 스케일(좌표 범위 대략 ±2)에는 너무 크다. **`h ∈ {0.02, 0.05, 0.1, 0.3, 1.0}` 를 스윕해서 적정값을 직접 찾고 그 근거를 README에 남길 것.** 논문 값을 그대로 쓰지 마라
- `KNNVelocityField` 는 `euler_sample` 에 그대로 꽂혀야 한다 (신경망과 동일한 호출 인터페이스)

#### `flow/reflow.py`

```python
def generate_pairs(velocity_fn, n_pairs, *, S=100, seed=0) -> (x0_noise, x1_gen)
    """학습된 flow를 촘촘한 솔버로 풀어서 결정론적 커플링을 만든다."""

def reflow(velocity_fn_or_model, ..., k_max, *, mode="finetune"|"scratch") -> list[model]
    """
    k = 1..k_max 에 대해:
        pairs = generate_pairs(현재 flow)
        새 모델 = 그 pairs 를 (x0_noise, x1_data) 로 삼아 다시 학습
    """
```

- 논문은 finetune 방식(이전 모델에서 이어서 학습)을 쓴다. toy 규모에서는 scratch도 저렴하니 **둘 다 지원하고 기본값을 finetune으로** 두되, 어느 쪽을 썼는지 결과에 기록할 것
- `generate_pairs` 는 **원래 데이터 `x1_data` 를 쓰지 않는다.** flow가 생성한 `x1_gen` 을 쓴다. 이게 reflow의 핵심이고, 여기서 추정 오차가 누적되기 시작한다

### 3.2 `metrics/` 확장

#### `metrics/trajectory.py` (신규)

- 2.2절의 `Trajectory` dataclass
- `from_flow(xs, ts, name)` — FM 궤적을 그대로 감싼다
- `from_ddpm(xs, tau, T, name)` — DDPM/DDIM 궤적을 정규형으로 변환. `ts = 1 - tau/(T-1)`, 단조 증가 정렬, `ts[0]=0` / `ts[-1]=1` 보장 (필요하면 clip)
- 변환 함수는 **끝점을 바꾸지 않아야 한다.** 이걸 4.2절 regression test로 검증한다

> `metrics/__init__.py` 의 기존 export와 충돌하면, 위치를 바꾸자고 제안하고 이유를 설명해라. 임의로 기존 export를 지우지 마라.

#### `metrics/straightness.py` (신규)

```python
def straightness(traj: Trajectory, normalize=False) -> float
    """
    논문 식 (3):  S(Z) = int_0^1 E|| (z_1 - z_0) - zdot_t ||^2 dt
    이산 근사:    sum_i dt_i * mean_n || (z_1 - z_0) - (z_{i+1} - z_i)/dt_i ||^2
    normalize=True 면 E||z_1 - z_0||^2 로 나눈다 (차원/스케일 비교용)
    """

def length_ratio(traj: Trajectory) -> float
    """
    (경로 길이) / (시작-끝 직선거리), 샘플별로 계산 후 평균. 항상 >= 1.
    """

def extrapolation_drift(z_hat_1: np.ndarray) -> float
    """
    extrapolation_diagnostic 의 출력을 받아, t 에 따른 z_hat_1 의 이동량을 스칼라로 요약.
    """
```

**두 지표를 둘 다 계산하는 것이 이번 주의 핵심 설계다. 하나로 줄이지 마라.** 이유:

- `length_ratio` 는 **시간 매개변수화와 무관**하다. 경로의 기하적 곡률만 잰다
- `straightness` 는 **등속성까지 포함**한다. 직선 위를 가속하며 지나가는 경로는 `length_ratio = 1` 이지만 `S(Z) > 0` 이다
- 그리고 오일러 1스텝의 오차를 결정하는 건 후자다
- Rectified Flow 논문 Figure 5의 마지막 열이 정확히 그 경우다 — 궤적은 직선인데 속도가 불균일해서 큰 스텝에서 손해를 본다
- 즉 **두 지표를 나란히 놓으면 "휘어서 손해"와 "시간 배분이 나빠서 손해"가 분리된다.** 하나만 보면 뭉뚱그려진다

`straightness` 의 docstring에 **"이 지표는 `ts` 매개변수화에 의존하며 그것이 의도된 동작이다"** 를 명시할 것.

### 3.3 `ddpm/sampling.py` 에 τ striding 모드 추가 (유일하게 허용되는 기존 코드 수정)

기존 linear / quadratic 에 더해 **`"alpha_uniform"`** 을 추가한다.

```
sqrt(ab[tau_0]) ... sqrt(ab[tau_S]) 가 [sqrt(ab[T-1]), sqrt(ab[0])] 구간에서
(근사적으로) 등간격이 되도록 tau 를 고른다.
구현: linspace 로 목표 sqrt(ab) 값을 만들고, 단조인 sqrt(ab) 배열에 searchsorted 로 최근접 인덱스를 찾은 뒤 중복 제거 + 정렬.
```

**왜 이게 필요한가**: Rectified Flow 논문은 VP-ODE의 결함을 두 가지로 분해한다 — (i) 경로가 휘어 있음, (ii) 시간 배분이 불균일해서 초반에 거의 안 움직이고 후반에 몰아침. 논문 Figure 5의 마지막 열은 `alpha_t` 를 지수형에서 선형(`alpha_t = t`)으로 바꿔 (ii)만 제거한 조건이고, 이산 DDIM에서 그에 대응하는 손잡이가 바로 **τ를 어디에 놓느냐**다.

이 모드를 넣으면 4.4절 실험에서 "DDIM이 FM보다 나쁜 것 중 얼마가 곡률 탓이고 얼마가 스케줄 탓인가"를 **추가 학습 없이** 분해할 수 있다.

> 제약: **기존 동작을 절대 바꾸지 마라.** enum/문자열 값 추가만 하고, `regression_test.py` 와 `exp_steps.py` 가 그대로 통과해야 한다. 수정 후 반드시 `python -m scripts.regression_test` 를 돌려 확인할 것.

---

## 4. Phase 2 — sanity check와 regression test

**실험보다 이걸 먼저 통과시켜라.** 이 저장소의 기존 문화가 그렇다 (`regression_test.py`, `metrics_sanity.py`, `schedule_sanity.py`).

### 4.1 `scripts/fm_sanity.py` — 해석적 정답과 대조

**(a) 가우시안 케이스의 최적 속도장은 닫힌 형태로 존재한다.** `x0_noise ~ N(0, I)`, `x1_data ~ N(mu, sigma^2 I)` 가 독립이면 `(X_t, X_1 - X_0)` 가 결합 가우시안이므로:

```
v*(x, t) = mu + [ (t*sigma^2 - (1-t)) / (t^2*sigma^2 + (1-t)^2) ] * (x - t*mu)
```

- 검증: `t=1` 에서 계수 = 1 → `v* = x` (실제로 `E[X_1 - X_0 | X_1 = x] = x - 0`) ✓
- 검증: `t=0` 에서 계수 = −1 → `v* = mu - x` (실제로 `E[X_1 - X_0 | X_0 = x] = mu - x`) ✓
- **테스트**: `pi_1 = N(mu, sigma^2 I)` 로 학습한 모델의 `v_theta(x, t)` 를 위 해석해와 비교. 격자 위 상대 오차가 임계값 이하임을 assert. `metrics_sanity.py` 의 "analytic shift" 테스트와 같은 성격이다
- **테스트**: `KNNVelocityField` 도 같은 해석해에 수렴하는지 확인 (`h` 를 줄여가며 오차가 줄어드는지)

**(b) straightness / length_ratio 의 해석적 단위 테스트.** 합성 궤적 세 개로 두 지표가 서로 다른 것을 재고 있음을 확인한다:

| 합성 궤적 | `length_ratio` | `straightness` |
|---|---|---|
| 등속 직선: `z(t) = z_0 + t*(z_1-z_0)` | `1` (정확히) | `0` (정확히) |
| **직선인데 가속**: `z(t) = z_0 + t^2*(z_1-z_0)` | `1` (정확히) | `‖Δ‖² / 3` |
| 반원 (등각속도), 반지름 r | `pi/2 ≈ 1.5708` | `r²(pi² - 4) ≈ 5.8696 r²` |

- 세 값 모두 assert할 것 (이산화 오차 허용 범위를 명시)
- **두 번째 행이 이 테스트의 존재 이유다**: 두 지표가 같은 것을 재고 있지 않다는 것을 코드로 못 박는다

**(c) `KNNVelocityField` 두 형태의 일치.** `(x1_i - x0_i)` 가중평균 형태와 `(x1_i - z)/(1-t)` 형태가 `t ≤ 0.99` 에서 일치함을 확인.

### 4.2 `scripts/regression_fm.py` — 회귀 테스트

1. **궤적 변환 왕복 불변성**: `from_ddpm` 변환이 끝점(`xs[0]`, `xs[-1]`)을 바꾸지 않고, `ts` 가 `[0,1]` 단조 증가임을 assert
2. **1스텝 오일러 = 조건부 평균**: 잘 학습된 FM에서 `S=1` 샘플링 결과가 데이터 평균 근처로 뭉친다는 것을 확인 (논문 Figure 5의 `N=1` 관찰). `mean(z_1_pred)` 이 `mean(x1_data)` 에 가깝고 `std` 는 실제 데이터보다 훨씬 작음을 assert. **이건 버그가 아니라 정상 거동이다** — 그렇게 주석을 달아라
3. **시간 의존성 진단 (collapse 검출)**: 고정된 `x` 격자에 대해 `t` 를 스윕하며 `v_theta(x, t)` 를 계산하고,
   ```
   ratio = Var_over_t( v ) / Var_over_x( v )
   ```
   가 임계값 이상임을 assert. `ratio ~= 0` 이면 모델이 `t` 를 무시하고 있다는 뜻이다.
   - **1주차 network collapse의 FM 버전이다.** 앞서 말했듯 FM에서는 더 잘 숨으므로 이 테스트가 특히 중요하다
   - 해석적 가우시안 케이스에서는 `v*` 의 `t` 의존성을 정확히 알 수 있으니(4.1a의 계수가 `t`의 함수), 그 값과 비교하는 강한 버전도 가능하다. 가능하면 그쪽으로
4. **`alpha_uniform` 추가가 기존 것을 안 깼는지**: `python -m scripts.regression_test` 재실행 결과를 함께 보고

---

## 5. Phase 3 — 실험

기존 `exp_*.py` 의 구조·argparse 관례·저장 규칙·그림 파일명 규칙을 **그대로 따른다.** 모든 실험은 seed 반복 + error bar + noise floor를 포함한다.

### 5.1 `scripts/exp_curvature.py` — 궤적 곡률 비교 (4주차 핵심 실험 ①)

비교 조건 **네 개**:

| 조건 | 설명 | 재학습 필요? |
|---|---|---|
| `ddpm` | 1주차 ancestral sampling (확률적) | 기존 체크포인트 |
| `ddim` | η=0, linear τ | 기존 체크포인트 |
| `ddim_alpha_uniform` | η=0, `alpha_uniform` τ | 기존 체크포인트 |
| `fm` | Flow Matching, Euler | 새 체크포인트 |

- 각 조건마다 `S ∈ {5, 10, 20, 50, 100}` 에서 `straightness`(정규화 버전 포함)와 `length_ratio` 를 계산
- sampling seed 3개 이상 반복, mean ± std
- **noise floor**: 곡률 지표에는 분포 지표와 같은 의미의 floor가 없다. 대신 **하한 기준선**을 명시적으로 제시할 것:
  - 이론적 하한: 등속 직선 = (`length_ratio` 1.0, `straightness` 0.0)
  - 이산화 하한: FM 궤적을 `S=1000` 으로 풀었을 때의 값 (같은 모델에서 이산화 오차를 최소화한 값)
  - 이 둘을 그림에 기준선으로 그려라

**미리 세운 예측 (결과와 대조해서 README에 기록할 것)**:

1. `fm` 의 `length_ratio` 가 `ddim` 보다 낮을 것
2. `ddim_alpha_uniform` 은 `ddim` 대비 **`length_ratio` 는 거의 그대로, `straightness` 는 떨어질 것**
   - 근거: τ 재배치는 방문하는 점들의 집합을 크게 바꾸지 않고 시간 배분만 바꾼다. `length_ratio` 는 시간 매개변수화와 무관하므로 불변, `straightness` 는 의존하므로 개선
   - **이 예측이 맞으면 "곡률 탓 vs 스케줄 탓"이 실제로 분해된다는 증거다.** 틀리면 왜 틀렸는지 분석해서 쓸 것
3. `ddpm` 의 `length_ratio` 는 매우 클 것이고, 그 값은 곡률이 아니라 **확률적 노이즈에 지배된다**
   - 따라서 `ddpm` 을 다른 셋과 같은 축에서 "더 휘었다"고 비교하면 안 된다. 별도로 표시하고 caveat을 달아라. Rectified Flow 논문도 ODE끼리만 비교한다

### 5.2 `scripts/exp_fm_steps.py` — 스텝 수별 분포 품질 (4주차 핵심 실험 ②)

- `metrics/` 의 Fréchet / energy / MMD 를 그대로 재사용
- `S ∈ {1, 2, 5, 10, 20, 50, 100}` × 조건 4개 (5.1과 동일)
- **measurement noise floor를 반드시 함께 그릴 것.** README (b)절과 같은 방식(실제 분포의 독립 draw 두 개 사이의 지표), 같은 `n` 을 쓰고, `n` 을 명시할 것. README에 이미 "floor는 보편 상수가 아니라 `n` 에 의존한다"고 써 있으니 그 caveat을 유지해라
- sampling seed 3개 반복
- **예측**: `S` 가 작을 때 `fm` 이 유리하고, `S ≥ 50` 부근에서는 네 조건의 차이가 floor 근처로 뭉개질 것. README (b)절이 이미 `S ≥ 50` 에서 sampler 선택의 차이가 해석 불가능해진다고 보고했으므로, **그 결론이 FM에서도 성립하는지가 관심사다.** 성립하면 그렇게 쓰고, 유의한 차이가 없으면 "없다"고 쓸 것

### 5.3 `scripts/exp_reflow.py` — reflow (선택 과제이지만 강력 권장)

- `k = 0, 1, 2, 3` (`k=0` 은 원래 FM)에 대해 `straightness`, `length_ratio`, Fréchet/energy/MMD 를 모두 기록
- **`KNNVelocityField` 와 MLP 두 버전을 모두 돌릴 것.** 이게 이 실험의 진짜 가치다:
  - kNN 버전은 논문 Theorem 3.7의 이론적 거동(직선성이 단조 감소)을 재현해야 한다
  - MLP 버전은 추정 오차가 누적되어 어느 지점에서 무너질 것이다
  - **두 곡선의 갈라짐이 "이론 vs 근사 오차"의 분리다.** 논문 Figure 8이 CIFAR에서 보여준 것을 우리는 toy에서 훨씬 깨끗하게 볼 수 있다
- **`k` 를 5~10까지 밀어볼 것.** 논문은 `k ≤ 3` 에서 멈췄고, CIFAR에서 `k=3` 이 `k=2` 보다 나빴다(1스텝 FID 5.21 vs 4.85). **직선성은 계속 좋아지는데 분포 품질이 무너지는 지점이 있는지가 논문이 안 한 실험이고, toy 규모라 우리가 할 수 있다.** 있으면 그게 이번 주의 가장 좋은 결과물이다
- reflow 1회의 비용(쌍 생성 호출 수 + 재학습 스텝 수)을 **명시적으로 표에 기록할 것.** 논문이 이 비용을 NFE 표에 넣지 않아서 비판받는 지점이다

### 5.4 `scripts/exp_extrapolation.py` — 외삽 진단 (선택)

- `extrapolation_diagnostic` 으로 `z_hat_1(t)` 를 구하고, `t` 에 따른 이동량을 조건별로 비교
- 논문 Figure 10의 관찰: 2-rectified flow는 `z_hat_1` 이 `t` 와 거의 무관하고, sub-VP ODE는 `t ≈ 0.6` 은 되어야 형체가 잡힌다
- DDIM에 적용할 때는 `pred_x0` 를 쓰면 된다. 이 저장소에는 이미 `pred_x0` 계산이 있다 (README (e)절) — **재사용할 것.** "현재 시점에서 예측한 최종 데이터"라는 의미가 정확히 대응한다
- README (e)절의 `pred_x0` 증폭 관찰(`t=T-1` 에서 약 160배)과 이 진단이 어떻게 연결되는지 한 문단 쓸 것. 큰 `t`(= FM 시간축의 작은 `t`)에서 외삽이 불안정한 것과 같은 현상이다

### 5.5 `scripts/exp_smoothness.py` — 논문 Figure 7 재현 (선택, 저비용)

- `weight_decay ∈ {0, 1e-4, 1e-3, 1e-2}` 로 FM을 학습해서 `straightness` 와 분포 품질을 함께 측정
- 논문 관찰: **근사기를 매끄럽게 만들면 flow가 더 곧아진다.** 즉 직선화는 rectification 효과만이 아니라 근사기의 매끄러움에서도 온다
- 재현되면 좋은 결과, 안 되면 그것도 결과다. seed 반복하고 floor 넘는지 확인할 것

---

## 6. Phase 4 — README와 로드맵 갱신

### 6.1 Roadmap 섹션에 추가

기존 체크박스 형식과 파일 경로 표기 방식을 그대로 따른다.

```markdown
**Week 3 — Score-based SDE / Flow Matching (reading only)**
- [x] No implementation (reading week)

**Week 4 — Flow Matching (Rectified Flow)**
- [ ] Linear interpolation path + velocity target (`flow/path.py`)
- [ ] Velocity network reusing the week-1 MLP backbone (`flow/model.py`)
- [ ] Rectified Flow training objective (`flow/training.py`)
- [ ] Euler ODE sampler + trajectory recording (`flow/sampling.py`)
- [ ] kNN non-parametric velocity field, paper Eq. 5 (`flow/nonparametric.py`)
- [ ] Reflow (`flow/reflow.py`)
- [ ] Canonical trajectory representation + DDPM/DDIM adapter (`metrics/trajectory.py`)
- [ ] Straightness S(Z) + length ratio (`metrics/straightness.py`)
- [ ] `alpha_uniform` tau striding added to `ddpm/sampling.py`
- [ ] Analytic-Gaussian velocity field sanity check (`scripts/fm_sanity.py`)
- [ ] Regression tests incl. t-dependence / collapse check (`scripts/regression_fm.py`)
- [ ] Curvature comparison across DDPM/DDIM/DDIM-α-uniform/FM (`scripts/exp_curvature.py`)
- [ ] Step-count sweep with distribution metrics (`scripts/exp_fm_steps.py`)
- [ ] Reflow: kNN vs MLP, k up to 10 (`scripts/exp_reflow.py`)
```

### 6.2 Results 섹션에 새 항목 추가

기존 `(a)`~`(e)` 다음에 이어서 쓴다. **기존 절들의 문체를 그대로 흉내내라**:
- 무엇을 재사용했고 무엇을 재학습했는지 명시 (`exp_steps.py` 는 단일 체크포인트 재사용, `exp_schedule.py` 는 재학습이라고 구분해 쓴 것처럼)
- 표에 mean ± std, 마지막 줄에 measurement floor
- 그림 참조 `![...](assets/...)`
- 결론 문단 뒤에 **caveat 문단**을 붙일 것
- 유의하지 않으면 "not statistically significant" 라고 쓸 것

### 6.3 Notes / caveats 섹션에 추가할 항목

최소한 아래 네 개는 반드시 넣는다:

1. **표기 충돌**: `ddpm/` 는 `t=0`이 데이터, `flow/` 는 `t=0`이 노이즈. 저장소 안에 정반대 규약이 공존한다는 사실과 그 이유(각 논문의 관례를 따랐다), 변수 명명으로 방어한다는 점. 기존 Notes의 "Notation collision" 항목(DDIM의 `alpha_t` = 이 코드베이스의 `alpha_bar`)과 나란히 놓으면 자연스럽다
2. **`straightness` 는 시간 매개변수화 의존적이다**: 그게 의도된 동작이며, `length_ratio` 와 반드시 같이 봐야 한다는 것. 그리고 직선-가속 궤적이 그 차이를 드러내는 반례라는 것 (4.1b의 단위 테스트가 근거)
3. **`t=1` 처리 방식이 결과를 바꾼다**: `t_max` 절단 vs 마지막 스텝 외삽 중 무엇을 썼는지, 그 근거(최적 속도장의 `1/(1-t)` 정칙성 문제)
4. **DDPM의 `length_ratio` 는 곡률이 아니라 노이즈를 잰다**: 확률적 궤적을 ODE 궤적과 같은 축에서 비교하면 안 된다

### 6.4 Usage 섹션에 새 커맨드 추가

기존 주석 스타일(`# 무엇을 하는지 한 줄`)을 유지한다.

---

## 7. 하지 말 것

- **`ddpm/` 의 기존 동작을 바꾸지 마라.** 예외는 3.3절의 `alpha_uniform` 추가 하나뿐이고, 그것도 순수 추가여야 한다. 수정 후 `regression_test.py` 통과를 확인해라
- **`metrics/` 의 기존 export를 지우거나 시그니처를 바꾸지 마라.** 필요하면 제안하고 승인을 받아라
- **논문 하이퍼파라미터를 검증 없이 복사하지 마라.** 특히 kNN 대역폭 `h=1` (논문 값)은 우리 데이터 스케일에 안 맞을 가능성이 높다
- **단일 실행 결과로 결론 쓰지 마라.** README (c)절에 이미 전례가 있다 — 단일 seed에서 15배 차이가 보였다가 seed 반복 후 완전히 사라진 사례
- **`diffusers` / `einops` 쓰지 마라**
- **CUDA 코드 경로 만들지 마라.** `.to(device)` 정도는 괜찮지만 GPU 전제 최적화는 불필요
- **"FM이 DDIM보다 좋다"를 결론으로 미리 정해놓고 쓰지 마라.** 우리 관심사는 *어디서* 좋고 *왜* 좋은가이고, 유의하지 않으면 유의하지 않다고 쓰는 것이다

---

## 8. 완료 기준

1. `python -m scripts.regression_test` 통과 (기존 것이 안 깨졌음)
2. `python -m scripts.fm_sanity` 통과 (해석해 대조 + 지표 단위 테스트)
3. `python -m scripts.regression_fm` 통과 (변환 불변성, 1스텝 거동, t-의존성)
4. `python -m scripts.exp_curvature` / `exp_fm_steps` 가 CPU에서 10분 이내로 완주하고 `assets/` 에 그림을 남긴다
5. README의 Roadmap · Results · Notes · Usage 가 모두 갱신되어 있고, **5.1절의 예측 1~3 각각에 대해 맞았는지 틀렸는지가 명시적으로 적혀 있다**
6. 최종 보고에 다음을 포함:
   - 실제 관측된 곡률 수치 표
   - 5.1절 예측 대조 결과 (특히 예측 2 — τ 재배치가 두 지표를 다르게 움직였는가)
   - reflow에서 분포 품질이 무너지기 시작하는 `k` (찾았다면)
   - **원래 계획에서 벗어난 지점과 그 이유** (예: `h` 값을 논문과 다르게 정한 근거)

---

## 9. 작업 순서 요약

```
Phase 0  코드베이스 파악 → 보고 → [승인 대기]
Phase 1  flow/ 패키지 + metrics/ 확장 + alpha_uniform 추가
Phase 2  fm_sanity.py, regression_fm.py 통과시키기  ← 여기까지 되면 절반 이상 끝
Phase 3  exp_curvature.py, exp_fm_steps.py → (선택) exp_reflow.py, exp_extrapolation.py, exp_smoothness.py
Phase 4  README 갱신 + 최종 보고
```

각 Phase가 끝날 때마다 무엇을 했고 무엇이 남았는지 짧게 보고할 것. Phase 2를 통과하지 못한 상태로 Phase 3에 들어가지 마라.
