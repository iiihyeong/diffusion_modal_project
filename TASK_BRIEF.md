# Task Brief — Week 6: LDM 완성 (Phase 1만 — latent 위에서 FM 학습 + 생성 파이프라인)

## 스펙 원본 (재기술하지 말고 이 파일을 직접 읽을 것)
- `WEEK6_LDM_SPEC.md` (레포 루트) — 전체 스펙. **이 브리핑은 Phase 1(1-1~1-4)만 다룬다.**
- `README.md`의 Week 5 (d)절(575-605행)·(g)절(633-658행) — 이번 주 출발점.
- 이전 주 진행 이력: `TASK_BRIEF_WEEK4_ARCHIVE.md` (Week 4 완료본, 참고용으로 보존)

## 범위 명시
- 이번 TASK_BRIEF.md는 **Phase 1(1-1 ~ 1-4)만** 구현 대상으로 삼는다.
- Phase 2(2-1~2-4)와 Phase 2 선택 항목은 스펙 원문에 이미 있으므로 여기서 체크리스트로
  재작성하지 않는다 — 이 문서 맨 아래 "다음 단계" 절에 목차만 남긴다.
- Phase 1 sanity check(1-4) 통과 후 **여기서 멈추고 사용자에게 보고**, Phase 2 진행 여부를
  확인받는다 (스펙 51-53행 요구사항 그대로).

---

## 코드 확인 결과 (근거 file:line, 이름 추측 금지 원칙 적용)

### 1. `vae/cache.py` — `load_latent_cache`
- 시그니처: `load_latent_cache(path: str, flatten: bool = False)` (`vae/cache.py:52`)
- 반환값: `(latents, meta)` — `latents`는 `flatten=False`면 `(N,4,H,W)`, `flatten=True`면
  `(N, C*H*W)` (`vae/cache.py:62-77`). `meta`는 **dict** (dataclass가 아니라 `asdict()`된 것,
  `vae/cache.py:49`).
- `LatentCacheMeta` 필드 (`vae/cache.py:23-36`): `scaling_factor: Optional[float]`,
  `latent_mean: Optional[list]`, `latent_std: Optional[list]` 모두 실제로 존재.
  **실측 확인** (`assets/vae_latents_B.pt`를 직접 `torch.load`해서 확인함):
  ```
  latents.shape = (5000, 4, 16, 16), dtype=float32
  meta['scaling_factor'] = 0.19370857608652983   # 스칼라 1개 (채널별 아님)
  meta['latent_mean']    = [4.0028, -1.8964, 1.7900, 1.3192]   # 채널별 4개, RAW(비스케일) 값
  meta['latent_std']     = [4.8767, 5.8799, 4.0151, 3.7897]    # 채널별 4개, RAW 값
  ```
  README (d)절 표(579-583행)와 정확히 일치. `assets/vae_latent_config.json`도 동일 값을
  `per_channel_mean`/`per_channel_std`/`scaling_factor` 키로 중복 보관 (커밋됨, `.pt`는
  `.gitignore`로 제외됨 — `.gitignore` 확인함, `*.pt`/`*.pth` 라인 존재).
  **중요**: `scaling_factor`는 전역 스칼라 1개이지 채널별이 아니다. `latent_mean`은 raw
  latent 스케일(스케일링 적용 전) 기준 채널별 평균이다. 이 둘을 섞어 쓸 때 스케일이
  안 맞을 수 있으니 아래 "설계 결정 2" 참고.

### 2. `flow/training.py` — `train_flow_matching`
- 시그니처 (`flow/training.py:19-21`):
  ```python
  train_flow_matching(model, data_sampler, *, steps, batch_size, lr,
                       weight_decay=0.0, seed=0, t_eps=0.0, log_every=500)
  ```
- `data_sampler` 계약: `callable(batch_size) -> Tensor` shape `(batch_size, data_dim)`
  (`flow/training.py:35-37`). **`data_dim`은 어디에도 하드코딩되어 있지 않다** — 전부
  `data_sampler`가 반환하는 텐서의 shape에서 자연히 결정됨.
- loss 계산 (`flow/training.py:62-69`): `x0_noise = torch.randn_like(x1_data)` —
  **zero-mean 가정이 코드 레벨로 실제로 존재함을 확인**. `x1_data`(latent)가 채널별로
  mean이 0이 아니면(README (d)절 caveat, ch0 mean=4.00 ≈ 자기 std 4.88), 노이즈(zero-mean)와
  데이터(off-center)를 직접 짝짓는 인터폴레이션 `xt = t*x1_data + (1-t)*x0_noise`이
  이 불일치를 그대로 학습 목표에 반영하게 됨 — 스펙 17행이 지적한 문제가 코드로 실측 확인됨.
- 반환값: `losses` — **step별 loss를 담은 list[float]를 실제로 반환함** (`flow/training.py:59,75,79`),
  로깅만 하는 게 아님. smoke test에서 loss 감소를 확인할 때 이 반환값을 그대로 쓰면 됨.

### 3. `flow/model.py` — `VelocityNet` / `ddpm/model.py` — `MLPDenoiser`
- `VelocityNet.__init__(self, base_model: nn.Module, t_scale: int)` (`flow/model.py:43-61`) —
  `t_scale`은 **기본값 없음, 필수 인자** (임베딩 인덱스 스케일, `T-1` 전달 관례,
  `scripts/train_toy_fm.py:60`가 `t_scale=TIMESTEPS-1`로 사용하는 게 실례).
- `MLPDenoiser.__init__(self, data_dim=2, time_embed_dim=32, hidden_dim=128, num_layers=4)`
  (`ddpm/model.py:24`) — **`data_dim`은 생성자 인자일 뿐 코드 어디에도 하드코딩 안 됨**
  (`input_proj = nn.Linear(data_dim, hidden_dim)`, `output_proj = nn.Linear(hidden_dim, data_dim)`,
  `ddpm/model.py:36,44`). 2D toy 기본값(`hidden_dim=128, num_layers=4`)은 그대로 latent에도
  적용 가능하지만 아래 파라미터 수 비교대로 용량 부족 위험이 있음.

**파라미터 수 실측** (`MLPDenoiser` 실제 인스턴스화해서 `sum(p.numel())`로 계산):

| data_dim | hidden_dim | num_layers | 파라미터 수 |
|---|---|---|---|
| 2 (기존 2D toy 기준선) | 128 | 4 | 87,426 |
| 1024 | 128 | 4 | 350,080 |
| 1024 | 256 | 4 | 862,976 |
| 1024 | 384 | 4 | 1,539,712 |
| 1024 | **512** | **4** | **2,380,288** |
| 1024 | 512 | 6 | 2,905,600 |
| 1024 | 768 | 4 | 4,552,960 |

`data_dim`을 2→1024로만 올리고 `hidden_dim=128`을 그대로 두면 파라미터는 4배 늘지만
(입/출력 projection만 커짐), **은닉층 자체는 여전히 128폭 병목**이다 — 1024차원 데이터가
매 층 128차원으로 눌렸다 펴지는 구조라 용량 부족(underfit) 위험이 스펙이 지적한 그대로
실측 근거로도 뒷받침됨. → 설계 결정 3 참고.

### 4. `flow/sampling.py` — `euler_sample`
- 시그니처 (`flow/sampling.py:17-18`):
  `euler_sample(model, x0_noise, *, S, t_max=1.0, return_trajectory=False, final_extrapolate=False)`.
- `data_dim`에 대한 가정 없음 — 전부 `x0_noise.shape`에서 유도 (`z = x0_noise`,
  `torch.full((z.shape[0], 1), ...)`, `flow/sampling.py:55-60`). 반환 shape은
  `x0_noise.shape`와 동일. **latent용으로 수정 없이 그대로 재사용 가능**, 스펙 33행
  "기존 ODE 샘플러 재사용"과 일치.

### 5. `vae/pretrained.py` — 디코더 인터페이스
- `decode(vae, latents) -> images_01` (`vae/pretrained.py:110-124`): 입력은
  `(N, 4, H/8, W/8)` **raw(스케일 안 된) latent** — `encode()`가 반환하는 것과 같은 단위.
  내부적으로 `vae.decode(latents).sample`(→ `[-1,1]`) 후 `from_vae_output`으로 `[0,1]`
  변환(클램프 없음, `vae/pretrained.py:73-86`).
- **latent은 flatten 안 된 `(N,4,H,W)` 형태로 넣어야 함** — FM 파이프라인은 flatten된
  `(N,1024)`로 학습/샘플링하므로, decode 직전에 반드시 `.reshape(N,4,16,16)`으로
  되돌려야 함 (안 하면 `vae.decode`가 shape 에러를 내거나 조용히 틀린 shape으로 깨짐).
- 스케일 규약: `[0,1]` 이미지 스케일이 이 프로젝트 전역 규약, VAE 인코더/디코더 경계에서만
  `[-1,1]` 사용 (README 492-495행 NOTATION, `vae/pretrained.py:5-13` docstring과 일치 확인).

### 6. `assets/vae_latents_B.pt`, `assets/vae_latent_config.json` — 존재 확인
둘 다 실제로 존재하며 내용은 위 "1."에서 실측한 그대로. latent 개수 5000, shape
`(5000,4,16,16)`, `scaling_factor=0.19370857608652983`.

### 7. 기존 sanity 스크립트 스타일 (`scripts/vae_sanity.py` 기준, 가장 최근/가장 근접한 선례)
- `argparse` + `python -m scripts.xxx` 실행 (`scripts/vae_sanity.py:6,31-35`).
- 개별 `check_*()` 함수, 각각 `assert`와 함께 **왜 그 threshold인지 주석으로 근거 남김**
  (예: `PSNR_THRESHOLD_DB = 28.0`은 실측 36.18dB에서 ~8dB 마진 뺀 것, `scripts/vae_sanity.py:16-25`).
  통과 시 `print(f"[PASS] ...")`, `main()`에서 순서대로 호출 후 마지막에 종합 메시지.
- `scripts/train_toy_fm.py`(체크포인트 저장 스크립트 선례)는 `torch.save(model.state_dict(), ...)`,
  loss curve는 `ddpm.utils.plot_loss_curve` + `plt.savefig(...)` 패턴 사용
  (`scripts/train_toy_fm.py:66-69`).

---

## 설계 결정 (근거 포함, 최종 세부값은 implementer 재량)

### 결정 1 — `scale_only` / `scale_and_center` toggle은 새 모듈 `vae/latent_transform.py`에 구현

**`vae/cache.py`를 확장하지 않고 새 모듈을 만든다.** 근거:
- `vae/cache.py`의 자체 docstring이 이미 명시적으로 "raw latents stay the single source of
  truth"라는 설계 원칙을 선언함 (`vae/cache.py:6-10`) — 전처리 로직을 섞으면 이 원칙이 깨짐.
- 전처리는 **forward(정규화)와 inverse(역변환) 한 쌍**이 항상 같이 다녀야 안전한데
  (스펙 21행 "역변환을 빠뜨리면 조용히 이상해지는 버그"), 이 쌍을 캐시 I/O 코드와
  분리해두면 결정 4의 순서 실수를 훨씬 눈에 띄게 만들 수 있음.
- `vae/` 패키지 안에 두는 이유: 이 변환은 latent의 `meta`(scaling_factor, latent_mean) 계약에
  강하게 결합돼 있고, decode 파이프라인(`vae/pretrained.py`)과도 짝을 이뤄야 하므로
  `flow/`보다 `vae/`에 두는 게 자연스러움 (Week 5가 이미 `vae/`를 "새 패키지"로 연 선례를 따름).

**제안 시그니처** (구현자가 그대로 쓰거나 조정):
```python
def normalize_latents(latents_raw, meta, mode: str) -> torch.Tensor:
    """mode in {"scale_only", "scale_and_center"}.
    latents_raw: (N, C, H, W) — flatten 되기 전 형태로 받을 것 (아래 결정 4 참고)."""

def denormalize_latents(latents_norm, meta, mode: str) -> torch.Tensor:
    """normalize_latents의 정확한 역변환."""
```

### 결정 2 — centering에 쓸 mean은 raw-scale `meta["latent_mean"]`을 그대로 사용해도 수학적으로 안전함 (스칼라 scaling_factor 덕분)

`scaling_factor`가 **채널별이 아니라 전역 스칼라 1개**이므로 (위 "1." 실측 확인),
"스케일링 먼저 → mean 빼기"(스펙 19행 문구)와 "mean 빼고 → 스케일링"은 대수적으로 동일하다:
```
(raw - mean) * sf  ==  raw*sf - mean*sf
```
따라서 구현은 어느 순서로 짜도 무방하지만(관례상 `(raw - mean) * scaling_factor`가 더
읽기 쉬움), **역변환은 반드시 반대 순서**여야 함 → 결정 4.

### 결정 3 — 네트워크 크기: `hidden_dim=512, num_layers=4` (2,380,288 파라미터)를 권고, 근거는 위 표

- `data_dim`을 2→1024로 늘리기만 하고 `hidden_dim=128`을 유지하면 입/출력 projection만
  커지고 은닉층 폭은 그대로 128 — 1024차원 latent가 4배 좁은 통로를 매 층 통과하는 구조.
- `hidden_dim=512`는 2D-toy 기준선(87,426) 대비 **~27배** 파라미터, 은닉층 폭도
  128→512로 **4배** 넓어져 `data_dim` 증가(512배, 2→1024)를 부분적으로 흡수함.
- CPU-only 환경이므로 학습 스텝 시간을 **smoke run에서 먼저 측정**하고(이 프로젝트의
  "측정 먼저" 원칙), 너무 느리면 384(1.54M) 또는 256(0.86M)으로 낮추는 것을 권장.
  최종 값은 implementer가 정하되, **결정 근거(파라미터 수, 측정한 스텝 시간)를
  README에 반드시 남길 것**.
- `num_layers`는 기본값 4를 유지 권장 (깊이보다 폭이 이번 병목의 원인이라는 진단과 일치).

### 결정 4 — decode 역변환 순서 (정확히 이 순서, 반대로 하면 안 됨)

**스케일 역변환 → centering 역변환** 순서 (forward가 `(raw-mean)*sf`였다면, inverse는
`normalized/sf + mean` — 나눗셈이 덧셈보다 먼저):

```
forward (scale_and_center): normalized = (raw - mean) * scaling_factor
inverse                   : raw        = normalized / scaling_factor + mean

forward (scale_only): normalized = raw * scaling_factor
inverse             : raw        = normalized / scaling_factor
```

파이프라인 전체 순서 (1-3):
1. `euler_sample(...)`로 나온 샘플은 `(N, 1024)` — **flatten된 정규화 latent**.
2. `.reshape(N, 4, 16, 16)`으로 **먼저 unflatten** (VAE 디코더가 spatial shape을 요구하므로).
3. `denormalize_latents(...)`로 위 inverse 공식 적용 → raw latent 복원.
4. `vae.pretrained.decode(vae, raw_latents)` 호출 → `(N,3,H,W)` `[0,1]` 이미지.

**주의(flatten 순서 함정)**: `meta["latent_mean"]`은 채널별 4개 값이다. `(N,4,16,16)`을
`.reshape(N,-1)`로 flatten하면 순서는 `c*H*W + h*W + w`(채널 우선, PyTorch 기본 row-major)이므로,
평균을 **flatten된 1024 벡터에 직접 빼려면** 채널별 값을 `repeat_interleave(H*W)`해서
1024개로 늘려야 함 — 실수하기 쉬움. **권장: `normalize_latents`/`denormalize_latents`는
반드시 `(N,C,H,W)` 형태에서 동작하게 만들고(`mean`을 `(1,C,1,1)`로 reshape해서 자연 broadcast),
flatten은 그 변환이 끝난 뒤 FM 파이프라인에 넘기기 직전에만 수행할 것.** 즉:
```
raw (N,4,16,16) → normalize (still N,4,16,16) → flatten → FM 학습/샘플링 → unflatten → denormalize → decode
```

### 결정 5 — `flow/training.py` 등 기존 코드 확장: **필요 없음, 그대로 재사용**

직접 코드를 읽어 확인한 결과 (위 "2.","3.","4." 참고), `flow/training.py`,
`flow/model.py`, `ddpm/model.py`, `flow/sampling.py`, `flow/path.py` 어디에도
`data_dim=2`나 2D 전용 가정이 하드코딩돼 있지 않다 — 전부 `data_sampler`/입력 텐서의
실제 shape을 따라간다. README (g)절의 주장(637-639행)이 코드 레벨로 재확인됨.
**→ Phase 1은 새 스크립트/새 모듈만 추가하고, 기존 `flow/`, `ddpm/`, `vae/pretrained.py`,
`vae/cache.py`는 한 줄도 수정하지 않는다.** (스펙 6행의 "왜 수정이 필요했는지 README에
남길 것" 요구사항은 이번 Phase 1에는 해당 사항 없음 — 수정이 없었다는 사실 자체를
README에 남길 것.) 2D toy 경로는 애초에 건드리지 않으므로 깨질 여지가 없다.

### 결정 6 — 체크포인트/출력 파일 네이밍

기존 관례(`flow_{dist}_seed{seed}.pth`, `scripts/train_toy_fm.py:65-70`)를 그대로 확장:

| 산출물 | 경로 패턴 |
|---|---|
| FM 체크포인트 | `assets/flow_latent_{mode}_seed{seed}.pth` (`mode` = `scale_only` \| `scale_and_center`) |
| loss curve | `assets/flow_loss_latent_{mode}_seed{seed}.png` |
| 생성+디코딩된 이미지 그리드 | `assets/ldm_samples_{mode}_seed{seed}.png` |

Phase 1의 smoke run(sanity check)은 결과를 영구 저장할 필요 없음(체크포인트 저장은
Phase 2 본 학습부터) — `scripts/vae_sanity.py`처럼 stdout `[PASS]`/`[FAIL]`만 출력.

---

## Phase 1 산출물 체크리스트

- [ ] `vae/latent_transform.py` (신규) — `normalize_latents`, `denormalize_latents`,
      `mode in {"scale_only", "scale_and_center"}`, 기본값 `scale_and_center`
      (zero-mean 정합성 근거를 docstring에 남길 것, 스펙 20행).
- [ ] `scripts/train_latent_fm.py` (신규, `scripts/train_toy_fm.py` 패턴 따름) —
      `load_latent_cache(..., flatten=False)` → `normalize_latents` → flatten →
      `data_sampler` 구성 → `MLPDenoiser(data_dim=1024, hidden_dim=<결정3 참고>)` →
      `VelocityNet(base, t_scale=...)` → `train_flow_matching(...)` → 체크포인트/loss
      curve 저장(결정 6 네이밍). `--mode {scale_only,scale_and_center}` argparse 옵션 필수
      (Phase 2 ablation에서 재사용).
- [ ] `scripts/generate_latent_samples.py` (신규) — 체크포인트 로드 →
      `euler_sample` → unflatten → `denormalize_latents` → `vae.pretrained.decode` →
      이미지 저장(결정 6 네이밍). sanity check 스크립트가 import해서 재사용할 수 있게
      핵심 로직을 함수로 분리해둘 것 (e.g. `generate_and_decode(model, meta, mode, n, S)`).
- [ ] `scripts/latent_fm_sanity.py` (신규, `scripts/vae_sanity.py` 스타일) — 아래
      "Phase 1 sanity check assert 목록" 그대로 구현, `python -m scripts.latent_fm_sanity` 실행.
- [ ] README에 `## Week 6 — LDM (Latent Space Generation)` 섹션 추가 (Phase 1 부분만,
      Phase 2는 "다음 단계, 미시작"으로 명시), (g)절 인터페이스 계약이 실제로 수정 없이
      맞았는지 확인 결과 포함.

## Phase 1 sanity check assert 목록 (`scripts/latent_fm_sanity.py`)

1. **Shape 무결성 (smoke run 전 구간)**: 캐시 로드(`(5000,4,16,16)`) → `normalize_latents`
   (shape 불변 확인) → flatten(`(5000,1024)`) → `data_sampler(batch_size)`가
   `(batch_size,1024)` 반환하는지 → `MLPDenoiser(data_dim=1024,...)` forward 성공 →
   `train_flow_matching(..., steps=~200~500)`이 shape 에러 없이 끝까지 도는지.
2. **Loss 감소**: `train_flow_matching`이 반환하는 `losses`(list[float])에서, 초반
   구간 평균(e.g. 처음 10%)과 후반 구간 평균(e.g. 마지막 10%)을 비교해
   `mean(losses[-k:]) < mean(losses[:k])`를 assert (짧은 smoke run이라 완만한 margin 사용,
   `regression_test.py`류의 "실측값 대비 느슨한 bound" 관례를 따를 것).
3. **생성 latent 유한성**: `euler_sample(model, randn(...), S=~20)` 결과에
   `torch.isfinite(latents).all()` assert (NaN/Inf 없음).
4. **디코딩 이미지 값 범위**: `denormalize_latents` → `vae.pretrained.decode` 결과에
   `torch.isfinite(images).all()`과, 과도한 발산이 없는지(e.g. `images.abs().max()`가
   합리적 상한 이내 — 클리핑 전 값이므로 정확히 `[0,1]`은 아니어도 되지만 폭주는 안 됨)
   assert.
5. **역변환이 실제로 효과가 있는지 직접 확인**: 같은 샘플링된 latent를
   (a) `denormalize_latents` 적용 후 decode한 결과와
   (b) `denormalize_latents`를 **생략하고** 바로 decode한 결과를 비교,
   두 결과가 유의미하게 다름을 assert (e.g. `(img_a - img_b).abs().mean()`이 0에 가깝지
   않음) — "역변환이 무의미한 코드가 아님"을 스펙 45행 요구사항 그대로 실측 확인.

**이 5가지가 전부 통과해야 Phase 1 완료로 보고한다.** 실패 시 원인을 README에 남기고
고칠 수 있으면 고친 뒤 재확인 (스펙 47행).

---

## 검증 기준 (verifier가 이 기준으로 확인)

- [ ] `vae/latent_transform.py`의 `normalize_latents`/`denormalize_latents`가 서로 정확한
      역함수 관계인지 (round-trip: `denormalize(normalize(raw)) == raw`, 부동소수 오차
      이내) — 두 모드(`scale_only`, `scale_and_center`) 모두.
- [ ] `scale_and_center`가 기본값으로 설정돼 있고, 그 이유가 코드 주석 + README에 남아있는지.
- [ ] `flow/`, `ddpm/`, `vae/cache.py`, `vae/pretrained.py` 기존 파일이 **수정되지 않았는지**
      (git diff 또는 파일 비교로 확인 — 결정 5에 따라 수정 불필요하다고 판단했으므로).
- [ ] 2D toy 경로(`scripts/train_toy_fm.py`, `python -m scripts.regression_fm`,
      `python -m scripts.fm_sanity`)가 여전히 통과하는지 (회귀 없음 확인).
- [ ] `python -m scripts.latent_fm_sanity` 전체 통과 (위 5개 assert).
- [ ] decode 역변환 순서(스케일 역변환 → centering 역변환)가 코드에 정확히 그 순서로
      구현됐는지, flatten/unflatten 위치가 결정 4의 순서(정규화는 `(N,C,H,W)`에서,
      flatten은 그 이후)를 따르는지.
- [ ] 체크포인트/이미지 파일이 결정 6의 네이밍 컨벤션을 따르는지.

## 가정
- `MLPDenoiser`/`VelocityNet`의 정확한 `hidden_dim` 최종값은 implementer가 smoke run
  스텝 시간을 측정한 뒤 결정 — 기본 권고는 `hidden_dim=512, num_layers=4` (결정 3).
- Phase 1의 smoke run 스텝 수(200~500)와 배치 크기는 CPU 스텝 시간 실측 후 implementer가
  구체적 값을 정함 — "수백 스텝"이라는 스펙 문구(41행) 범위 내에서 자유.
- `euler_sample`의 smoke-run `S`(스텝 수)는 20 정도를 제안 — Phase 1은 파이프라인 정합성
  확인이 목적이지 샘플 품질 확인이 아니므로 크게 중요하지 않음.
- `t_scale`(VelocityNet 생성자 인자)은 기존 관례를 따라 `999`(`TIMESTEPS-1`, T=1000) 사용을
  제안 — latent FM도 continuous-time이므로 이 값 자체가 결과에 큰 영향은 없음
  (`flow/model.py:29-40`의 DIRECTION CAVEAT 참고).

---

## 다음 단계 — Phase 2 (아직 시작 안 함, 목차만)

Phase 1 sanity check 통과 확인 + 사용자 승인 후 별도 브리핑 예정. 스펙 원문
(`WEEK6_LDM_SPEC.md` 57-97행) 참고:

- 2-1. 본 학습 + loss curve + 샘플 grid 시각화
- 2-2. Latent centering ablation (`scale_only` vs `scale_and_center`, `metrics/frechet.py` 재사용)
- 2-3. 픽셀 vs latent 비교 (스텝 타임 측정 먼저 → 옵션 A/B 결정)
- 2-4. Latent 궤적 곡률 (`metrics/trajectory.py`, `metrics/straightness.py` 재사용)
- Phase 2 선택 항목 (DDPM-latent, U-Net 백본, VQ-f4 재현, latent reflow) — 필수 항목 완료 후
  시작 전 별도 확인 필요
