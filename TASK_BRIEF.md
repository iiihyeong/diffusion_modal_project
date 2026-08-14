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

## Phase 2 — 실험 (Phase 1 통과·커밋 완료, 사용자 승인 하에 시작)

### 스펙 원본
`WEEK6_LDM_SPEC.md` 57-97행 (2-1~2-4). Phase 2 선택 항목(91-96행, DDPM-latent/U-Net/VQ-f4/latent
reflow)은 이번 브리핑 범위 밖 — 필수 4개(2-1~2-4) 완료 후 별도 확인 필요, 여기서 다루지 않는다.

### 이미 승인된 것 (재논의 불필요, PM 지시 그대로)
- 2-1(본 학습) 스텝 예산: **20,000 스텝**, `train_seed ∈ {0,1,2}`. 근거: 실측 스텝 시간
  (`hidden_dim=512, batch_size=64, data_dim=1024`, CPU) ≈ 8.55~10ms/step
  (`scripts/latent_fm_sanity.py:45-50`에 10ms/step로 기록, PM 브리핑에 8.55ms/step로 기록 — 같은
  자릿수, 오차 범위 내) → 20000스텝 ≈ 171~200초(3분 내외)/run, 3 seed 합쳐도 ~9~10분.
- 2-2(centering ablation)에도 동일 예산 적용: `scale_only`/`scale_and_center` × 3 seed = 6 run,
  각 ~3분 → 총 ~17~20분.

### 코드 확인 결과 (근거 file:line)

1. **`scripts/train_latent_fm.py`, `scripts/generate_latent_samples.py`는 이미 존재하고 Phase 2
   요구사항을 그대로 만족한다 — 새 스크립트 불필요.**
   - `train_latent_fm.py`는 `argparse`로 `--mode {scale_only,scale_and_center}`, `--seed`,
     `--steps`(기본 3000, `train_latent_fm.py:47` — Phase 2는 `--steps 20000`으로 오버라이드),
     `--hidden-dim`(기본 512), `--batch-size`(기본 64)를 이미 받는다 (`train_latent_fm.py:41-55`).
     체크포인트(`assets/flow_latent_{mode}_seed{seed}.pth`, 하이퍼파라미터 포함해서 저장,
     `train_latent_fm.py:94-104`)와 loss curve(`assets/flow_loss_latent_{mode}_seed{seed}.png`,
     `train_latent_fm.py:106-109`)도 이미 결정 6 네이밍 그대로 저장한다.
   - `generate_latent_samples.py`는 체크포인트 로드(`load_checkpoint`, `generate_latent_samples.py:32-43`
     — `data_dim`/`hidden_dim`/`num_layers`/`t_scale`을 체크포인트에서 그대로 복원하므로 **latent
     전용이 아니다, pixel 체크포인트도 같은 포맷이면 재사용 가능** → 2-3/2-4에서 활용)와
     이미지 grid 저장(`vutils.make_grid` + `save_image`, `generate_latent_samples.py:116-120`)까지
     끝나 있다. `generate_and_decode(model, meta, mode, n, S, ...)`가 핵심 로직을 함수로 분리해
     둔 것도 확인 (`generate_latent_samples.py:47-90`) — 2-2/2-4에서 재사용.
   - **결론: 2-1은 새 코드 없이 기존 두 스크립트를 파라미터만 바꿔 실행하면 된다.**

2. **`metrics/frechet.py`는 실제로 data-agnostic하다.** `frechet_distance`/
   `frechet_distance_from_samples`는 순수 numpy 선형대수(`frechet.py:14-74`)로, `mu`/`sigma`의
   차원 `d`에 대한 가정이 코드 어디에도 없다 (`np.atleast_1d`/`np.atleast_2d`로 shape만 맞춤,
   `frechet.py:37-40`). 모듈 docstring도 이를 명시 (`frechet.py:7-9`, "Feeding it 2D toy
   coordinates ... and InceptionV3 activations ... later requires no changes here"). **1024차원
   flatten latent에 그대로 적용 가능, feature extractor(`IdentityFeatures`)조차 필요 없음** —
   이미 벡터이므로 `frechet_distance_from_samples(x1, x2)`에 `(n,1024)` 배열을 바로 넣으면 됨.
   `metrics/__init__.py:20-42`에서 `energy_distance`/`mmd`(divergence.py)도 같이 export.

3. **`metrics/floor.py`의 `measurement_floor`는 latent에 그대로 재사용 불가능** —
   `data.toy.get_toy_distribution`에 하드코딩돼 있다 (`floor.py:14,36-37`). latent는 고정된
   5000개 캐시 풀이지 재추출 가능한 분포가 아니므로, 2-2 스크립트에 **캐시를 두 개의 독립
   부분집합으로 나눠 frechet/energy/mmd를 재는 로컬 floor 함수**를 새로 작성해야 한다
   (아래 결정 8).

4. **`flow/sampling.py`의 `euler_sample`은 `return_trajectory=True`를 지원한다**
   (`sampling.py:17-18,44-51,68-72`) — `trajectory`는 `z_0`(t=0)부터 `z_S`(t=1)까지의 리스트,
   ddpm.sampling과 같은 컨벤션. **latent FM 궤적에 수정 없이 그대로 사용 가능.**

5. **`metrics/trajectory.py`의 `from_flow(xs, ts, name)`** (`trajectory.py:31-54`)이 정확히 이
   `euler_sample(..., return_trajectory=True)` 출력을 감싸도록 설계돼 있다 (docstring이 그렇게
   명시, `trajectory.py:31-33`). `ts`는 직접 만들어야 함: `np.linspace(0, t_max, S+1)`
   (`trajectory.py:40-42`). `metrics/straightness.py`의 `straightness`/`length_ratio`/`step_cv`
   (`straightness.py:39,79,95`)는 이 `Trajectory`를 받는다 — latent 벡터든 pixel 벡터든 차원에
   무관하게 동작 (모두 `xs.shape[-1]`에 대한 가정 없이 `axis=-1`로 reduce).

6. **Week 4 선례 확인**: `scripts/exp_curvature.py` + `scripts/_curvature_common.py`가 정확히
   이 패턴(궤적 생성 → `from_flow`/`from_ddpm` → straightness 계열 지표, train/sampling seed
   variance decomposition)의 기존 구현이다. `_curvature_common.py:56-69`의 `sample_trajectory`
   FM 분기(`euler_sample(model, x0_noise, S=S, return_trajectory=True)` → `from_flow`)가 2-4에서
   그대로 참고할 템플릿. `exp_curvature.py:49-70`의 `variance_decomposition`(train_std/sampling_std
   분리)도 재사용 가능한 패턴.

7. **`scripts/exp_schedule.py`가 2-2(ablation) 구조의 정확한 선례**: 조건별(스케줄→모드로 치환)
   체크포인트 학습(`subprocess.run`으로 기존 학습 스크립트 shelling out, `train_one`,
   `exp_schedule.py:59-76`, `--skip-train`로 기존 체크포인트 재사용 가능,
   `exp_schedule.py:55,61-63`), training variance/sampling variance 분리
   (`exp_schedule.py:230-248`), measurement floor 대비 유의성 판정
   (`spread_overlaps`/`both_near_floor`, `exp_schedule.py:150-156`) 패턴을 그대로 latent
   centering 비교에 이식.

8. **`vae/datasets.py`의 `load_cifar10(n_samples, upsample_to, random_state)`**
   (`datasets.py:24-53`)은 CIFAR-10을 VAE 없이 직접 `[0,1]` 텐서로 로드하고, `upsample_to`는
   실제로는 `F.interpolate`(양방향 리사이즈)이므로 **32보다 큰 값(업샘플)뿐 아니라 작은 값
   (다운샘플)도 그대로 지원한다** — 이름은 "upsample_to"지만 코드 구현상 제약 없음
   (`datasets.py:50-52`). 즉 `load_cifar10(n, upsample_to=16)`으로 16x16 픽셀도 바로 얻을 수
   있음 (Option B 설계에 활용, 아래 결정 9 참고).

9. **`assets/vae_latents_B.pt`를 만든 정확한 커맨드 확인**: README 992행에
   `python -m scripts.vae_encode_cache --condition B --n-samples 5000` (그대로, `--random-state`
   플래그 없음) → `scripts/vae_encode_cache.py:49`의 argparse 기본값 `random_state=42`가 실제로
   쓰였다. **2-3에서 pixel FM이 latent FM과 "같은 이미지"로 학습하려면 반드시
   `load_cifar10(n_samples=5000, upsample_to=128, random_state=42)`를 써야 한다** — 다른
   `random_state`를 쓰면 pixel과 latent가 서로 다른 5000장을 학습하게 되어, "표현 방식(픽셀 vs
   latent)"과 "이미지 서브셋 차이"가 뒤섞인 오염된 비교가 된다. (주의: `vae/cache.py`의
   `LatentCacheMeta`는 `random_state`를 저장하지 않으므로 — `cache.py:24-36` 필드 목록에
   없음 — 캐시에서 자동으로 읽어올 수 없다. README 992행의 실제 실행 커맨드가 유일한 근거이므로
   `train_pixel_fm.py`에 `--random-state 42`를 하드코딩된 기본값으로 넣고 그 근거를 주석에
   남길 것.)

10. **`vae/pretrained.py`의 `to_vae_input`/`from_vae_output`**(`pretrained.py:60-86`)이 이미
    `[0,1] <-> [-1,1]` 아핀 변환을 정확히 구현해 뒀다 — **pixel FM에 새 정규화 코드를 쓸 필요
    없이 그대로 재사용 가능** (아래 결정 9 참고, Phase 1 decision 1의 zero-mean 논리와 동일한
    이유로 pixel에도 필요).

11. **`ddpm/model.py`의 `MLPDenoiser`**(`model.py:24-64`) 파라미터 수 공식을 실제 구조에서
    유도해 실측 검증함 (`sum(p.numel())`이 아니라 아키텍처 직접 분석 — `time_mlp`
    `Linear(32,512)+Linear(512,512)` = 279,552 고정, `layers` 4개 `Linear(512,512)` = 1,050,624
    고정, `input_proj`+`output_proj` = `1025*data_dim + 512` (`data_dim`에 선형)):
    ```
    total(data_dim) = 1,330,176 (고정) + 1025*data_dim + 512
    ```
    `data_dim=1024`(latent)로 검증: `1,330,176 + 1,050,112 = 2,380,288` — Phase 1 브리핑의 표와
    정확히 일치 (공식 검증됨). 이 공식으로 아래 결정 9의 pixel 파라미터/스텝 시간 추정을 계산함.

---

### 설계 결정 (Phase 2, 근거 포함 — 결정 1~6은 Phase 1 절 참고, 여기서는 7부터)

#### 결정 7 — 2-1(본 학습)은 새 코드 없이 기존 스크립트 실행만

```
python -m scripts.train_latent_fm --mode scale_and_center --steps 20000 --seed 0
python -m scripts.train_latent_fm --mode scale_and_center --steps 20000 --seed 1
python -m scripts.train_latent_fm --mode scale_and_center --steps 20000 --seed 2
python -m scripts.generate_latent_samples --ckpt assets/flow_latent_scale_and_center_seed{0,1,2}.pth --n 16 --steps 50
```
seed당 loss curve(`assets/flow_loss_latent_scale_and_center_seed{k}.png`)와 샘플 grid
(`assets/ldm_samples_scale_and_center_seed{k}.png`)가 각각 자동 저장됨. **3-seed loss curve를
한 그림에 겹쳐 그리는 건 선택사항**(코드 확인 결과 1에서처럼 개별 저장은 이미 되므로) — 시간
여유 있으면 `exp_schedule.py:160-187`의 `plot_variance` 스타일로 오버레이 플롯 하나 추가해도
좋음, 필수는 아님. 정성적 평가("이미지처럼 보이는가")는 README에 결과 이미지를 박아 넣고
서술하는 것으로 충분 — 스펙 63행이 "완벽한 품질을 기대하지 않음"이라고 명시했으므로 정량
품질 지표(FID 등) 요구 없음.

#### 결정 8 — 2-2 파이프라인: `scripts/exp_latent_centering.py` (신규), 비교는 **denormalize 후
raw latent 공간에서** 수행

**핵심 설계 이유**: `scale_only`와 `scale_and_center`는 서로 다른 정규화 공간에서 학습되므로,
생성된 latent를 "정규화된 채로" 서로 비교하면 두 모드의 target 분포 자체가 다르다(평균만
다르고 공분산은 centering이 평균 이동일 뿐이라 동일하지만, 혼란을 피하려면). **가장 깨끗한
설계는 두 모드 모두 `denormalize_latents`로 raw latent 공간까지 되돌린 뒤, 정확히 같은
`real_raw_latents`(캐시 원본, mode에 무관하게 단 하나의 분포)와 비교하는 것** — 이러면 "각
모드가 최종적으로 얼마나 진짜 latent 분포를 잘 재현하는가"를 완전히 동일한 기준(raw 공간,
같은 real distribution)으로 재는 것이 되어 mode 간 직접 비교가 가능해짐.

파이프라인 (checkpoint당):
```
euler_sample(model, randn(N,1024), S=50) -> (N,1024) 정규화 latent
.reshape(N,4,16,16)
denormalize_latents(mode=that_run's_mode) -> raw latent (N,4,16,16)
.reshape(N,-1) -> (N,1024) raw, flatten
frechet_distance_from_samples(real_raw_flat, gen_raw_flat)   # + energy_distance, mmd
```
`real_raw_flat = load_latent_cache(cache, flatten=True)[0]` (5000,1024) raw — **mode와 무관하게
캐시 원본 그대로, 두 모드 비교에 정확히 같은 기준점**.

**Measurement floor**: `metrics.measurement_floor`는 재사용 불가(코드 확인 결과 3) — 캐시
5000개를 두 개의 겹치지 않는(또는 독립 재추출) 부분집합으로 나눠 그 사이의
frechet/energy/mmd를 재는 로컬 함수를 `exp_latent_centering.py`에 작성 (`metrics/floor.py`와
같은 정신, 소스만 toy 분포 대신 캐시 인덱스 분할로 바꾼 것). 이 floor가 "두 모드 결과 차이가
의미 있는 차이인지, 그냥 잡음인지" 판단 기준이 됨 (`exp_schedule.py:150-156`의
`spread_overlaps`/`both_near_floor` 판정 로직 그대로 재사용).

**학습**: `scale_and_center` 3개는 2-1에서 이미 학습됨 — `exp_schedule.py`의
`--skip-train`처럼 체크포인트 존재 여부 확인 후 재사용, `scale_only` 3개만 새로 학습
(`train_latent_fm.py --mode scale_only --seed {0,1,2} --steps 20000`). 총 6 run 중 3개만 실제로
새로 도는 것 — 이미 승인된 "~17~20분" 예산은 최악의 경우(6개 다 새로 학습)를 기준으로 한
것이므로 이대로도 예산 안.

**Loss curve 비교**: 각 run의 저장된 loss 리스트를 다시 그릴 필요 없이(이미 PNG로 저장됨),
`exp_latent_centering.py`가 6개 run의 최종 N-step 평균 loss만 표로 요약 출력하면 충분
(train_flow_matching이 반환하는 `losses`를 그대로 받아서 처리 — `exp_schedule.py`처럼 매 run을
subprocess로 shell-out하면 `losses`를 못 받으므로, **subprocess 대신 `train_latent_fm.py`의
내부 함수(`build_data_sampler`, 또는 그냥 `train_flow_matching` 직접 호출)를 import해서 같은
프로세스 안에서 학습 + loss 확보**를 권장 — `exp_schedule.py`가 subprocess를 쓴 이유는
`train_toy.py`가 별도 CLI 스크립트라 losses를 직접 못 받아서였는데, 여기서는 필요하면 직접
import해서 더 나은 방법을 쓸 수 있음. 다만 체크포인트 파일 자체는 어차피 저장되므로, subprocess
방식(2-1에서 만든 체크포인트를 그대로 파일에서 읽어 재사용)도 무방 — loss curve는 이미 저장된
PNG를 참고하는 정도로 타협 가능. **implementer 재량, 둘 다 스펙 요구사항(loss curve 비교)을
만족함.**

부정적 결과 처리(스펙 72행): `scale_only`가 오히려 낫거나 유의미한 차이가 없으면 README에
negative result로 정직하게 기록 — Phase 1에서 이미 `scale_and_center`를 기본값으로 정했지만
이건 "가장 그럴듯한 가설"이었지 검증된 결론이 아니었음 (TASK_BRIEF.md 결정 1, 스펙 20행).

#### 결정 9 — 2-3: **먼저 스텝 타임을 측정**, `scripts/exp_pixel_vs_latent_steptime.py` (신규,
측정 전용) → 그 결과로 옵션 A/B 결정

**파라미터/스텝시간 이론 추정 (코드 확인 결과 11의 공식 사용)**:

| 조건 | data_dim | 파라미터 수 | latent(2.38M) 대비 배율 | 추정 ms/step (8.55~10ms 기준선 스케일) |
|---|---|---|---|---|
| latent 16x16x4 (기준선) | 1,024 | 2,380,288 | 1.0x | 8.55~10 (실측값) |
| **옵션 A: pixel 128x128x3** | 49,152 | 51,711,488 | **21.7x** | **~186~217 ms/step** |
| 옵션 B 후보1: pixel 32x32x3 (CIFAR 네이티브) | 3,072 | 4,479,488 | 1.88x | ~16~19 ms/step |
| 옵션 B 후보2: pixel 16x16x3 (latent 공간해상도 일치) | 768 | 2,117,888 | 0.89x | ~7.6~8.9 ms/step |

**옵션 A 전체 예산(20000 스텝 × 3 seed = 60000 스텝) 추정 총 시간: 약 186~217분 (3.1~3.6시간)**
— 이 프로젝트의 다른 모든 실험(수 분~20분)보다 자릿수가 다르게 비쌈. **이것이 이번 브리핑에서
가장 중요한 계산 결과다.** 1-seed로 줄여도(20000 스텝 × 1) 약 62~72분 — 여전히 이 프로젝트
기준으로는 비싼 편. 참고로 이 추정은 "파라미터 수에 선형 비례"라는 근사(같은 batch_size에서
Linear 레이어의 forward+backward FLOPs와 Adam optimizer의 element-wise 업데이트 비용이 모두
파라미터 수에 비례한다는 가정)이며, 실제 CPU 캐시/메모리 대역폭 효과로 이보다 더 느릴 수도
빠를 수도 있다 — **반드시 실측할 것, 이 표는 실측 전 예상치일 뿐**.

**측정 절차** (`scripts/exp_pixel_vs_latent_steptime.py`):
1. `load_cifar10(n_samples=256, upsample_to=128, random_state=42)`로 소규모 pixel 배치 로드
   (전체 5000장을 다 로드할 필요 없음 — 스텝 시간 측정이 목적이지 실제 학습이 아님. 단
   `random_state=42`는 실제 학습 때와 동일하게 맞춰서, 나중에 진짜 pixel FM 학습 데이터와 같은
   소스에서 왔다는 걸 보장 — 캐시 재사용 관점에서도 다운로드가 한 번만 일어남).
2. `to_vae_input(images_01)`로 `[-1,1]` 변환 (결정 10의 zero-mean 재사용).
3. `.reshape(n,-1)` → `(n, 49152)`.
4. `MLPDenoiser(data_dim=49152, hidden_dim=512, num_layers=4)` + `VelocityNet(t_scale=999)` —
   latent와 **hidden_dim/num_layers를 동일하게 고정**(스펙 76행 "순수 비교"를 위해 data_dim만
   달라야 함, 다른 하이퍼파라미터를 바꾸면 비교가 오염됨).
5. `train_flow_matching(..., steps=20~30, batch_size=64, log_every=0)`을 `time.time()`으로 감싸서
   실측 ms/step (latent_fm_sanity.py의 smoke-run 스타일이지만 훨씬 적은 스텝 수 — pixel이 훨씬
   느릴 걸 예상하므로 20~30스텝이면 충분히 안정적인 평균을 얻으면서도 벤치마크 자체가 오래
   걸리지 않음. 예상대로 ~200ms/step이면 30스텝 = 6초, 부담 없음).
6. 측정된 ms/step으로 위 표의 추정치를 갱신하고, 후보 예산(20000×3, 20000×1, 5000×3)별 예상
   총 시간을 표로 출력, 아래 **판정 기준**을 적용해 "OPTION A [FULL BUDGET | REDUCED BUDGET |
   ABANDON -> USE OPTION B]"를 stdout에 명시적으로 출력.
7. 결과를 `assets/pixel_vs_latent_steptime.json`에 저장 (vae_bench.py의 JSON 저장 관례 재사용,
   `vae_bench.py:93-95`).

**판정 기준** (single-seed 20000-스텝 프로젝션 기준 — 3-seed 전체가 아니라 "최소 유효
비교"인 1-seed 기준으로 판단하는 게 더 합리적, 최소한의 pixel-vs-latent 비교점 하나는
step-count parity를 유지한 채로 확보하는 걸 우선):
- 실측 ms/step × 20000 ÷ 60000(ms→min) ≤ **~15분** → **옵션 A 전체 예산**(20000×3seed) 그대로
  진행, latent와 완전히 동일한 조건.
- **~15분 초과 ~90분 이하** → **옵션 A를 1 seed, 20000 스텝**으로 축소해서 진행(스텝 수는
  latent와 맞춰 수렴 비교가 가능하게 유지하되 seed 반복은 포기) — README에 "3-seed variance는
  측정하지 않음, 근거: 스텝 시간 실측 X ms/step" 명시.
- **~90분 초과** → **옵션 A 포기, 옵션 B로 전환**. 이론 추정(186~217분 for full, 62~72분 for
  1-seed)은 이 "포기" 근방 경계에 있으므로, **실측 결과가 이 판정을 좌우할 가능성이 실제로
  높다** — 추정만으로 미리 결론 내리지 말고 반드시 측정할 것.

**옵션 B (해상도 축소) 구체 설계 — 실측 결과 옵션 A가 비현실적일 때 바로 쓸 수 있도록 미리
준비**:
- **1순위 후보: CIFAR-10 네이티브 32x32** (`load_cifar10(n, upsample_to=None, random_state=42)`,
  `vae/datasets.py:24-53`, `vae_encode_cache.py`의 condition A와 동일 해상도). `data_dim=3072`,
  추정 ~16~19ms/step, 20000×3seed 전체 예산도 ~16~19분으로 이 프로젝트의 다른 실험과 비슷한
  수준 — **인위적으로 축소한 해상도가 아니라 CIFAR-10이 원래 제공하는 네이티브 해상도**라는
  점에서 결과 해석이 더 자연스러움(다운샘플링 아티팩트 없음). Caveat: latent가 표현하는
  128x128 이미지보다 정보량이 훨씬 적은 32x32 이미지를 pixel-FM이 학습하는 것 — "같은
  콘텐츠, 다른 표현"이 아니라 "정보량 자체가 다른 두 문제"라는 걸 README에 명시할 것 (스펙
  79행 요구사항).
- **2순위 후보(더 급진적으로 저렴하게 갈 경우): 16x16**
  (`load_cifar10(n, upsample_to=16, random_state=42)`) — latent의 공간 해상도(16x16)와 정확히
  일치, `data_dim=768`(latent의 1024과 같은 자릿수). 추정 ~7.6~8.9ms/step, latent보다도 약간
  저렴. 다만 16x16 픽셀 이미지는 육안으로 거의 알아보기 힘든 수준까지 정보 손실이 크므로,
  1순위(32x32)가 실측으로도 충분히 저렴하다면(위 판정 기준상 "전체 예산" 구간에 들어올 것으로
  예상됨, ~16~19분) 굳이 16x16까지 갈 필요는 없어 보임 — **1순위를 기본으로 하고, 1순위조차
  예상외로 비싸게 나올 경우의 예비안으로만 2순위를 쓸 것.**
- 어느 후보든 `load_cifar10(n_samples=5000, upsample_to=<res>, random_state=42)`로 **latent와
  같은 5000장**(코드 확인 결과 9) 사용.

**Pixel FM 학습 스크립트 — `scripts/train_pixel_fm.py` (신규, 옵션 A/B 모두에 사용, 해상도만
`--resolution`으로 바꿈)**, `train_latent_fm.py`와 최대한 구조를 맞춤:
```
python -m scripts.train_pixel_fm --resolution 128 --seed 0 --steps 20000   # 옵션 A
python -m scripts.train_pixel_fm --resolution 32  --seed 0 --steps 20000   # 옵션 B(1순위)
```
파이프라인: `load_cifar10(5000, upsample_to=resolution, random_state=42)` →
`to_vae_input`(zero-mean, 결정 10) → flatten `(5000, 3*res*res)` → `build_data_sampler`(동일한
resample-by-index 패턴, `train_latent_fm.py:58-66` 그대로 재사용/복붙) →
`MLPDenoiser(data_dim=3*res*res, hidden_dim=512, num_layers=4)` → `VelocityNet(t_scale=999)` →
`train_flow_matching` → 체크포인트 `assets/flow_pixel_res{resolution}_seed{seed}.pth`(정확히
`train_latent_fm.py`와 같은 키 구성: `state_dict`/`data_dim`/`hidden_dim`/`num_layers`/`t_scale`
— 이렇게 하면 `scripts/generate_latent_samples.load_checkpoint`를 pixel 체크포인트에도 그대로
재사용 가능, 코드 확인 결과 1) + loss curve `assets/flow_loss_pixel_res{resolution}_seed{seed}.png`.
샘플 생성은 VAE decode가 없으므로 `generate_latent_samples.py`보다 간단 — 학습 후
`euler_sample` → `from_vae_output`(zero-mean 역변환, 결정 10) → `.clamp(0,1)` → grid 저장을
`train_pixel_fm.py` 안에 인라인으로 넣거나(권장, 파이프라인이 짧으므로), 원한다면 별도
`generate_pixel_samples.py`로 분리해도 무방(implementer 재량, 둘 다 스펙 요구사항 충족).

**메모리 참고**(막는 요인은 아니지만 기록용): 옵션 A는 파라미터 5171만 개(≈197MB, float32) +
Adam 모멘텀/분산(≈2x) ≈ 590MB, 거기에 5000장 픽셀 풀을 `(5000,49152)` float32로 통째로 들고
있으면 ≈937MB — latent 캐시(5000,1024)의 20.5MB 대비 약 46배. 합쳐서 피크 RAM 1.5~2GB
수준으로 추정, 일반적인 개발 머신에서는 문제없을 것으로 예상되지만 실행 전 여유 RAM 확인 권장.

#### 결정 10 — Pixel FM도 zero-mean 정규화가 필요함 (Phase 1의 centering 이슈와 동일 원리),
**새 코드 없이 `vae/pretrained.py`의 `to_vae_input`/`from_vae_output` 재사용**

`flow/training.py:63`(`x0_noise = torch.randn_like(x1_data)`)의 zero-mean 가정은 latent뿐
아니라 pixel data에도 똑같이 적용된다 — CIFAR-10 이미지는 `[0,1]` 스케일이라 평균이 0이 아니라
~0.4~0.5 부근이다 (Phase 1이 raw latent에서 지적한 것과 정확히 같은 종류의 문제, TASK_BRIEF.md
17행). 새 `vae/latent_transform.py` 스타일 모듈을 pixel용으로 또 만들 필요 없이,
**`vae/pretrained.py:60-86`의 `to_vae_input`(`x*2-1`, `[0,1]->[-1,1]`, 평균을 0 근처로 이동)과
`from_vae_output`(역변환)을 그대로 가져다 쓰면 됨** — 원래 VAE 인코더/디코더 경계에서 쓰던
함수지만, 이 아핀 변환 자체는 VAE와 무관한 순수 스케일 변환이라 pixel FM의 정규화 목적에도
문제없이 재사용 가능. `train_pixel_fm.py`가 이 함수들을 import해서 쓰는 것으로 충분,
`vae/pretrained.py`는 수정하지 않는다(결정 5의 "기존 코드 수정 불필요" 원칙 유지).

#### 결정 11 — 2-4: `scripts/exp_latent_curvature.py` (신규), `scripts/_curvature_common.py`
패턴을 latent(및 조건부로 pixel)에 이식

**Latent 궤적 측정 파이프라인** (코드 확인 결과 4,5,6 그대로 조합):
```
model, payload = load_checkpoint("assets/flow_latent_scale_and_center_seed0.pth")  # generate_latent_samples.py 재사용
x0_noise = torch.randn(N, 1024)
_, traj = euler_sample(model, x0_noise, S=1000, return_trajectory=True)   # S=1000: exp_curvature.py의 S_FIXED 선례 그대로
ts = np.linspace(0, 1, 1001)
trajectory = from_flow(traj, ts, name="latent_fm")
length_ratio(trajectory), straightness(trajectory), straightness(trajectory, normalize=True), step_cv(trajectory)
```
`N=1000`, `S=1000`은 `exp_curvature.py:43-45`의 `N_SAMPLES`/`S_FIXED` 그대로 재사용(선례 일치).
2D toy는 학습에 쓴 `train_seed`별로 반복해서 training/sampling variance를 나눴는데
(`_curvature_common.py`+`exp_curvature.py:49-70`), latent도 2-1에서 이미 3개 seed 체크포인트가
있으므로 **같은 variance decomposition을 그대로 적용 가능** — 권장하지만 스펙이 명시적으로
요구하진 않으므로(스펙 82-87행은 단일 측정만 언급) 시간이 부족하면 seed 0 체크포인트 하나로
단일 측정만 해도 스펙 요구사항은 충족. **여유 있으면 3-seed variance decomposition까지 하는
걸 권장** (이 프로젝트의 기존 습관과 일치, `exp_curvature.py`가 그렇게 하는 이유는
"1 seed로는 우연인지 아닌지 모른다"는 것과 동일 논리가 latent에도 적용됨).

**Pixel과의 비교 — 조건부, 스펙 87행 그대로 따를 것**:
- **2-3에서 옵션 A(128x128 pixel)가 실제로 진행됐다면**: `flow_pixel_res128_seed{k}.pth`에 대해
  똑같은 파이프라인(`x0_noise = torch.randn(N, 49152)`)을 돌려서 `latent_fm`과 `pixel_fm`의
  `length_ratio`/`straightness`/`step_cv`를 나란히 표로 비교, "latent 공간이 pixel 공간보다
  궤적이 더 직선에 가까운가?"에 대한 verdict를 `exp_curvature.py:187-246`의
  `predictions_report` 스타일(측정값 vs 유의성 판정, `CONFIRMED`/`NOT CONFIRMED`)로 출력.
  **주의**: pixel FM 궤적(`S=1000`)의 forward-only 추론은 학습(forward+backward+optimizer)보다
  훨씬 싸므로(결정 9의 스텝 시간 추정은 학습 기준, 순수 forward는 그 1/3 이하로 추정) 옵션
  A가 스텝 시간 때문에 학습을 포기했더라도(옵션 B로 갔더라도) **이미 학습된 체크포인트가
  있다면**(예: 판정 기준상 "REDUCED BUDGET"으로 1-seed만 학습해 옵션 A 체크포인트가 존재하는
  경우) 그 체크포인트로 궤적만 측정하는 것은 여전히 저렴하고 가능 — "옵션 A 학습 자체를
  포기(ABANDON)"했을 때만 pixel 비교도 완전히 스킵.
- **2-3이 옵션 B로 갔다면(또는 옵션 A를 ABANDON했다면)**: 스펙 87행 그대로, latent 단독 곡률만
  측정하고 pixel과의 비교는 **"안 함, 이유: 2-3에서 해상도 불일치로 옵션 B를 선택했으므로 pixel
  궤적과의 직접 비교는 apples-to-oranges — 2-3 참조"**로 README에 명시. 억지로 옵션 B의 축소
  해상도 pixel 체크포인트와 비교하지 말 것(스펙이 명시적으로 금지).

`--pixel-ckpt`(optional) 인자로 이 분기를 제어하는 걸 제안: 지정 안 하면 latent만, 지정하면
pixel도 같이 측정 — implementer가 2-3 결과를 보고 이 스크립트를 어떻게 호출할지 결정.

---

### Phase 2 산출물 체크리스트

- [x] 2-1: 새 코드 없음. `train_latent_fm --mode scale_and_center --steps 20000 --seed {0,1,2}` ×3
      + `generate_latent_samples` ×3 실행 완료. loss curve 3개, 샘플 grid 3개 저장,
      README (f)에 결과+정성 평가 서술.
- [x] `scripts/exp_latent_centering.py` (신규, 결정 8) — `scale_only` 3개 학습(seed2는 재실행 필요,
      아래 참고) + `scale_and_center` 3개 재사용, raw latent 공간에서 frechet/energy/mmd 계산,
      로컬 measurement floor 구현, 유의성 판정, loss 요약 표. **결과: negative result** (README (g)).
      실행 중 버그 발견+수정: 희귀 NaN 샘플(1/2000)이 `sqrtm`/`eigvalsh`를 수십 분간 멈추게 함 →
      `generate_raw_flat`에 non-finite 행 드롭 추가.
- [x] `scripts/exp_pixel_vs_latent_steptime.py` (신규, 결정 9) — 스텝 시간 실측 완료
      (`assets/pixel_vs_latent_steptime.json`), 판정 기준 적용 → **OPTION A REDUCED BUDGET**
      (single-seed 20000-step 프로젝션 62.9분, 15분/90분 경계 사이).
- [x] `scripts/train_pixel_fm.py` (신규, 결정 9/10) — 판정 결과대로 옵션 A(128x128), 1 seed,
      20000 스텝 실행 완료. `to_vae_input`/`from_vae_output` 재사용 확인, `random_state=42`
      하드코딩 확인.
- [x] `scripts/exp_latent_curvature.py` (신규, 결정 11) — latent 궤적 곡률 측정 완료(3-seed
      variance decomposition까지 수행, 권장 이상), pixel 체크포인트 존재해서 비교도 수행.
      실행 중 버그 발견+수정: pixel 해상도(data_dim=49152)에서 latent과 같은 N=1000을 쓰면
      trajectory 메모리가 ~197GB로 폭발해 세그폴트(exit 139) → `PIXEL_N_SAMPLES=20`으로 축소,
      README (i)에 N 불일치 명시.
- [x] README `## Week 6 — LDM` 섹션에 Phase 2 하위 절 (f)~(i) 추가: 2-1 결과+정성평가, 2-2
      ablation 결과(negative result), 2-3 스텝 시간 실측치 + A/B 결정 근거, 2-4 곡률 결과
      (+pixel 비교, N 불일치 caveat).

### 검증 기준 (Phase 2, verifier가 이 기준으로 확인)

- [x] `scripts/exp_pixel_vs_latent_steptime.py`가 실제로 실행되어 실측 ms/step(6.89/188.61/14.71)을
      얻었고, 그 결과로 A/B 결정(OPTION A REDUCED BUDGET)이 실제로 갈렸음 — README (h)에 실측값 명시.
- [x] 옵션 A를 선택함 — `--random-state 42`로 latent와 같은 5000장을 썼는지 코드 확인 필요
      (`train_pixel_fm.py`의 `RANDOM_STATE=42` 하드코딩, verifier가 재확인할 것).
- [x] `exp_latent_centering.py`의 frechet 비교가 raw latent 공간(denormalize 이후)에서 이뤄지고,
      두 모드가 동일한 `real_raw_flat`(캐시 원본)과 비교됨 — 코드/로그로 확인됨.
- [x] `scale_and_center`가 유의미하게 더 나은지 검증한 결과 **아니오(negative result)** —
      README (g)에 있는 그대로 기록(frechet/energy/mmd 전부 spread_overlaps=True).
- [x] 2-4에서 옵션 A가 선택되어 pixel 비교 수행됨 — latent(N=1000)과 pixel(N=20)의 N이 다름
      (메모리 제약으로 인한 불가피한 축소, README (i)에 명시), S=1000은 양쪽 동일하게 유지됨.
      **1차 verifier PASS 시도에서 FAIL 받음**: `compare_report`가 raw `straightness`만 비교해서
      "CONFIRMED (latent straighter)"라고 냈는데, `metrics/straightness.py` 자체 docstring이
      raw straightness는 scale/dimension 불변이 아니라고 명시하고(latent 1024차원 vs pixel
      49152차원, 48배 차이), `normalize=True`가 정확히 이 cross-dataset 비교를 위해 존재한다는
      걸 verifier가 지적 — JSON에 이미 계산돼 있던 `straightness_norm`을 확인하니 결론이
      **정반대**(latent 0.1547 > pixel 0.0375, pixel이 더 직선)로 뒤집힘. `compare_report`에
      `straightness_norm` 비교 추가(verdict 3분류: CONFIRMED/OPPOSITE/NOT CONFIRMED로 개선) +
      README (i) 전면 재작성 — raw straightness 결론이 틀렸다고 명시하고, normalize된 지표
      기준 "pixel이 오히려 더 직선"이라는 정정된 결론(다만 pixel 1-seed/N=20이라는 한계도 같이
      명시)으로 교체. 재검증 필요.
- [x] `flow/`, `ddpm/`, `vae/cache.py`, `vae/pretrained.py` 기존 파일이 Phase 2에서도 수정되지
      않음 (verifier가 `git diff --stat`으로 재확인할 것).
- [x] 새 체크포인트 네이밍이 기존 관례를 따름: `flow_pixel_res128_seed0.pth` 등.

### 가정 (Phase 2)

- 2-3 판정 기준의 구체적 분(15분/90분) 경계값은 이 프로젝트의 기존 실험들(수 분~20분대)에
  비춘 상대적 기준이며, implementer가 실측 후 이 경계에 딱 걸쳐 있다고 판단하면 재량으로
  조정 가능 — 다만 조정 근거를 README에 남길 것.
- 2-2의 학습 방식(subprocess shell-out vs 직접 import)은 implementer 재량 (결정 8 참고),
  둘 다 스펙 요구사항을 만족함.
- 2-4의 3-seed variance decomposition은 권장이지 필수는 아님(스펙 82-87행은 단일 측정만
  요구) — 시간이 부족하면 단일 seed(seed=0) 측정만으로도 검증 기준을 통과함.
- `scripts/train_pixel_fm.py`의 샘플 이미지 생성(학습 후 grid 저장)을 인라인으로 할지 별도
  스크립트로 분리할지는 implementer 재량 (결정 9 참고).
