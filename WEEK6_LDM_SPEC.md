# Week 6 — LDM 완성 (latent 위에서 FM 학습 + 실제 이미지 생성)

## 시작 전에

1. `README.md` 전체와 `ddpm/`, `flow/`, `metrics/`, `vae/`(5주차에 새로 생김), `scripts/` 구조를 먼저 다 읽을 것. 특히 Week 5 섹션의 (d)(latent 통계·scaling_factor)와 (g)(6주차 인터페이스 계약)를 반드시 확인 — 이번 주 출발점이 정확히 거기서 남긴 것들임.
2. `ddpm/`, `flow/`, `metrics/`, `vae/`의 기존 코드는 원칙적으로 건드리지 않되, **이번 주는 5주차와 달리 latent를 FM 백본에 실제로 연결하는 게 과제 자체이므로**, `flow/training.py` 등에 최소한의 확장이 꼭 필요하면 해도 됨 — 다만 (a) 기존 2D toy 데이터 경로가 깨지지 않을 것, (b) 왜 수정이 필요했는지 README에 남길 것.
3. **환경: CPU-only, CUDA 없음.** `device="cpu"` 명시, `.cuda()` 금지.
4. 이 프로젝트의 습관 — **측정 먼저, 결정은 그 다음.** 이번 주에도 여러 지점에서 이 원칙이 적용됨(아래 표시).
5. **작업은 두 단계로 나눠서 진행.** Phase 1(필수 구현 + 검증)을 완전히 끝내고 검증까지 통과한 뒤에만 Phase 2(실험)로 넘어갈 것. Phase 1이 끝나면 **결과를 요약해서 보고하고, Phase 2 시작 전에 진행 여부를 확인받을 것.**

---

## Phase 1 — 구현 + 검증

### 1-1. Latent 전처리 (5주차 caveat 처리)

5주차 (d)절이 남긴 문제: scaling_factor는 std만 1로 맞추고, 채널별 mean 이탈(예: 한 채널이 자기 std와 맞먹는 크기의 mean을 가짐)은 그대로 남는다. `flow/`의 학습 목적함수가 암묵적으로 zero-mean을 가정한다면(노이즈와 데이터를 짝짓는 방식 확인) 이게 문제가 될 수 있다.

- latent 전처리를 **toggle 가능한 옵션**으로 구현: `scale_only` vs `scale_and_center`(= scaling 적용 후 저장된 mean도 빼기)
- **기본값은 `scale_and_center`로 설정**하되, 그 이유(FM/DDPM의 zero-mean 암묵 가정과의 정합성)를 코드 주석과 README에 남길 것. 이 기본값이 맞는지는 Phase 2의 ablation에서 실제로 검증한다 — 지금은 "가장 그럴듯한 기본값을 정하고, 나중에 실험으로 확인한다"는 순서.
- **decode 시 반드시 역변환을 걸 것**: centering을 했다면 mean을 다시 더하고, scaling도 역으로 나눈 뒤에 VAE 디코더에 넣어야 함. 이 역변환을 빠뜨리면 디코딩된 이미지가 조용히 이상해지는(에러 없이 그냥 색이 이상한) 버그가 되기 쉬우니 별도로 확인할 것.

### 1-2. latent 위에서 FM 학습

5주차가 만든 latent를 4주차 FM 백본에 연결한다. 구체적인 함수/클래스 이름은 실제 코드를 읽고 그에 맞게 판단할 것(사전에 특정 이름을 가정하지 말 것).

- 5주차 산출물(latent 캐시 + 메타데이터)을 로드해서, 위 1-1의 전처리를 적용한 뒤, 4주차 FM 학습 루프에 넣을 수 있는 형태로 변환
- **주의**: 4주차 FM 백본(및 그 안의 MLP)은 2D toy 데이터(`data_dim=2`) 기준으로 설계·튜닝된 것이다. latent는 `data_dim`이 수백~천 단위로 커지므로, 같은 hidden size를 그대로 쓰면 capacity 부족으로 underfit할 수 있다. 네트워크 크기를 적절히 키우고, 왜 그 크기로 정했는지(파라미터 수, 대략적인 근거) 남길 것.
- conditioning(cross-attention 등)은 **이번 주 범위 밖**이다 — unconditional 생성만 한다. LDM 논문의 conditioning 메커니즘을 구현할 필요 없음.

### 1-3. 생성 + 디코딩 파이프라인

- 학습된 FM으로 latent 샘플링 (기존 ODE 샘플러 재사용)
- 위 1-1의 역변환 적용
- VAE 디코더에 통과시켜 실제 이미지로 변환, 저장

### 1-4. Phase 1 sanity check — **다음 단계로 넘어가기 전 필수 관문**

이 프로젝트의 기존 관례(`regression_test.py`, `schedule_sanity.py`, `vae_sanity.py` 등)를 따라 구체적 assert로 구성:

- latent 캐시 → 전처리 → FM 학습 루프까지 **shape 불일치 없이 한 번 끝까지 도는지** (수백 스텝 정도의 짧은 smoke run)
- 그 smoke run에서 **loss가 실제로 감소하는지** (초반 대비 후반 loss가 유의미하게 낮은지, 완전히 안 도는 것과는 다름을 확인)
- 생성된 latent가 **NaN/Inf 없이 유한한 값**인지
- 디코딩된 이미지가 **유효한 값 범위**인지 (예: [0,1] 클리핑 전 값이 과도하게 발산하지 않는지)
- 위 역변환을 빠뜨렸을 때와 비교해, 역변환이 실제로 결과에 영향을 주는지(즉 무의미한 코드가 아닌지) 한 번은 직접 확인

**이 네 가지가 전부 통과해야 Phase 2로 진입한다.** 실패하면 원인을 README에 남기고, 고칠 수 있으면 고친 뒤 재확인. 여기서 멈추고 보고할 것.

---

## ⚠️ Phase 1 완료 후 — 여기서 멈추고 보고

Phase 1 sanity check 결과를 요약해서 보고하고, Phase 2(실험) 진행 여부를 확인받을 것. Phase 2는 학습을 여러 번 반복하는 실험이 많아 CPU 시간이 꽤 들 수 있음 — 특히 3번(픽셀 vs latent)은 조건에 따라 매우 비쌀 수 있으므로, Phase 1 통과를 확인한 뒤 진행하는 게 안전함.

---

## Phase 2 — 실험 (Phase 1 통과 확인 후에만 진행)

### 2-1. 학습 확인

- 본 학습 실행 (Phase 1보다 긴 스텝), loss curve 기록
- 생성 → 디코딩된 샘플 grid 시각화
- 정성적으로 이미지처럼 보이는지 확인 (완벽한 품질을 기대하는 건 아님 — CIFAR-10 5천 장, CPU 학습이라는 예산 안에서의 결과라는 걸 README에 명시)

### 2-2. Latent centering ablation

1-1에서 고른 기본값(`scale_and_center`)이 실제로 `scale_only`보다 나은지 검증.

- 두 조건 다 학습, 같은 스텝 수로 비교
- 비교 지표: `metrics/frechet.py`는 "data-agnostic"하다고 문서화되어 있으므로, 2D toy 때처럼 latent 벡터(flatten된 것) 위에 그대로 적용 가능 — 새 metric을 만들 필요 없이 재사용
- loss curve 비교도 함께
- 결과가 예상(centering이 더 낫다)과 다르게 나오면 negative result로 정직하게 기록 (이 프로젝트의 (c),(g) 절처럼)

### 2-3. 픽셀 vs latent 비교

공지에 이미 나온 대로, 옵션 A(해상도 고정, pixel 49152차원 vs latent 1024차원)와 옵션 B(해상도 다름, CPU 비용 절감) 중 **먼저 A로 스텝 타임을 측정**해서 현실적인지 확인한 뒤 결정. 5주차 `vae_bench.py`가 인코딩 속도를 먼저 재고 서브셋 크기를 정했던 것과 같은 순서.

- A가 감당 가능한 스텝 타임이면 A로 진행 (순수 비교가 되므로 우선)
- A가 비현실적이면 B로 타협하고, 해상도 차이가 결과 해석에 미치는 영향을 caveat으로 명시
- 어느 쪽이든 결정 근거(측정한 스텝 타임 수치)를 README에 남길 것

### 2-4. Latent 궤적 곡률

4주차 `metrics/trajectory.py`, `metrics/straightness.py`를 latent 벡터 위에 그대로 적용 — 새 코드 작성 불필요, 입력만 latent로 교체.

- "latent 공간에서 FM 궤적이 픽셀 공간보다 더 직선에 가까운가?"를 확인하는 것이 목적
- 2-3에서 옵션 A(픽셀 학습)를 진행했다면 그 결과와 직접 비교 가능. B로 갔다면 latent 단독 곡률만 측정하고, 픽셀과의 비교는 "안 함, 이유: 2-3 참조"로 명시

---

## Phase 2 선택 (필수 다 끝난 뒤, 시작 전 한 번 확인받을 것)

- DDPM도 latent에 학습시켜 FM과 비교 (4주차 (f)/(i) 방식 재현)
- U-Net 백본: latent의 2차원 spatial 구조를 그대로 쓰는 백본 (flatten 안 한 latent 형태가 이미 있다면 활용)
- 5주차 VQ-f4 latent로 2-1~2-4 동일 실험 재현
- reflow(4주차에 이미 구현됨)를 latent 공간에서 재현

---

## 스타일 요구사항

- README에 `## Week 6 — LDM (Latent Space Generation)` 섹션 추가, 기존 (a)~(i) 형식 유지
- Phase 1과 Phase 2를 README에서도 구분해서 서술 (검증 통과 여부를 먼저 보여주고, 그 다음 실험 결과)
- 안 한 것/스킵한 것은 숨기지 말고 명시
- 모든 새 스크립트는 `python -m scripts.xxx` 형태로 실행 가능하게, argparse 사용
