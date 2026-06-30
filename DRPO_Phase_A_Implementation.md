# Directional Robust Policy Optimization under Critic Gradient Uncertainty Phase A — Synthetic Calibration Protocol: Implementation Spec

**목적:** 이 문서 하나만 보고 처음부터 구현을 시작할 수 있어야 한다. 코드베이스는 새로 만든다 (기존 RL 코드베이스 의존 없음 — Phase A는 순수 synthetic numerical experiment).
**참고 문서:** `SPG_v3.md` (연구노트, 동봉) — 이론적 배경과 전체 맥락. 이 spec과 충돌하면 이 spec이 우선한다 (구현 디테일은 이 문서가 최종).
**선행 의존성 없음.** RL 환경, gym, mujoco, D4RL 전부 불필요. NumPy/PyTorch와 표준 과학计산 라이브러리만 사용.

---

## 0. 왜 이 실험인가 (배경, 1분 요약)

우리는 actor-critic RL에서 Q-ensemble의 action-gradient covariance $\hat\Sigma(s) = \text{Cov}_j(\nabla_a Q_j(s,a))$를 이용해 robust actor update를 만드는 이론을 갖고 있다. 핵심 주장은 세 가지다:

1. **H1a (Alignment):** $\hat\Sigma$의 eigenvector가 실제 critic gradient error 방향과 align된다.
2. **H2 (Gating informativeness):** Uncertainty가 낮다고 판단된 state에서 (gate를 통과한 state) 실제 Q-improvement가 더 크다.
3. **Theory-practice gap:** 실전에서 쓰는 percentile gate가 이론적 gate (calibrated $\beta$ 사용)와 얼마나 가까운지, 그리고 ensemble 내부에서 $\beta$를 추정하는 LOO 방법이 얼마나 신뢰할 수 있는지.

이 세 가지를 **synthetic bandit** (true $Q^*$를 알 수 있는 toy problem)에서 검증한다. True $Q^*$, true gradient $g^*$를 알아야만 "ensemble이 진짜로 맞는 방향을 가리키는가"를 직접 잴 수 있기 때문이다. Real RL 환경에서는 이게 불가능하다.

이 실험의 결과가 GO면, Phase B (D4RL offline 실험)로 진행한다. NO-GO면 core mechanism 자체를 재검토해야 하므로 Phase B로 넘어가지 않는다.

### 0.1 Action Constraint 결정 (전역 설정, 코드 전체에 적용)

연구노트는 action을 $[-1,1]^d$로 normalize한다고 되어 있지만 (D4RL/실제 RL에 맞춤), Phase A의 데이터 생성 ($a = a^*(s) + 0.5\mathcal{N}(0,I)$)은 action이 이 범위를 벗어날 수 있다. 이 충돌을 해소하기 위해 Phase A에서는 다음을 **전역으로 고정**한다:

```python
USE_ACTION_CLIPPING = False  # Phase A 전역 설정. True로 바꾸지 말 것 (이유는 아래)
```

**선택: Action unconstrained (clipping 사용 안 함).** Theorem 1, 2는 local linearized unconstrained setting을 전제로 하므로, clipping을 끄는 쪽이 이론의 "순수한" geometry 해석과 정확히 들어맞는다. Clipping을 켜면 action이 boundary에 닿을 때 Theorem 1/2가 적용되지 않는 영역이 섞여서 (연구노트 §3.9 limitation 5와 동일 issue) Phase A 결과 해석이 흐려진다.

이 설정은 `evaluate_gate_improvement` (§5.3), `train_synthetic_actor` (§6)를 포함해 $a + \delta$ 형태로 displacement를 적용하는 **모든 곳**에서 `USE_ACTION_CLIPPING` 플래그를 참조해서 동일하게 적용한다. Clipping sensitivity는 Phase A의 핵심 실험이 아니므로, 시간이 남으면 별도 appendix 실험으로 $[-1,1]^d$ clipping을 켰을 때 결과가 얼마나 달라지는지만 1개 조합에서 확인한다 (필수 아님).

---

## 1. 환경 정의: Contextual Quadratic Bandit

### 1.1 수식

$$Q^*(s,a) = -\frac{1}{2}(a - a^*(s))^\top H(s) (a - a^*(s))$$

- $s \in \mathbb{R}^{d_s}$: context (state). $d_s = d$ (action dimension과 동일하게 설정, 단순화).
- $a \in \mathbb{R}^d$: action.
- $a^*(s) \in \mathbb{R}^d$: state별 optimal action. $a^*(s) = \tanh(W_a s)$ 형태로 생성 (bounded, nonlinear).
- $H(s) \in \mathbb{R}^{d \times d}$: state별 positive-definite curvature matrix. $H(s) = L(s) L(s)^\top + \epsilon_H I$ where $L(s)$는 state-dependent lower-triangular matrix (아래 1.3 참조).

### 1.2 True gradient

$$g^*(s,a) = \nabla_a Q^*(s,a) = -H(s)(a - a^*(s))$$

이건 closed-form이므로 정확히 계산 가능 — 이게 synthetic 실험의 핵심 이점이다.

### 1.3 $a^*(s)$, $H(s)$ 생성 방법

```python
import torch
import torch.nn as nn

class BanditGroundTruth:
    """
    Ground truth Q*, g*, a*, H generator.
    Fixed random seed로 한 번 생성하면 이후 deterministic.
    """
    def __init__(self, d, d_s, seed=0, eps_H=0.1, h_rank=None):
        g = torch.Generator().manual_seed(seed)
        self.d = d
        self.d_s = d_s
        self.eps_H = eps_H
        h_rank = h_rank or d  # full-rank H by default

        # a*(s) = tanh(W_a s), W_a: [d, d_s]
        self.W_a = torch.randn(d, d_s, generator=g) / (d_s ** 0.5)

        # H(s) = L(s) L(s)^T + eps_H I
        # L(s) = reshape(W_H s, [d, h_rank]) -- state-dependent low-rank factor
        self.W_H = torch.randn(d * h_rank, d_s, generator=g) / (d_s ** 0.5)
        self.h_rank = h_rank

    def a_star(self, s):
        # s: [B, d_s] -> [B, d]
        return torch.tanh(s @ self.W_a.T)

    def H(self, s):
        # s: [B, d_s] -> [B, d, d]
        B = s.shape[0]
        L_flat = s @ self.W_H.T  # [B, d * h_rank]
        L = L_flat.view(B, self.d, self.h_rank)
        H = L @ L.transpose(-1, -2) + self.eps_H * torch.eye(self.d).unsqueeze(0)
        return H  # [B, d, d], PD by construction

    def Q_star(self, s, a):
        a_s = self.a_star(s)              # [B, d]
        diff = (a - a_s).unsqueeze(-1)    # [B, d, 1]
        H = self.H(s)                     # [B, d, d]
        quad = (diff.transpose(-1, -2) @ H @ diff).squeeze(-1).squeeze(-1)  # [B]
        return -0.5 * quad

    def g_star(self, s, a):
        a_s = self.a_star(s)
        H = self.H(s)
        diff = (a - a_s).unsqueeze(-1)    # [B, d, 1]
        g = -(H @ diff).squeeze(-1)       # [B, d]
        return g
```

**Sanity check (구현 직후 반드시 실행):** `torch.autograd.grad`로 수치 미분한 gradient와 `g_star` closed-form이 일치하는지 확인.

```python
def test_g_star_matches_autograd():
    gt = BanditGroundTruth(d=4, d_s=4, seed=0)
    s = torch.randn(8, 4)
    a = torch.randn(8, 4, requires_grad=True)
    Q = gt.Q_star(s, a)
    g_auto = torch.autograd.grad(Q.sum(), a)[0]
    g_closed = gt.g_star(s, a.detach())
    assert torch.allclose(g_auto, g_closed, atol=1e-5), f"max diff: {(g_auto - g_closed).abs().max()}"
    print("PASS: g_star matches autograd")
```

이 테스트가 통과하지 않으면 이후 모든 실험이 의미 없다. **반드시 먼저 통과시킬 것.**

---

## 2. Critic Ensemble (학습 대상)

### 2.1 아키텍처

각 critic $Q_j(s,a;\phi_j)$, $j=1,\dots,N$: 2-layer MLP, hidden dim 256, ReLU.

```python
class CriticMLP(nn.Module):
    def __init__(self, d, d_s, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_s + d, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1)
        )
    def forward(self, s, a):
        return self.net(torch.cat([s, a], dim=-1)).squeeze(-1)
```

### 2.2 학습 데이터: 세 가지 critic regime

이 세 regime은 모두 **같은 ground truth** ($Q^*$, $g^*$)에 대해, **다른 training data 분포 또는 ensemble 구성**으로 critic을 학습시켜서 만든다.

#### Regime 1: High-capacity / well-covered (이전 명칭 "well-specified"에서 변경)

**명칭 주의:** Ground truth $Q^*$는 $H(s)$, $a^*(s)=\tanh(W_a s)$가 들어간 nonlinear quadratic이고, critic은 generic MLP다. MLP가 이를 잘 근사할 수는 있지만, critic class가 ground-truth functional form을 정확히 포함하지 않으므로 엄밀한 의미의 "well-specified"는 아니다. 이 regime은 정확히는 "데이터가 충분히 넓게 커버되고 critic capacity가 충분히 큰" 상황이므로 **high-capacity / well-covered**로 부른다 (이후 모든 코드 변수명, 결과 키 이름에 `high_capacity_well_covered` 또는 `regime1`을 사용하고 `well_specified`라는 이름은 쓰지 않는다).

- Training state $s$: $\mathcal{N}(0, I_{d_s})$에서 균일 샘플 (broad coverage).
- Training action $a$: $a^*(s) + \mathcal{N}(0, \sigma_a^2 I_d)$, $\sigma_a = 0.5$ (optimal 근처 + noise, on-policy-like coverage).
- 각 critic $j$는 독립적인 minibatch bootstrap (Bernoulli mask, $p=0.8$)으로 같은 pool에서 학습.
- 충분한 데이터 (예: 50,000 transitions), 충분한 학습 (MSE loss, Adam, 최소 200 epoch 또는 validation loss plateau까지) → ensemble이 $Q^*$를 잘 근사하고, ensemble 간 disagreement는 주로 input space sparsity/network 초기화 차이에서 나옴.

**Optional (지금 당장 필수 아님):** 진짜 well-specified critic을 원하면, $Q_\phi(s,a) = -\frac{1}{2}(a - a_\phi(s))^\top H_\phi(s)(a-a_\phi(s))$ 형태로 critic class를 ground truth와 같은 quadratic-in-action parametric form으로 제한한 별도 regime을 추가할 수 있다. Phase A pilot 이후 시간이 허락하면 추가, 지금은 생략.

#### Regime 2: Underparameterized / misspecified

- 동일 데이터 분포, 동일 학습 절차.
- Critic capacity를 의도적으로 줄임 (hidden dim 256 → 16, 또는 layer 수를 1개로 축소).
- 결과: 모델이 $Q^*$의 곡률을 제대로 못 잡음 → systematic bias가 생기되, ensemble 간 disagreement는 (capacity가 작아도) 여전히 init 차이로 어느 정도 존재.

#### Regime 3: Shared-bias (A1 실패를 의도적으로 유도)

**⚠️ 데이터 크기 주의:** Regime 1/2와 같은 `n_states=50000`을 그대로 쓰면 안 된다. 50,000개면 $\sigma_a=0.05$로 좁혀도 in-distribution 영역이 촘촘하게 채워져서 "narrow data pool"의 의도(=OOD action에서 critic들이 합의해서 틀리는 collapsed disagreement)가 만들어지지 않을 수 있다. Shared-bias regime은 **별도의 작은 `n_states_shared_bias`** (예: 2,000–5,000)를 사용한다.

- Training state $s$: 동일 분포, 단 `n_states_shared_bias` (작게, 2,000–5,000)개만 샘플.
- Training action 분포를 **좁게** 제한: $a = a^*(s) + \mathcal{N}(0, 0.05^2 I_d)$ (거의 optimal action 근처에서만 학습).
- 모든 critic이 **동일한 data pool**에서 학습 (bootstrap mask 사용 안 함 — 또는 매우 강한 overlap의 약한 mask).
- 결과: ensemble이 OOD action에서 서로 "합의해서 틀리는" (collapsed disagreement, 그러나 large bias) 상황을 만듦. 이게 A1 (calibrated coverage) 실패가 예상되는 regime.
- **Pilot에서 반드시 확인:** OOD action (in-distribution sigma=0.05 범위를 벗어나는 action)에서 ensemble의 $q$ (disagreement)가 실제로 낮게 나오는지 (collapse가 의도대로 발생하는지) 먼저 확인한다. 만약 OOD에서도 critic들이 다양하게 틀리면 (collapse가 아니라 그냥 high-variance disagreement) regime 설계를 재조정해야 한다 (`n_states_shared_bias`를 더 줄이거나, bootstrap을 완전히 제거하거나, action sigma를 더 좁힘).

### 2.3 데이터 생성 및 학습 코드 골격

**Regime 이름 규칙 (코드 전체에서 일관되게 사용):** `'high_capacity_well_covered'`, `'misspecified'`, `'shared_bias'`. `'well_specified'`라는 문자열은 코드 어디에서도 사용하지 않는다.

```python
REGIME_N_STATES = {
    'high_capacity_well_covered': 50000,
    'misspecified': 50000,
    'shared_bias': 3000,  # 의도적으로 작게 -- §2.2 Regime 3 참조. Regime 1/2와 절대 같은 값 쓰지 말 것.
}
REGIME_SIGMA_A = {
    'high_capacity_well_covered': 0.5,
    'misspecified': 0.5,
    'shared_bias': 0.05,
}

def generate_dataset(gt: BanditGroundTruth, regime, seed):
    n_states = REGIME_N_STATES[regime]
    sigma_a = REGIME_SIGMA_A[regime]
    g = torch.Generator().manual_seed(seed)
    s = torch.randn(n_states, gt.d_s, generator=g)
    a_star = gt.a_star(s)
    a = a_star + sigma_a * torch.randn(n_states, gt.d, generator=g)
    q = gt.Q_star(s, a)
    return s, a, q  # q is the regression TARGET (no noise added to q itself; optionally add small label noise)

def train_critic_ensemble(gt, regime, N=10, d=8, d_s=8,
                            hidden=256, p_bootstrap=0.8, epochs=200, seed=0):
    s, a, q = generate_dataset(gt, regime, seed)
    # optional: add small Gaussian label noise to q (e.g. std=0.01 * q.std()) to avoid degenerate exact-fit
    critics = []
    for j in range(N):
        torch.manual_seed(seed * 1000 + j)
        net = CriticMLP(d, d_s, hidden=hidden if regime != 'misspecified' else 16)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        n_states = s.shape[0]
        if regime == 'shared_bias':
            mask = torch.ones(n_states, dtype=torch.bool)  # no bootstrap -> shared data -> shared bias
        else:
            mask = torch.bernoulli(torch.full((n_states,), p_bootstrap)).bool()
        s_j, a_j, q_j = s[mask], a[mask], q[mask]
        for ep in range(epochs):
            pred = net(s_j, a_j)
            loss = ((pred - q_j) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        critics.append(net)
    return critics
```

**Shared-bias collapse 검증 (pilot 단계 필수, §2.2 마지막 항목):**

```python
def verify_shared_bias_collapse(critics, gt, n_check=500, seed=99):
    """
    Shared-bias regime이 의도대로 OOD action에서 collapse를 만드는지 확인.
    in-distribution(sigma=0.05 근방) vs strongly-OOD action에서 ensemble disagreement(q)를 비교.

    NOTE (모듈 의존성): 이 함수는 compute_q_bar_ref, compute_spg_quantities (§3.0, §3 정의)를
    사용한다. 파일 구조(§8)상 critics.py가 spg_core.py를 import해야 한다는 뜻이다.
    즉 critics.py는 spg_core.py에 의존하므로, 구현 순서(§11)는 spg_core.py를 먼저
    완성한 뒤 이 검증 함수를 호출하는 순서로 진행한다 (생성 순서는 ground_truth.py →
    critics.py 골격 → spg_core.py → critics.py의 verify_shared_bias_collapse 호출 순).
    """
    g = torch.Generator().manual_seed(seed)
    s = torch.randn(n_check, gt.d_s, generator=g)
    a_star = gt.a_star(s)
    a_indist = a_star + 0.05 * torch.randn(n_check, gt.d, generator=g)
    a_ood = torch.empty(n_check, gt.d).uniform_(-1, 1, generator=g)

    q_bar_ref_check = compute_q_bar_ref(critics, s, a_indist)
    q_indist = compute_spg_quantities(critics, s, a_indist, q_bar_ref_check)['q']
    q_ood = compute_spg_quantities(critics, s, a_ood, q_bar_ref_check)['q']

    print(f"q (in-dist): mean={q_indist.mean():.6f}, std={q_indist.std():.6f}")
    print(f"q (OOD): mean={q_ood.mean():.6f}, std={q_ood.std():.6f}")
    # 의도된 동작: q_ood가 q_indist보다 "작거나 비슷" (collapse) 하면서 동시에
    # gt.g_star 기준 실제 error(e)는 OOD에서 커야 함 (아래로 같이 확인)
    e_indist_norm = (gt.g_star(s, a_indist) - compute_spg_quantities(critics, s, a_indist, q_bar_ref_check)['mu']).norm(dim=-1).mean()
    e_ood_norm = (gt.g_star(s, a_ood) - compute_spg_quantities(critics, s, a_ood, q_bar_ref_check)['mu']).norm(dim=-1).mean()
    print(f"|e| (in-dist): {e_indist_norm:.4f}, |e| (OOD): {e_ood_norm:.4f}")
    print("의도된 패턴: q_ood <= q_indist (낮은 disagreement) 이면서 e_ood_norm >> e_indist_norm (큰 실제 오류)")
    return dict(q_indist=q_indist.mean().item(), q_ood=q_ood.mean().item(),
                e_indist=e_indist_norm.item(), e_ood=e_ood_norm.item())
```

이 함수의 출력이 "의도된 패턴"과 다르면 (즉 OOD에서 $q$가 오히려 커지거나, $|e|$ 차이가 없으면) shared-bias regime 설계를 §2.2의 재조정 옵션(데이터 더 축소, bootstrap 완전 제거, action sigma 더 좁힘)으로 수정한다.


**구현 시 주의:** 매 critic마다 train loss를 로깅하고, 최종 평균 train loss가 합리적으로 작은지 (예: $Q^*$ scale 대비 1% 이하) 확인할 것. Regime 2는 의도적으로 misspecified이므로 loss가 더 크게 남는 게 정상.

---

## 3. SPG Quantities 계산 (research note §3.1, §4.1과 동일 수식)

이 부분이 핵심이다. 연구노트 §4.1의 `4.1 Core Update` 코드 블록을 **그대로 가져와서** synthetic 환경에 맞게 적용한다. 아래는 synthetic 버전으로 재정리한 것 — RL의 `pi_theta(s)` 대신 **임의의 query action $a$**에서 계산한다 (synthetic에서는 actor가 따로 없고, test point들에서 직접 평가).

```python
def compute_spg_quantities(critics, s, a, q_bar_ref, lambda_rel=0.1, eps_q=0.01, jitter=1e-8):
    """
    s, a: [B, d_s], [B, d], requires_grad 설정은 함수 내부에서 처리.
    critics: list of N CriticMLP
    q_bar_ref: REQUIRED. calibration split에서 1회 계산한 q.mean() 값 (float).
               이 함수를 호출하는 모든 곳(calibration, test, OOD, adaptive)에서
               동일한 q_bar_ref를 명시적으로 전달해야 한다. 이 함수 내부에서
               현재 batch의 q.mean()으로 묵시적 대체하지 않는다 -- 그렇게 하면
               test/OOD/adaptive batch마다 q_safe의 기준이 달라져서 결과 간
               비교가 깨끗하지 않게 된다 (calibration split을 새로 만드는 것과
               유사한 결과를 낳음). q_bar_ref 계산 방법은 §4.0 참조.
    Returns dict with mu, Sigma_hat, M, T, M_inv_mu, q, etc. (all torch tensors, detached where appropriate)
    """
    a_leaf = a.detach().requires_grad_(True)
    N = len(critics)
    grads = torch.stack([
        torch.autograd.grad(critics[j](s, a_leaf).sum(), a_leaf, retain_graph=True, create_graph=False)[0]
        for j in range(N)
    ], dim=0)  # [N, B, d]

    mu = grads.mean(dim=0)  # [B, d]
    grads_c = grads - mu.unsqueeze(0)
    Sigma_hat = torch.einsum('nbd,nbe->bde', grads_c, grads_c) / (N - 1)  # [B, d, d]

    q = Sigma_hat.diagonal(dim1=-2, dim2=-1).mean(dim=-1)  # [B]
    q_safe = q + eps_q * q_bar_ref

    d = a.shape[-1]
    eye = torch.eye(d, device=a.device).unsqueeze(0)
    M = Sigma_hat + lambda_rel * q_safe.view(-1, 1, 1) * eye
    M_num = M + jitter * eye

    M_inv_mu = torch.linalg.solve(M_num, mu.unsqueeze(-1)).squeeze(-1)  # [B, d]
    T = (mu * M_inv_mu).sum(dim=-1)  # [B]

    return dict(mu=mu, Sigma_hat=Sigma_hat, q=q, q_safe=q_safe, M=M,
                M_inv_mu=M_inv_mu, T=T, grads=grads)
```

### 3.0 $q_\text{bar\_ref}$ 계산 (한 번만, calibration split에서)

```python
def compute_q_bar_ref(critics, s_cal, a_cal):
    """
    Calibration split에서 1회 계산. 이후 모든 compute_spg_quantities 호출에
    이 값을 그대로 전달한다 (test, OOD, adaptive 전부 동일).
    """
    a_leaf = a_cal.detach().requires_grad_(True)
    N = len(critics)
    grads = torch.stack([
        torch.autograd.grad(critics[j](s_cal, a_leaf).sum(), a_leaf, retain_graph=True)[0]
        for j in range(N)
    ], dim=0)
    mu = grads.mean(dim=0)
    grads_c = grads - mu.unsqueeze(0)
    Sigma_hat = torch.einsum('nbd,nbe->bde', grads_c, grads_c) / (N - 1)
    q = Sigma_hat.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    return q.mean().item()
```

**호출 순서 강제:** 매 (d, regime, seed) 조합마다 `compute_q_bar_ref`를 calibration split에서 정확히 1번 호출하고, 그 결과를 `q_bar_ref` 변수에 저장해서 이후 모든 `compute_spg_quantities` 호출 (test split, OOD 분리, adaptive actor 학습 루프 내부 포함)에 동일하게 전달한다. `train_synthetic_actor` (§6)의 EMA 로직(`q_bar`, 학습 중 업데이트되는 값)과는 별개의 값이다 — 혼동하지 말 것. `q_bar_ref`는 evaluation에서 $q_\text{safe}$ 계산용 고정 기준치이고, `train_synthetic_actor` 내부의 `q_bar`는 실제 알고리즘(연구노트 §3.1)의 online EMA를 시뮬레이션하는 것으로 둘은 용도가 다르다.

**Rank condition 확인 (research note §8.1):** $d \in \{4, 8, 16\}$ 전 범위에서 $N=10$이면 $N-1=9 < d=16$일 때 $\hat\Sigma$이 rank-deficient하다. $\lambda_\text{rel} q_\text{safe} I$ 정규화가 $M$의 invertibility를 보장하므로 `M_inv_mu` 계산 자체는 문제없지만, **이 rank-deficiency가 H1a 측정에 미치는 영향을 $d=16$에서 명시적으로 체크**할 것 (아래 §5.1 참조).

---

## 4. 세 가지 데이터 분할과 $\beta$ Calibration

연구노트 §9 "데이터 분할" 그대로:

1. **Critic-training split:** 위 §2에서 이미 사용한 데이터. 재사용 안 함.
2. **Calibration split:** 새로 샘플링한 $(s, a)$ — action은 in-distribution 분포에서 (즉 critic 학습에 쓴 것과 같은 $a^*(s) + \sigma_a \mathcal{N}(0,I)$ 분포에서) 샘플링. 크기 예: 5,000 points.
3. **Test split:** Calibration과 별도로 새로 샘플링, in-distribution + OOD 섞어서 (아래 §5.2 참조). 크기 예: 5,000 points.
4. **Adaptive-policy test points:** 별도 절차 — 간단한 synthetic "actor" 시뮬레이션 (아래 §6 참조).

**실행 순서 (반드시 이 순서):**
1. Critic ensemble 학습 (§2).
2. Calibration split $(s_\text{cal}, a_\text{cal})$ 샘플링.
3. `q_bar_ref = compute_q_bar_ref(critics, s_cal, a_cal)` — **§3.0, calibration split에서 1회만 계산.**
4. 이후 `calibrate_beta`, `calibrate_beta_loo`, test split 평가, OOD 평가, adaptive actor 학습 등 **모든 `compute_spg_quantities` 호출에 이 동일한 `q_bar_ref`를 전달**한다.

### 4.1 $\beta$ Calibration (oracle, true $g^*$ 사용)

```python
def calibrate_beta(critics, gt, s_cal, a_cal, q_bar_ref, alpha=0.1, lambda_rel=0.1, eps_q=0.01, N_eff=1):
    quantities = compute_spg_quantities(critics, s_cal, a_cal, q_bar_ref, lambda_rel=lambda_rel, eps_q=eps_q)
    mu, M = quantities['mu'], quantities['M']
    g_star = gt.g_star(s_cal, a_cal)  # true gradient, closed-form
    e = g_star - mu  # [B, d]
    e_col = e.unsqueeze(-1)
    M_inv_e = torch.linalg.solve(M, e_col).squeeze(-1)
    r_m = torch.sqrt(N_eff * (e * M_inv_e).sum(dim=-1).clamp(min=0))  # [B]
    beta = torch.quantile(r_m, 1 - alpha).item()
    return beta, r_m
```

**고정 후 재사용 금지:** 이 $\beta$는 calibration split에서만 fit하고, test/adaptive split 평가에는 그대로 고정해서 사용한다. Test 데이터로 다시 fit하지 않는다.

### 4.2 LOO-β (ensemble self-calibration, research note §3.7)

```python
def calibrate_beta_loo(critics, s_cal, a_cal, alpha=0.1, lambda_rel=0.1, eps_q=0.01, N_eff=1):
    """
    Leave-one-out residual 기반 beta 추정. True g* 사용 안 함 -- 순수 ensemble 내부 정보.

    NOTE (q_bar 처리, §4.0 q_bar_ref와 구분): 이 함수는 compute_spg_quantities를 쓰지 않고
    LOO 전용 로직을 직접 구현하므로, q_bar_mj는 함수 내부에서 매번 그 batch(=calibration
    split, 고정됨)로 계산한다. 이 함수가 항상 동일한 calibration split (s_cal, a_cal)에서만
    호출된다면 (test/OOD 평가에는 쓰지 않는다면) 매 호출마다 같은 batch이므로 q_bar_mj가
    호출 간에 달라지는 문제가 없다 -- §3.0에서 지적한 문제(매 평가 batch마다 q_bar가
    달라지는 것)와는 다른 상황이다. 만약 이후 LOO-β를 test/OOD split에도 적용하게 되면,
    그때는 compute_spg_quantities와 동일하게 q_bar_ref를 외부에서 고정해서 넘기는 방식으로
    리팩토링한다.
    """
    N = len(critics)
    a_leaf = a_cal.detach().requires_grad_(True)
    grads = torch.stack([
        torch.autograd.grad(critics[j](s_cal, a_leaf).sum(), a_leaf, retain_graph=True)[0]
        for j in range(N)
    ], dim=0)  # [N, B, d]

    residuals = []
    for j in range(N):
        idx = [k for k in range(N) if k != j]
        g_minus_j = grads[idx]  # [N-1, B, d]
        mu_minus_j = g_minus_j.mean(dim=0)  # [B, d]
        gc = g_minus_j - mu_minus_j.unsqueeze(0)
        Sigma_minus_j = torch.einsum('nbd,nbe->bde', gc, gc) / (N - 2)  # [B, d, d], N-1 samples -> ddof=1 needs N-2
        q_mj = Sigma_minus_j.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
        q_bar_mj = q_mj.mean().item()
        q_safe_mj = q_mj + eps_q * q_bar_mj
        d = grads.shape[-1]
        eye = torch.eye(d).unsqueeze(0)
        M_minus_j = Sigma_minus_j + lambda_rel * q_safe_mj.view(-1, 1, 1) * eye
        diff = (grads[j] - mu_minus_j).unsqueeze(-1)
        M_inv_diff = torch.linalg.solve(M_minus_j + 1e-8 * eye, diff).squeeze(-1)
        r_j = torch.sqrt(N_eff * (((grads[j] - mu_minus_j) * M_inv_diff).sum(dim=-1)).clamp(min=0))
        residuals.append(r_j)
    residuals = torch.stack(residuals, dim=0)  # [N, B]
    beta_loo = torch.quantile(residuals.flatten(), 1 - alpha).item()
    return beta_loo, residuals
```

**주의:** $N-1$개 샘플로 $\hat\Sigma_{-j}$를 추정하므로 unbiased covariance의 분모는 $(N-1)-1 = N-2$. $d=16$, $N=10$이면 $N-2=8 < d=16$이라 **이 regime에서는 LOO covariance가 rank-deficient** — `lambda_rel` 정규화에 의존. 이게 바로 연구노트에서 지적한 "LOO의 rank deficiency가 한 단계 더 심해진다"는 부분이다. $d=16$ 결과는 별도로 flag해서 보고.

---

## 5. 측정 (연구노트 §9 "측정" 항목 1–10, 전부 구현)

### 5.1 Alignment (H1a)

State마다 true gradient error $e(s,a) = g^*(s,a) - \mu(s,a)$를 계산하고, $\hat\Sigma$의 eigenvector가 $e$ 방향을 얼마나 잘 설명하는지 측정.

```python
def alignment_metrics(critics, gt, s, a, k, q_bar_ref, lambda_rel=0.1, eps_q=0.01):
    quantities = compute_spg_quantities(critics, s, a, q_bar_ref, lambda_rel=lambda_rel, eps_q=eps_q)
    mu, Sigma_hat = quantities['mu'], quantities['Sigma_hat']
    g_star = gt.g_star(s, a)
    e = g_star - mu  # [B, d]

    # Eigendecomposition of Sigma_hat per state
    eigvals, eigvecs = torch.linalg.eigh(Sigma_hat)  # ascending order: eigvals[..., -1] is largest
    d = e.shape[-1]
    # top-k eigenvectors (largest k eigenvalues)
    U_k = eigvecs[..., -k:]  # [B, d, k]

    # Subspace metric R_k(s) = |P_topk e|^2 / |e|^2
    e_col = e.unsqueeze(-1)  # [B, d, 1]
    proj = U_k.transpose(-1, -2) @ e_col  # [B, k, 1]
    proj_norm_sq = (proj ** 2).sum(dim=(-1, -2))  # [B]
    e_norm_sq = (e ** 2).sum(dim=-1)  # [B]
    R_k = proj_norm_sq / e_norm_sq.clamp(min=1e-10)

    expected_random = k / d
    R_k_normalized = R_k / expected_random  # Go criterion: > 1

    # Null-space error (H1b): bottom (d-k) eigenvectors
    U_null = eigvecs[..., :-k] if k < d else eigvecs[..., :0]
    null_proj = U_null.transpose(-1, -2) @ e_col if k < d else torch.zeros(e.shape[0], 0, 1)
    null_error = (null_proj ** 2).sum(dim=(-1, -2)) if k < d else torch.zeros(e.shape[0])
    # Normalized fraction: ||P_null e||^2 / ||e||^2 -- raw squared norm은 dimension/error scale에
    # 민감하므로, 해석용으로는 이 normalized 버전을 같이 저장한다 (raw도 버리지 않고 둘 다 저장).
    null_error_fraction = null_error / e_norm_sq.clamp(min=1e-10)

    # Within-state rank correlation (per state, using all d eigvecs vs eigvals)
    # (u_k^T e)^2 vs lambda_k -- computed per state across all k=1..d eigenvectors
    proj_all = (eigvecs.transpose(-1, -2) @ e_col).squeeze(-1) ** 2  # [B, d]
    # rank correlation per state between proj_all and eigvals -> use scipy spearmanr per row, then average
    return dict(R_k=R_k, R_k_normalized=R_k_normalized, null_error=null_error,
                null_error_fraction=null_error_fraction,
                e=e, eigvals=eigvals, eigvecs=eigvecs, proj_all=proj_all, q=quantities['q'])
```

`k` 선택: pilot에서 $k \in \{1, 2, \lceil d/4 \rceil\}$ 정도를 비교해서 $R_k/(k/d)$가 가장 안정적으로 1보다 크게 나오는 $k$를 고정.

**Go 기준 (연구노트 §7):** Well-specified/mild misspec (Regime 1, 2)에서 $R_k/(k/d) > 1$이 bootstrap 95% CI로 확인되어야 함.

```python
def bootstrap_ci(values, n_boot=2000, ci=0.95):
    values = values.numpy() if torch.is_tensor(values) else values
    n = len(values)
    boot_means = []
    rng = np.random.default_rng(0)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        boot_means.append(values[idx].mean())
    lo = np.percentile(boot_means, (1 - ci) / 2 * 100)
    hi = np.percentile(boot_means, (1 + ci) / 2 * 100)
    return values.mean(), lo, hi
```

### 5.2 Coverage (A1) — Marginal vs. Adaptive, regime 1, 2만

```python
def coverage_test(critics, gt, s_test, a_test, beta, q_bar_ref, lambda_rel=0.1, eps_q=0.01, N_eff=1):
    quantities = compute_spg_quantities(critics, s_test, a_test, q_bar_ref, lambda_rel=lambda_rel, eps_q=eps_q)
    mu, M = quantities['mu'], quantities['M']
    g_star = gt.g_star(s_test, a_test)
    e = g_star - mu
    M_inv_e = torch.linalg.solve(M, e.unsqueeze(-1)).squeeze(-1)
    r_m = torch.sqrt(N_eff * (e * M_inv_e).sum(dim=-1).clamp(min=0))
    covered = (r_m <= beta)
    coverage_rate = covered.float().mean().item()
    return coverage_rate, r_m
```

Test split을 다음 3가지 OOD 정도로 나눠서 따로 측정 (모두 같은 $s$ 분포에서, action 분포만 다르게):
- **In-distribution:** $a = a^*(s) + 0.5\mathcal{N}(0,I)$ (critic 학습 분포와 동일)
- **Moderately OOD:** $a = a^*(s) + 1.5\mathcal{N}(0,I)$
- **Strongly OOD:** $a \sim \text{Uniform}(-1,1)^d$ (완전 무작위)

**Coverage–sharpness curve:** $\beta$를 여러 quantile level ($\alpha \in \{0.05, 0.1, 0.2, 0.3\}$)로 바꿔가며 coverage rate, gate acceptance rate, positive-improvement rate를 같이 plot.

### 5.3 Gating (H2) — 5종 gate 비교

연구노트 §4.4 표 그대로 구현.

**⚠️ 공정성 주의:** Oracle-β, LOO-β, percentile gate는 acceptance rate (몇 % state를 통과시키는지)가 서로 다를 수 있다 (예: oracle 10% vs. percentile 50%). 이 상태로 `pos_rate`를 직접 비교하면 "gate가 정보성 있는가"가 아니라 "더 적게 받아들이는 gate가 유리해 보이는" artifact일 수 있다. 따라서 **random baseline은 gate마다 따로, 그 gate의 acceptance count에 맞춰서** 만들어야 한다 — 단일 random gate를 percentile에만 맞춰서 재사용하지 않는다.

```python
def make_matched_random_gate(T, n_accept, seed=0):
    """주어진 gate와 동일한 accepted count를 갖는 random gate 생성."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(T), generator=g)
    mask = torch.zeros_like(T, dtype=torch.bool)
    mask[perm[:n_accept]] = True
    return mask

def compute_all_gates(quantities_test, beta_oracle, beta_loo, T_valid_for_quantile, rho=0.5, seed=0):
    T = quantities_test['T']
    N_eff = 1
    gates = {}
    gates['no_gate'] = torch.ones_like(T, dtype=torch.bool)
    gates['oracle_beta'] = (N_eff * T > beta_oracle ** 2)
    gates['loo_beta'] = (N_eff * T > beta_loo ** 2)
    threshold = torch.quantile(T_valid_for_quantile, rho)
    gates['percentile'] = (T > threshold)
    low_T_threshold = torch.quantile(T, 1 - rho)
    gates['low_T'] = (T < low_T_threshold)

    # 각 gate마다 동일 acceptance count를 갖는 random baseline을 별도로 생성
    matched_random = {}
    for name in ['oracle_beta', 'loo_beta', 'percentile']:
        n_accept = gates[name].sum().item()
        matched_random[f'random_matched_{name}'] = make_matched_random_gate(T, n_accept, seed=seed)
    gates.update(matched_random)

    return gates
```

**비교 시 규칙:** `oracle_beta`는 `random_matched_oracle_beta`와, `loo_beta`는 `random_matched_loo_beta`와, `percentile`은 `random_matched_percentile`과 비교한다. 서로 다른 gate의 random baseline을 섞어서 비교하지 않는다 (예: `oracle_beta` vs. `random_matched_percentile`은 acceptance count가 다르므로 비교 무의미).

각 gate에 대해 다음을 측정:
- **Linear improvement proxy:** $g^{*\top}\delta$ where $\delta = \sqrt{r^2/T} \cdot M^{-1}\mu$ (gate 통과한 state에서)
- **Actual improvement:** $Q^*(s, a+\delta) - Q^*(s,a)$ (closed-form으로 정확히 계산 가능 — synthetic의 핵심 이점)
- **Positive-improvement rate:** $\Pr[\text{actual improvement} > 0]$, gate별로.
- **Linear-positive but actual-negative rate (local linearization 붕괴 진단, §5.3.1):** $g^{*\top}\delta > 0$인데 실제 $Q^*(a+\delta) - Q^*(a) < 0$인 비율. 이게 크면 $\eta$ (step size)가 너무 커서 1차 근사가 깨지는 regime이라는 뜻.

```python
def evaluate_gate_improvement(gt, s, a, quantities, gate_mask, eta=0.1, eps_q=0.01, q_bar=None):
    mu, M, T = quantities['mu'], quantities['M'], quantities['T']
    q_safe = quantities['q_safe']
    r_sq = eta ** 2 * q_safe
    scale = (r_sq / T.clamp(min=1e-8)).sqrt()
    M_inv_mu = quantities['M_inv_mu']
    delta = scale.unsqueeze(-1) * M_inv_mu  # [B, d]

    g_star = gt.g_star(s, a)
    linear_improve = (g_star * delta).sum(dim=-1)
    a_new = a + delta  # USE_ACTION_CLIPPING=False (§0.1): clipping 안 함, unconstrained
    Q_old = gt.Q_star(s, a)
    Q_new = gt.Q_star(s, a_new)
    actual_improve = Q_new - Q_old

    masked_linear = linear_improve[gate_mask]
    masked_actual = actual_improve[gate_mask]
    pos_rate = (masked_actual > 0).float().mean().item() if gate_mask.sum() > 0 else float('nan')

    # linear-positive but actual-negative rate (§3.1 추가 진단)
    lin_pos_actual_neg = ((masked_linear > 0) & (masked_actual < 0)).float().mean().item() if gate_mask.sum() > 0 else float('nan')

    return dict(linear=masked_linear, actual=masked_actual, pos_rate=pos_rate,
                n_accepted=gate_mask.sum().item(), lin_pos_actual_neg_rate=lin_pos_actual_neg)
```

### 5.3.1 $\eta$ Sensitivity (synthetic에서도 측정)

$Q^*(a+\delta) - Q^*(a)$는 1차항(선형, $g^{*\top}\delta$)뿐 아니라 2차항도 포함한다 (quadratic ground truth이므로 2차항이 정확히 존재). $\eta$가 크면 $\delta$가 커지고, oracle gate를 통과한 state라도 실제 improvement가 나빠질 수 있다. 이미 학습된 critic ensemble로 $\delta$만 다시 계산하면 되므로 추가 학습 비용은 없다.

```python
ETA_SWEEP = [0.03, 0.1, 0.3]

def eta_sensitivity_sweep(gt, s, a, quantities, gate_mask, eps_q=0.01):
    results = {}
    for eta in ETA_SWEEP:
        results[eta] = evaluate_gate_improvement(gt, s, a, quantities, gate_mask, eta=eta, eps_q=eps_q)
    return results
```

각 (regime, $d$, gate)에 대해 $\eta \in \{0.03, 0.1, 0.3\}$에서 `pos_rate`와 `lin_pos_actual_neg_rate`를 같이 보고하여, 어느 $\eta$에서 local linear approximation이 깨지기 시작하는지 확인한다.

**핵심 비교 (연구노트 §9.5):** Oracle β gate vs. no gate vs. random gate vs. percentile gate vs. LOO-β gate의 `pos_rate`를 막대그래프로 정리. Oracle gate가 random보다 의미 있게 높아야 H2가 성립하고 (method 자체의 이론적 상한 확인), percentile/LOO-β가 oracle에 얼마나 가까운지가 theory-practice gap의 크기.

### 5.4 LOO-β 검증 (theory-practice bridge)

```python
def validate_loo_beta(beta_oracle_list, beta_loo_list, N_list):
    """
    beta_oracle_list, beta_loo_list: 여러 (regime, d, N, seed) 조합에서 계산한 값들의 리스트.
    N_list: 각 항목에 대응하는 ensemble size.
    """
    import scipy.stats as stats
    corr, _ = stats.pearsonr(beta_oracle_list, beta_loo_list)
    bias = (np.array(beta_loo_list) - np.array(beta_oracle_list)).mean()
    # N별 stability: 같은 (regime, d) 조합에서 N을 바꿔가며 beta_loo의 변동성(std) 측정
    return dict(correlation=corr, bias=bias)
```

$N \in \{5, 10, 20\}$로 ensemble size를 바꿔가며 $\hat\beta_\text{LOO}$의 stability를 측정 (특히 $d=16$에서 $N$이 작을 때 LOO rank deficiency 영향이 커지는지 확인).

### 5.5 T score 분리 (§4.6)

```python
def t_score_ablation(quantities):
    mu, M, Sigma_hat = quantities['mu'], quantities['M'], quantities['Sigma_hat']
    T_combined = quantities['T']
    M_trace = M.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    T_inv_uncertainty = 1.0 / M_trace.clamp(min=1e-8)
    T_raw_signal = (mu ** 2).sum(dim=-1)
    return dict(combined=T_combined, inv_uncertainty=T_inv_uncertainty, raw_signal=T_raw_signal)

def state_overlap_rate(gate_a, gate_b):
    intersection = (gate_a & gate_b).sum().item()
    union = (gate_a | gate_b).sum().item()
    return intersection / max(union, 1)
```

Combined $T$ gate와 raw signal gate의 overlap rate, 그리고 각각의 `pos_rate` (positive-improvement rate)를 비교. Overlap이 낮고 combined가 raw보다 pos_rate가 높으면, gate가 단순 "큰 gradient 선택"이 아니라는 증거.

### 5.6 Collapse × Alignment Cross-tabulation (§3.8 partial collapse)

```python
def collapse_alignment_crosstab(q_values, R_k_normalized, tau_collapse, q_bar):
    is_collapsed = q_values < tau_collapse * q_bar
    is_low_alignment = R_k_normalized < 1.0
    # 4 cells: (collapsed, low_align), (collapsed, high_align), (not_collapsed, low_align), (not_collapsed, high_align)
    crosstab = {
        'collapsed_low_align': (is_collapsed & is_low_alignment).float().mean().item(),
        'collapsed_high_align': (is_collapsed & ~is_low_alignment).float().mean().item(),
        'not_collapsed_low_align': (~is_collapsed & is_low_alignment).float().mean().item(),
        'not_collapsed_high_align': (~is_collapsed & ~is_low_alignment).float().mean().item(),
    }
    return crosstab
```

`not_collapsed_low_align` 비율이 의미 있게 크면 (예: 10%+), partial collapse (q가 정상인데 alignment가 낮은 state)가 실제로 존재한다는 증거 — 현재 validity check가 놓치는 failure mode.

### 5.7 Scale Invariance (H5) 및 Per-dimension Rescaling

```python
def scale_invariance_test(critics_per_scale, gt, s, a, scale_factors=[0.1, 1.0, 10.0]):
    """
    reward(여기서는 Q*) scale을 바꿨을 때 actor update direction (M_inv_mu / |M_inv_mu|)이 불변인지 확인.
    Critic을 scale*Q*로 재학습해야 하므로, 이 함수는 호출 전 critics_per_scale[scale]이
    이미 scale별로 재학습되어 있어야 함.

    q_bar_ref 주의: 각 scale은 서로 다른 critic ensemble(다른 크기의 target으로 학습됨)이므로,
    q_bar_ref도 scale마다 별도로 그 scale의 calibration split에서 계산해야 한다 (공유 불가 --
    scale이 다르면 gradient 크기 자체가 다르므로 q의 scale도 다르다).
    """
    results = {}
    for scale in scale_factors:
        c = critics_per_scale[scale]
        q_bar_ref_scale = compute_q_bar_ref(c, s, a)  # scale별 별도 계산
        quantities = compute_spg_quantities(c, s, a, q_bar_ref_scale)
        direction = quantities['M_inv_mu'] / quantities['M_inv_mu'].norm(dim=-1, keepdim=True).clamp(min=1e-8)
        results[scale] = direction
    base_dir = results[scale_factors[0]]
    for scale in scale_factors[1:]:
        cos_sim = (base_dir * results[scale]).sum(dim=-1)
        results[f'cos_sim_vs_base_{scale}'] = cos_sim
    return results
```

Scale invariance 검증을 위해서는 각 scale factor마다 critic ensemble을 별도로 재학습해야 한다 (target $Q^*$를 scale배 한 데이터로). Pilot 단계에서는 1개 regime, 1개 $d$에서만 먼저 확인.

### 5.8 Random Rotation Control (appendix)

**⚠️ 버그 주의 (반드시 이 형태로 구현):** $\mu$를 $M$과 같이 회전시키면 $T = \mu^\top M^{-1}\mu$가 (수치 오차 수준까지) 거의 정확히 보존되어 — $M^{-1}$의 회전이 $\mu$의 회전과 상쇄되기 때문 — control로서 아무 의미가 없다. 우리가 검증하려는 것은 "$M$의 eigenstructure 자체가 의미 있는 정보를 담고 있는가"이므로, **$\mu$는 고정하고 $M$만 회전**시켜야 한다.

```python
def random_rotation_control(quantities, d, seed=0):
    g = torch.Generator().manual_seed(seed)
    R, _ = torch.linalg.qr(torch.randn(d, d, generator=g))  # random orthogonal matrix
    M_rot = R @ quantities['M'] @ R.transpose(-1, -2)
    mu = quantities['mu']  # mu는 회전시키지 않는다 -- 고정
    eye = torch.eye(d).unsqueeze(0)
    M_inv_mu_rot = torch.linalg.solve(M_rot + 1e-8 * eye, mu.unsqueeze(-1)).squeeze(-1)
    T_rot = (mu * M_inv_mu_rot).sum(dim=-1)
    return T_rot  # compare distribution to original quantities['T']: 이게 유의미하게 달라야 control이 성립
```

**검증 (구현 직후 필수 실행):** $T_\text{rot}$의 분포가 원래 $T$의 분포와 명확히 다른지 (예: 평균/분산이 다르거나, paired sample에서 큰 차이) 확인. 만약 $T_\text{rot} \approx T$로 거의 같다면 구현에 버그가 있는 것 — $\mu$가 어딘가에서 같이 회전되고 있는지 확인할 것.

---

## 6. Adaptive-Policy Test Points (간단한 synthetic actor)

연구노트 §9 "Adaptive-policy test points": "학습 중 actor가 선택한 action에 동일한 고정 β를 적용." Synthetic에서는 실제 actor 학습 루프를 간단히 시뮬레이션한다.

```python
class SimpleSyntheticActor(nn.Module):
    def __init__(self, d, d_s, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_s, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, d), nn.Tanh()
        )
    def forward(self, s):
        return self.net(s)

def train_synthetic_actor(critics, gt, d, d_s, n_steps=2000, batch_size=256,
                            eta=0.1, rho=0.5, lambda_rel=0.1, eps_q=0.01,
                            tau_collapse=0.05, min_ema_steps=200, lr=1e-3, seed=0):
    """
    SPG의 §4.1 알고리즘을 그대로 synthetic critic ensemble 위에서 돌려서
    actor가 선택하는 action들을 모은다. 이게 "adaptive-policy test points"가 된다.

    NOTE (q_bar vs. q_bar_ref, §3.0과 구분): 여기서의 q_bar는 §3.0의 고정된 q_bar_ref와
    다른 개념이다. 이 함수는 실제 연구노트 §3.1의 online EMA 알고리즘을 그대로 시뮬레이션
    하므로, q_bar가 매 step마다 업데이트되는 것이 의도된 동작이다 (실제 RL 학습 루프에서
    critic이 학습되면서 q의 scale이 변하는 것을 흉내). compute_spg_quantities 호출 시
    q_bar_ref 위치에 이 step의 (EMA 업데이트 전) q_bar_prev 값을 넘긴다.
    """
    torch.manual_seed(seed)
    actor = SimpleSyntheticActor(d, d_s)
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    q_bar = None
    ema_steps = 0
    collected_states, collected_actions = [], []

    for step in range(n_steps):
        s = torch.randn(batch_size, d_s)
        a_leaf = actor(s).detach().requires_grad_(True)

        # q_bar_prev: EMA 업데이트 전 값을 compute_spg_quantities의 q_bar_ref로 사용
        # (연구노트 §3.1: "EMA는 validity check 이전의 값을 사용하고, 이후 업데이트한다"와 동일 원칙을
        #  q_safe 계산에도 적용. 첫 step에서는 q_bar가 아직 없으므로 그 step 자신의 batch로
        #  1회성 추정한다 -- 이건 §3.0의 "매 평가 batch마다 기준이 바뀌는" 문제와 다르다:
        #  여기서는 이게 알고리즘의 의도된 warm-up 동작이다.)
        if q_bar is None:
            q_bar_ref_this_step = compute_q_bar_ref(critics, s, a_leaf.detach())
        else:
            q_bar_ref_this_step = q_bar

        quantities = compute_spg_quantities(critics, s, a_leaf, q_bar_ref_this_step, lambda_rel=lambda_rel, eps_q=eps_q)
        q = quantities['q']
        ema_steps += 1
        q_bar_prev = q_bar if q_bar is not None else q.mean().item()
        valid_mask = torch.zeros_like(q, dtype=torch.bool) if ema_steps < min_ema_steps else (q > tau_collapse * q_bar_prev)
        q_bar = q_bar_prev * 0.99 + q.mean().item() * 0.01 if q_bar is not None else q.mean().item()

        T = quantities['T']
        T_valid = T[valid_mask]
        if T_valid.numel() > 0:
            threshold = torch.quantile(T_valid, rho)
            gate = valid_mask & (T > threshold)
        else:
            gate = torch.zeros_like(valid_mask)

        scale = (eta ** 2 * quantities['q_safe'] / T.clamp(min=1e-8)).sqrt()
        delta = gate.float().unsqueeze(-1) * scale.unsqueeze(-1) * quantities['M_inv_mu']
        a_target = (a_leaf.detach() + delta).clamp(-1, 1) if USE_ACTION_CLIPPING else (a_leaf.detach() + delta)
        d_proj = a_target - a_leaf.detach()

        a_new = actor(s)
        loss = -(a_new * d_proj.detach()).sum(dim=-1).mean()
        opt.zero_grad(); loss.backward(); opt.step()

        if step >= n_steps - 500:  # collect last 500 steps' worth of (s, a) as adaptive test points
            collected_states.append(s.detach())
            collected_actions.append(actor(s).detach())

    return actor, torch.cat(collected_states), torch.cat(collected_actions)
```

이렇게 모은 `(s, a)` 쌍에 대해 §5의 모든 측정 (alignment, coverage)을 **adaptive 분리**로 다시 수행한다. **Adaptive coverage가 marginal coverage보다 낮으면 핵심 failure mode** (연구노트 §9.3) — 반드시 보고.

---

## 7. 실행 매트릭스 (Pilot → Confirmatory)

### 7.1 Pilot (먼저 실행, 결과로 hyperparameter 고정)

| 항목 | 값 |
|---|---|
| $d$ | 8 (중간값으로 시작) |
| Regime | `high_capacity_well_covered`, `shared_bias` (collapse 패턴 확인 위해 두 regime 모두 포함) |
| Seeds | 2 |
| 목적 | $k$ (top-k subspace), $\tau_\text{collapse}$, `min_ema_steps`, $\eta$ 후보 범위 고정. Sanity check (§1.3 test) 통과 확인. |

Pilot에서 확인할 것:
1. `test_g_star_matches_autograd()` 통과.
2. Critic ensemble train loss가 합리적 수준으로 수렴.
3. $k \in \{1, 2, \lceil d/4 \rceil\}$ 중 $R_k/(k/d)$가 가장 안정적인 값 선택.
4. `verify_shared_bias_collapse` (§2.3) 결과가 의도된 패턴(OOD에서 $q$는 낮고 $|e|$는 큼)을 보이는지 확인. 안 보이면 §2.2의 재조정 옵션 적용 후 재확인.
5. $\eta \in \{0.03, 0.1, 0.3\}$ (§5.3.1) 중 `lin_pos_actual_neg_rate`가 과도하게 높지 않은 (local linear approximation이 깨지지 않는) 범위 확인.
6. Pilot 결과를 별도 로그 파일에 저장 — confirmatory에 재사용 금지 (연구노트 §7 "Pilot/Confirmatory 분리").

### 7.2 Confirmatory (본 실행)

**Regime 이름:** `high_capacity_well_covered`, `misspecified`, `shared_bias` (§2.2, §2.3 명명 규칙 그대로 사용).

| $d$ | Regime | Seeds | 비고 |
|---|---|---|---|
| 4 | `high_capacity_well_covered` | 5 | |
| 4 | `misspecified` | 5 | |
| 4 | `shared_bias` | 5 | A1 실패 예상, limitation 검증용. `n_states_shared_bias` 사용 (§2.2, §2.3) |
| 8 | `high_capacity_well_covered`, `misspecified`, `shared_bias` | 5 each | |
| 16 | `high_capacity_well_covered`, `misspecified`, `shared_bias` | 5 each | Rank-deficiency 영향 특별 주시 (§4.2 LOO, §8.1) |

각 (d, regime, seed) 조합마다:
1. Ground truth 생성 (seed 고정).
2. Critic ensemble 학습 ($N=10$ default).
3. Calibration split에서 `q_bar_ref` 계산 (§3.0) → oracle $\beta$, LOO $\beta$ 계산.
4. Test split (in-dist / moderate OOD / strong OOD)에서 coverage, alignment 측정 (동일 `q_bar_ref` 사용).
5. Adaptive actor 학습 후 adaptive test points에서 coverage, alignment 재측정.
6. 5종 gate 비교 (matched random baseline 포함, §5.3), T score ablation, collapse-alignment crosstab 전부 실행.
7. $\eta \in \{0.03, 0.1, 0.3\}$ sweep (§5.3.1)으로 gate evaluation 반복, `pos_rate`와 `lin_pos_actual_neg_rate` 기록.
8. 모든 결과를 구조화된 형식 (csv 또는 json)으로 저장.

$N_\text{eff}$ 비교를 위해 $N \in \{5, 10, 20\}$도 1개 $(d, \text{regime}) = (8, \text{high\_capacity\_well\_covered})$ 조합에서 추가 실행.

---

## 8. 파일 구조 (생성할 코드)

```
spg_phase_a/
├── ground_truth.py        # BanditGroundTruth, sanity check 함수
├── critics.py              # CriticMLP, generate_dataset, train_critic_ensemble
├── spg_core.py              # compute_spg_quantities, calibrate_beta, calibrate_beta_loo
├── metrics.py               # alignment_metrics, coverage_test, gating 관련 전부, t_score_ablation, crosstab
├── synthetic_actor.py       # SimpleSyntheticActor, train_synthetic_actor
├── run_pilot.py             # §7.1 pilot 실행 스크립트
├── run_confirmatory.py      # §7.2 confirmatory 실행 스크립트 (pilot에서 고정된 k, tau_collapse 등을 인자로 받음)
├── analyze_results.py       # 결과 집계, bootstrap CI, plot 생성
└── results/
    ├── pilot/
    └── confirmatory/
```

각 모듈은 독립적으로 import 가능해야 하고, 함수 단위로 unit test 가능해야 한다 (특히 §1.3의 sanity check는 `ground_truth.py`에 포함해서 모듈 import 시 자동 실행 또는 별도 `pytest` 파일로 분리).

---

## 9. 결과 저장 포맷

```python
# 각 (d, regime, seed) 조합마다 하나의 결과 dict를 json으로 저장
result = {
    'd': d, 'regime': regime, 'seed': seed, 'N': N, 'k': k,
    'critic_train_loss': {...},
    'beta_oracle': float, 'beta_loo': float,
    'alignment': {
        'in_dist': {'R_k_mean': ..., 'R_k_ci': [lo, hi], 'null_error_mean': ...},
        'moderate_ood': {...}, 'strong_ood': {...}, 'adaptive': {...}
    },
    'coverage': {
        'marginal': {'in_dist': float, 'moderate_ood': float, 'strong_ood': float},
        'adaptive': float
    },
    'gating': {
        'oracle_beta': {'pos_rate': ..., 'n_accepted': ...},
        'loo_beta': {...}, 'percentile': {...}, 'random': {...}, 'low_T': {...}
    },
    't_score_ablation': {
        'combined_vs_raw_overlap': float,
        'combined_pos_rate': float, 'raw_pos_rate': float
    },
    'collapse_alignment_crosstab': {...}
}
```

`analyze_results.py`에서 모든 json을 모아 (d, regime)별로 aggregate, bootstrap CI 계산, 연구노트 §7 Go/No-Go 기준과 자동 비교하는 요약 테이블을 생성한다.

---

## 10. Go/No-Go 자동 판정 (연구노트 §7 그대로 구현)

```python
def auto_go_no_go(aggregated_results, alpha=0.1, coverage_tolerance=0.05):
    """
    aggregated_results: regime별, d별로 집계된 결과.
    연구노트 §7의 기준을 코드로 그대로 옮긴 것.

    A1 coverage와 H2 gating informativeness는 서로 다른 양을 측정하므로 분리한다:
    - A1: r_m(s) <= beta인 비율이 1-alpha 근처인가 (calibration이 맞았는가)
    - H2: gate를 통과한 state의 positive-improvement rate가 matched random보다 높은가 (gate가 정보성 있는가)
    """
    checks = {}

    # H1a: high-capacity/well-covered, mild misspec에서 R_k/(k/d) > 1, bootstrap 95% CI > 1
    for regime in ['high_capacity_well_covered', 'misspecified']:
        for d in [4, 8, 16]:
            key = f'H1a_{regime}_d{d}'
            r = aggregated_results[regime][d]['alignment']['in_dist']
            checks[key] = r['R_k_ci'][0] > 1.0  # lower bound of CI > 1

    # A1 coverage: r_m(s) <= beta인 비율이 (1-alpha) 근처인가. coverage_rate는
    # §5.2 coverage_test()가 직접 반환하는 값 (gate acceptance/pos_rate와 무관, 별개 양).
    target_coverage = 1 - alpha
    for regime in ['high_capacity_well_covered', 'misspecified']:
        for d in [4, 8, 16]:
            key = f'A1_{regime}_d{d}'
            cov = aggregated_results[regime][d]['coverage']['marginal']['in_dist']
            checks[key] = cov >= target_coverage - coverage_tolerance

    # A1 expected failure: shared-bias regime은 coverage 실패가 예상됨 (limitation 검증 목적).
    # 이 항목은 overall GO 판정에 포함하지 않고 별도로만 기록 (실패해도 정상).
    for d in [4, 8, 16]:
        key = f'A1_shared_bias_d{d}_FAILURE_EXPECTED'
        cov = aggregated_results['shared_bias'][d]['coverage']['marginal']['in_dist']
        checks[key] = cov >= target_coverage - coverage_tolerance  # 참고용 기록, GO 판정에서 제외

    # H2: gate informativeness. 각 gate를 그 gate에 matched된 random baseline과 비교
    # (random_matched_oracle_beta는 oracle_beta와 동일 acceptance count, §5.3 참조)
    for regime in ['high_capacity_well_covered', 'misspecified']:
        for d in [4, 8, 16]:
            key = f'H2_oracle_{regime}_d{d}'
            g = aggregated_results[regime][d]['gating']
            checks[key] = g['oracle_beta']['pos_rate'] > g['random_matched_oracle_beta']['pos_rate']

            key2 = f'H2_percentile_{regime}_d{d}'
            checks[key2] = (g['percentile']['n_accepted'] / aggregated_results[regime][d]['n_test'] >= 0.2) and \
                            (g['percentile']['pos_rate'] > g['random_matched_percentile']['pos_rate'])

    # GO 판정에는 shared-bias의 "FAILURE_EXPECTED" 항목을 제외한 나머지만 사용
    go_relevant_checks = {k: v for k, v in checks.items() if 'FAILURE_EXPECTED' not in k}
    overall_go = all(go_relevant_checks.values())
    return checks, overall_go
```

**최종 출력:** Pass/Fail 테이블 (regime × d 매트릭스), 그리고 overall GO/NO-GO 판정. 이 출력을 사람이 검토 후 Phase B 진행 여부를 결정한다 — **자동 판정 결과만으로 바로 Phase B에 진입하지 않는다** (research note's pilot/confirmatory 분리 원칙).

---

## 11. 구현 순서 (Claude Code 작업 순서, 권장)

**전체 순서: sanity check → 단일 조합 smoke test → pilot → confirmatory.** 바로 confirmatory 전체 매트릭스로 가지 않는다.

1. `ground_truth.py` 작성 + sanity check (§1.3) 통과 확인. **이게 안 되면 멈추고 보고.**
2. `critics.py` 작성, $d=8$, Regime `high_capacity_well_covered`에서 critic ensemble 1개 학습해보고 train loss 확인.
3. `spg_core.py` 작성 (`compute_q_bar_ref`, `compute_spg_quantities`). NaN/Inf 없이 동작하는지 확인 (특히 $M$ invertibility).
4. `metrics.py`의 `alignment_metrics`, `coverage_test` 작성 후 1개 조합에서 결과값이 합리적 범위인지 (R_k가 0~∞ 아닌 정상 범위) 확인.
5. `calibrate_beta`, `calibrate_beta_loo` 작성, 둘이 비슷한 order of magnitude인지 1개 조합에서 확인.
6. 5종 gate 비교 로직 작성 (`compute_all_gates`, `make_matched_random_gate`), `evaluate_gate_improvement` 확인.
7. `synthetic_actor.py` 작성, 짧은 step (예: 200 step)으로 먼저 actor 학습이 diverge하지 않는지 확인.

**Step 8 (단일 조합 smoke test, 신규 — pilot 이전 필수 게이트):** 정식 pilot 전에 **단 하나의 조합**으로 전체 파이프라인이 끝까지 동작하는지 먼저 확인한다.

| 항목 | 값 |
|---|---|
| $d$ | 4 |
| Regime | `high_capacity_well_covered` |
| $N$ | 10 |
| Seed | 0 |

이 조합에서 다음을 전부 통과해야 다음 단계로 진행한다:
- Critic train loss가 정상 범위 (발산하지 않음).
- `Sigma_hat`에 NaN 없음.
- $M$이 invertible ($M_\text{num}$ solve가 에러 없이 동작).
- $T$의 분포가 정상 (모두 0이거나 모두 동일하지 않음).
- `beta_oracle`, `beta_loo`가 비슷한 order of magnitude (예: 10배 이상 차이나지 않음 — 차이나면 LOO 구현 또는 calibration 로직 재점검).
- **Oracle gate acceptance rate가 0%도 100%도 아님** (둘 다이면 $\beta$ calibration이 의미 없게 작동 중이라는 신호 — `alpha` 값이나 calibration split 크기 재검토).
- `verify_shared_bias_collapse` (shared_bias regime에 한해): 의도된 collapse 패턴이 실제로 나타나는지 (§2.3).

이 smoke test가 통과하지 않으면 **pilot으로 넘어가지 말고 먼저 보고할 것.**

8. `run_pilot.py` 작성 및 실행 (§7.1, Step 8 smoke test 통과 후).
9. Pilot 결과 보고 — **이 시점에서 사람에게 중간 보고하고 $k$, $\tau_\text{collapse}$, $\eta$ 범위 등 hyperparameter 확정 여부 확인받을 것.** Pilot에서 regime 1/2/3가 의도한 패턴대로 나오는지도 같이 보고 (Regime 1: coverage/alignment 양호, Regime 2: 약하지만 signal 존재, Regime 3: coverage 실패 또는 collapse 확인). 이 패턴이 안 나오면 regime 설계부터 재검토.
10. `run_confirmatory.py` 작성 및 실행 (§7.2 전체 매트릭스).
11. `analyze_results.py`로 집계, Go/No-Go 자동 판정, 결과 요약 보고.

각 단계에서 문제가 생기면 (NaN, 수렴 안 함, sanity check 실패 등) 다음 단계로 넘어가지 말고 먼저 보고할 것.

---

## 12. 알려진 위험 요소 (미리 인지)

- **$d=16$에서 LOO covariance rank-deficiency:** §4.2에서 언급. `lambda_rel` 정규화로 invertibility는 보장되지만 추정치 자체의 quality가 낮을 수 있음. 결과 해석 시 별도 flag.
- **Regime 3 (shared-bias)에서 critic이 너무 잘 맞아버릴 위험:** 의도는 "좁은 data 분포에서 학습해서 OOD에서 collapse"인데, 만약 OOD action에서도 우연히 critic들이 비슷한 (그러나 틀린) 값을 내지 않고 그냥 다양하게 틀리면 의도한 "collapsed disagreement" 상황이 안 만들어짐. Pilot에서 `verify_shared_bias_collapse` (§2.3)로 먼저 확인.
- **Adaptive actor가 학습 초반 발산:** `min_ema_steps` 동안 `valid_mask`가 전부 False라 gate가 전혀 안 열림 → action이 random에 가까운 상태로 머무를 수 있음. 이건 의도된 동작 (§3.1 EMA warm-up)이지만, 전체 `n_steps`가 너무 작으면 adaptive test point가 의미 없어짐. `n_steps`를 `min_ema_steps`의 최소 5배 이상으로 설정.
- **Numerical solve 실패:** `torch.linalg.solve`가 ill-conditioned matrix에서 경고/에러를 낼 수 있음. `jitter` 추가가 되어 있는지 모든 호출 지점에서 확인.
- **Random rotation control 구현 버그 (수정 완료, §5.8):** $\mu$를 $M$과 같이 회전시키면 $T$가 거의 보존되어 control이 무력화된다. 반드시 $\mu$는 고정, $M$만 회전시킬 것 — 구현 직후 $T_\text{rot}$이 원래 $T$와 명확히 다른 분포인지 검증.
- **Gate 비교의 random baseline 불일치 (수정 완료, §5.3):** Oracle/LOO/percentile gate는 acceptance rate가 서로 다르므로, 단일 random gate를 재사용하면 비교가 불공정해진다. 각 gate에 matched된 random baseline(`random_matched_*`)을 따로 만들어야 하고, 비교 시 짝이 맞는 것끼리만 비교한다.
- **A1 coverage check와 H2 gate informativeness 혼동 (수정 완료, §10):** A1은 `coverage_rate ≈ 1-alpha`를 직접 확인해야 하며, gate acceptance rate나 positive-improvement rate로 대체하면 안 된다. `auto_go_no_go`에서 두 체크가 분리되어 있는지 구현 후 재확인.
- **`q_bar_ref` 일관성 (수정 완료, §3.0, §4):** Calibration split에서 1회 계산한 `q_bar_ref`를 모든 이후 평가(test, OOD, adaptive)에 동일하게 전달해야 한다. `compute_spg_quantities`가 이 인자 없이는 호출되지 않도록 (필수 위치 인자로) 강제되어 있는지 확인.

---

## 13. 산출물 (이 Phase가 끝났을 때 있어야 하는 것)

1. 위 §8 파일 구조 전체 (코드).
2. `results/confirmatory/` 안의 모든 raw json 결과.
3. `analyze_results.py`가 생성하는 요약 테이블 (regime × d × Go/No-Go 매트릭스).
4. Coverage-sharpness curve plot (regime별, d별).
5. Gate 비교 bar chart (5종 gate의 pos_rate).
6. Collapse-alignment crosstab heatmap.
7. LOO-β vs oracle-β scatter plot (correlation 표시).
8. 최종 GO/NO-GO 권고 — 사람이 검토할 수 있는 요약 문서 (markdown 1페이지 정도).
