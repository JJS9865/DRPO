# 연구 계획서
## Directional Robust Policy Optimization under Critic Gradient Uncertainty

---

## 1. Summary

Actor-critic에서 policy는 Q의 gradient 신호를 따라 업데이트된다. 기존 연구들은 Q 추정의 신뢰도 문제를 value target 수준에서 다뤘지만, actor가 최대화하는 scalar value를 보수적으로 만들더라도 **actor update는 action space에서 uncertainty-dependent anisotropic metric을 사용하지 않는다.**

본 연구는 Q-ensemble의 action gradient covariance로 정의되는 **directional critic uncertainty** 아래에서 robust action-space policy improvement를 정식화한다. Ellipsoidal gradient uncertainty set과 $\Sigma$-trust region을 동시에 사용하면 closed-form optimal update:

$$\delta^*_\text{rob}(s) = \mathbf{1}[N_\text{eff} \cdot T(s) > \beta^2] \cdot \sqrt{\frac{r(s)^2}{T(s)}} \cdot M(s)^{-1}\mu(s)$$

가 도출된다. 여기서 $\mu = \frac{1}{N}\sum_j \nabla_a Q_j$, $q_\text{safe}(s) = q(s) + \epsilon_q\bar{q}_t$, $M(s) = \hat\Sigma(s) + \lambda_\text{rel}q_\text{safe}(s)I$, $r(s)^2 = \eta^2 q_\text{safe}(s)$, $T(s) = \mu(s)^\top M(s)^{-1}\mu(s)$이다.

이 단일 formulation으로부터 update **direction** ($M^{-1}\mu$), **magnitude** ($\sqrt{r^2/T}$), **whether to update** ($\mathbf{1}[N_\text{eff}T > \beta^2]$)가 동시에 결정된다.

**이론 범위:** Deterministic policy (TD3 계열). Stochastic policy extension은 추후 확장이다.

Calibrated $\beta$를 얻기 어려운 실제 offline RL에서는 $\delta^*_\text{rob}$의 practical relaxation인 relative confidence filtering ($\hat\delta_\text{rel}$)을 사용한다. Practical method에서 $T(s)$는 calibrated confidence가 아니라 **relative gradient signal-to-disagreement score**이다.

---

## 2. Background

### 2.1 Related Work

| 논문 | 핵심 내용 |
|------|-----------|
| **CDQ / TD3** (Fujimoto et al., ICML 2018) | N=2 ensemble min으로 Q overestimation 억제. |
| **TD3+BC** (Fujimoto & Gu, NeurIPS 2021) | TD3에 BC regularization 추가. Deterministic offline base. |
| **SAC-N / EDAC** (An et al., NeurIPS 2021) | N개 ensemble의 $\min_j Q_j$를 actor objective로. EDAC는 $\Sigma$를 critic regularizer로만 활용. |
| **UBOC/UD7** (본인 공저) | $\min_j Q_j$를 order statistics로 해석. |
| **vMFER** (IJCAI 2024) | Ensemble gradient 방향 불일치를 transition resampling에 활용. Actor update geometry는 변경하지 않음. |
| **MAGE** (arXiv 2020) | Critic의 action gradient를 actor 학습에 활용하지만 ensemble covariance를 metric으로 사용하지 않음. |
| **UAMBPO** (본인 작성) | Dynamics ensemble의 KL divergence로 transition-level uncertainty 추정. |

### 2.2 Motivation

Actor-critic에서 policy는 $\nabla_a Q$를 통해 학습된다. Q 추정은 state-action space 전체에서 균일하게 신뢰할 수 없다 — in-distribution 영역에서는 정확하지만, data coverage가 낮거나 없는 OOD 영역에서는 extrapolation error가 크다.

기존 연구들은 value target 수준에서 이 문제를 다뤘다 — actor가 최대화하는 scalar를 보수적으로 만들지만, action space에서 uncertainty-dependent anisotropic metric을 actor update에 사용하지는 않는다.

| 구분 | 측정 대상 | 기존 활용 |
|------|-----------|-----------|
| Zeroth-order uncertainty (본 논문에서 정의) | $\text{Var}(Q_j(s,a))$ | Value target 보정 ($\min_j Q_j$, LCB) |
| **First-order uncertainty** (본 논문에서 정의) | $\text{Cov}(\nabla_a Q_j(s,a))$ | **Actor update geometry (본 연구)** |

---

## 3. Theoretical Framework

### 3.1 Definitions

**이론 범위:** Deterministic policy $\pi_\theta: \mathcal{S} \to \mathcal{A}$.

**Action normalization:** Action을 $[-1,1]^d$로 정규화. Per-dimension physical unit 차이 제거.

**Ensemble mean gradient와 sample covariance:**
$$\mu(s,a) = \frac{1}{N}\sum_{j=1}^N \nabla_a Q_j(s,a), \qquad \hat\Sigma(s,a) = \frac{1}{N-1}\sum_{j=1}^N (g_j - \mu)(g_j-\mu)^\top$$

**Scale-aware metric:**
$$q(s) = \frac{\text{tr}(\hat\Sigma(s))}{d}, \quad \bar{q}_t = \text{EMA}[q(s)], \quad q_\text{safe}(s) = q(s) + \epsilon_q \bar{q}_t$$
$$M(s) = \hat\Sigma(s) + \lambda_\text{rel} q_\text{safe}(s) I, \quad r(s)^2 = \eta^2 q_\text{safe}(s), \quad T(s) = \mu(s)^\top M(s)^{-1}\mu(s)$$

**Scale invariance:** Algebra 수준에서 reward $\to c\cdot$reward이면 $\bar{q}_t \to c^2\bar{q}_t$, $M \to c^2 M$, $T \to T$. End-to-end training에서는 근사적:
> The actor update is scale invariant conditional on an equivariantly scaled critic ensemble; end-to-end invariance is evaluated empirically.

**Validity — Near-collapse detection (practical safeguard):**

Near-collapse abstention은 robust optimization에서 도출되지 않은 **additional practical safeguard**이며, theorem-derived confidence gate와 구분된다.

EMA는 validity check 이전의 값($\bar{q}_{t-1}$)을 사용하고, 이후 업데이트한다. 최소 EMA steps 이후 validity 활성화:

```python
ema_steps += 1
if ema_steps < min_ema_steps:
    valid_mask = torch.zeros_like(q, dtype=torch.bool)   # warm-up: all invalid
else:
    valid_mask = (q > tau_collapse * q_bar_prev)
q_bar = ema_update(q.mean())   # update AFTER validity check, q_bar_prev ← q_bar
```

$q_\text{safe}$는 $M$ 계산에만 사용하며 validity 판단에 쓰지 않는다. $\tau_\text{collapse} \in \{0.01, 0.05, 0.1\}$ 검증. `min_ema_steps` 권장 1000.

> We abstain in the degenerate zero-covariance regime because the anisotropic metric is unidentified, not because agreement certifies uncertainty. $q \approx 0$은 "critics가 잘 합의"와 "critics가 collapse하여 같이 틀림" 두 경우를 구별하지 못한다.

**역할 분리:**
- Value target: $\bar{Q} = \min_j Q_j$ (zeroth-order pessimism)
- Actor direction center: $\mu$ (uncertainty set의 중심)
- Actor geometry: $M$ (scale-aware directional uncertainty metric)

### 3.2 Assumptions

**Assumption A1 (Calibrated high-probability containment):**

*Pointwise (Theorem 2에 사용, 고정 $s$에 대해):*
$$\Pr\left(g^*(s) \in \tilde{\mathcal{U}}(s) \;\middle|\; \mathcal{D}\right) \geq 1-\alpha \quad \text{for fixed } s$$

*Marginal (synthetic empirical coverage가 실제로 측정하는 것):*
$$\Pr_{s \sim \nu, \xi}\left(g^*(s) \in \tilde{\mathcal{U}}(s) \;\middle|\; \mathcal{D}\right) \geq 1-\alpha$$

Pointwise A1 검증은 고정된 $(s,a)$마다 여러 critic ensembles를 재학습해야 한다. 일반적인 synthetic coverage는 marginal coverage이며, pointwise A1과 구분된다.

여기서 $\tilde{\mathcal{U}}(s) = \left\{g : N_\text{eff}(g-\mu)^\top M^{-1}(g-\mu) \leq \beta^2\right\}$, $g^*(s) = \nabla_a Q^{\pi_\text{old}}(s,a)|_{a=\pi_\text{old}(s)}$.

**Motivating model (A2, 직접 사용 안 함):**
- A2a: $\Pr(g^* \in \mathcal{U}_\text{conf} \mid \mathcal{D}) \geq 1-\alpha$
- A2b: $\Sigma_\text{conf} \preceq M/N_\text{eff}$ → $\mathcal{U}_\text{conf} \subseteq \tilde{\mathcal{U}}$

A2b 단독으로는 A1이 따라오지 않는다. 메인 알고리즘은 $N_\text{eff}=1$을 사용한다.

### 3.3 Theorem 1: Robust Local Linearized Action Improvement

**문제:**
$$\max_{\delta^\top M\delta \leq r(s)^2} \min_{g \in \tilde{\mathcal{U}}} g^\top\delta$$

**해:**
$$
\delta^*_\text{rob}(s) =
\begin{cases}
\sqrt{\dfrac{r(s)^2}{T(s)}}\,M(s)^{-1}\mu(s),
& T(s)>0 \text{ and } N_\text{eff}T(s)>\beta^2,\\[6pt]
0, & T(s)=0 \text{ or } N_\text{eff}T(s)\leq\beta^2.
\end{cases}
$$

동치인 compact notation은:

$$\delta^*_\text{rob}(s) = \underbrace{\mathbf{1}[T(s)>0,\;N_\text{eff} T(s) > \beta^2]}_{\text{whether}} \cdot \underbrace{\sqrt{r(s)^2/T(s)}}_{\text{magnitude}} \cdot \underbrace{M(s)^{-1}\mu(s)}_{\text{direction}}$$

동일 $M$을 uncertainty set과 trust region 양쪽에 사용하므로 $\beta$는 gating에만 영향을 준다. Local linearized improvement (1차 근사)이다.

### 3.4 Corollary 1: Matched-Budget Dominance over Feasible Action Updates

동일한 trust budget $\delta^\top M\delta \leq r(s)^2$ 안의 임의의 feasible $\delta$에 대해:
$$\min_{g \in \tilde{\mathcal{U}}} g^\top\delta^*_\text{rob} \geq \min_{g \in \tilde{\mathcal{U}}} g^\top\delta$$

Strict dominance: $N_\text{eff}T > \beta^2$이고 comparator $\neq \delta^*_\text{rob}$일 때.

**직접 검증:** Synthetic에서만 가능 — calibrated $\beta$, 동일 acceptance set, 동일 $M$-budget, $\delta^*_\text{rob}$ vs. $\delta^*_\text{iso,M}$ 비교.

**이론 comparator ($M$-budget matched):**
$$\delta^*_\text{iso,M} = c\mu, \quad c = \frac{r(s)}{\sqrt{\mu^\top M\mu}}$$

**실험 comparator (theory-aligned control, offline):**
Offline에서 $M$-budget matched isotropic은 "theory-aligned control"이라 부른다. Corollary 1의 직접 실증이 아님을 명시한다. Full method와 동일한 `valid_mask`와 percentile gate를 사용해야 방향만 비교된다.

이 결과는 "value-only pessimism보다 우월"을 보이지 않는다.

### 3.5 Theorem 2: Probabilistic Local Q-Improvement Bound

$Q^{\pi_\text{old}}$가 $L$-smooth할 때, $N_\text{eff} T > \beta^2$인 state에서, A1 (pointwise) 하에:

$$\Pr\!\left[\Delta Q \geq r(s)\!\left(\!\sqrt{T} - \frac{\beta}{\sqrt{N_\text{eff}}}\!\right) - \frac{Lr^2}{2T}\mu^\top M^{-2}\mu \;\middle|\; \mathcal{D}\right] \geq 1-\alpha$$

**양수 조건 (theoretical motivation only, 알고리즘에 직접 사용 불가):**
$$0 < \eta < \frac{2TA}{L\sqrt{q_\text{safe}}\cdot\mu^\top M^{-2}\mu}, \quad A = \sqrt{T} - \frac{\beta}{\sqrt{N_\text{eff}}} > 0$$

State-wise 보장. Batch 전체에는 union bound 필요.

### 3.6 Proposition 1: Target-Action Projection

$$a_\text{target}(s) = \Pi_\mathcal{A}(\pi_{\theta_\text{old}}(s) + \delta^*_\text{rob}(s)), \quad d_\text{proj}(s) = a_\text{target}(s) - \pi_{\theta_\text{old}}(s)$$
$$\mathcal{L}_\text{actor} = -\mathbb{E}_s[\pi_\theta(s)^\top \text{sg}(d_\text{proj}(s))]$$

**Proposition 1:** $\theta = \theta_\text{old}$에서 $\mathcal{L}_\text{actor}$의 gradient와 projection objective의 gradient는 clipping 여부와 무관하게 상수배로 정확히 일치한다.

**증명:** $\pi_\theta(s) - a_\text{target}(s)|_{\theta=\theta_\text{old}} = -d_\text{proj}(s)$는 항상 등식. $\square$

### 3.7 Theory–Practice Gap

$$\hat\delta_\text{rel}(s) = \mathbf{1}[T(s) > q_\rho(T_{\text{valid}})] \cdot \sqrt{\frac{r(s)^2}{T(s)}} \cdot M(s)^{-1}\mu(s)$$

$q_\rho(T_\text{valid})$: valid sample만으로 계산한 $\rho$-percentile. Valid sample 없으면 gate = 0.

Practical method에서 $T(s)$는 **relative gradient signal-to-disagreement score**이다. High $T$는 낮은 uncertainty뿐 아니라 큰 $|\mu|$ 때문에 생길 수도 있다.

### 3.8 Ensemble Collapse: Key Failure Mode

Critic gradients가 거의 같으면 $q \approx 0$, $T$가 커져서 practical method가 오히려 확신한다. Ensemble diversity가 이 방법의 핵심 전제다.

### 3.9 Assumptions and Limitations

1. Deterministic policy only.
2. Ensemble agreement ≠ correctness (§3.8).
3. $N_\text{eff}$는 모델링 가정.
4. Percentile gate ≠ confidence gate.
5. Action constraint: clipping active 시 Theorem 1, 2 미적용. Proposition 1은 항상 성립.
6. Parameter-space 간극.
7. Theorem 2는 pointwise 보장.
8. Scale invariance는 조건부.
9. Adaptive coverage 미보장.

---

## 4. Algorithm

### 4.1 Core Update

```python
# Action normalized to [-1,1]^d
a_leaf = pi_theta(s).detach().requires_grad_(True)
grads = torch.stack([
    autograd.grad(Q_j(s, a_leaf).sum(), a_leaf, retain_graph=True)[0]
    for Q_j in critics
], dim=0)                                              # [N, batch, d]

mu = grads.mean(dim=0)                                 # [batch, d]
grads_c = grads - mu.unsqueeze(0)
Sigma_hat = einsum('nbd,nbe->bde', grads_c, grads_c) / (N-1)

q = Sigma_hat.diagonal(dim1=-2, dim2=-1).mean(dim=-1)  # [batch]

# EMA validity: use q_{t-1}, then update
ema_steps += 1
q_bar_prev = q_bar   # value from previous step
if ema_steps < min_ema_steps:
    valid_mask = torch.zeros_like(q, dtype=torch.bool)
else:
    valid_mask = (q > tau_collapse * q_bar_prev)
q_bar = ema_update(q.mean())   # update AFTER validity check

q_safe = q + eps_q * q_bar                            # for M only
eye = torch.eye(d, device=device).unsqueeze(0)
M = Sigma_hat + lambda_rel * q_safe.view(-1,1,1) * eye
r_sq = eta**2 * q_safe
M_num = M + jitter * eye                              # for solve only

M_inv_mu = solve(M_num, mu.unsqueeze(-1)).squeeze(-1)
T = (mu * M_inv_mu).sum(dim=-1)

# --- Theoretical gate (δ*_rob) ---
gate_rob = valid_mask & (N_eff * T > beta**2)
scale = (r_sq / T.clamp(min=1e-8)).sqrt()
delta_rob = gate_rob.float().unsqueeze(-1) * scale.unsqueeze(-1) * M_inv_mu

# --- Practical gate (δ̂_rel) ---
T_valid = T[valid_mask]
if T_valid.numel() > 0:
    threshold = torch.quantile(T_valid, rho)
    gate_rel = valid_mask & (T > threshold)
else:
    gate_rel = torch.zeros_like(valid_mask)
delta_rel = gate_rel.float().unsqueeze(-1) * scale.unsqueeze(-1) * M_inv_mu

# Displacement + action constraint (delta_rel by default)
a_target = (a_leaf.detach() + delta_rel).clamp(-1, 1)
d_proj = a_target - a_leaf.detach()

# Actor loss (Proposition 1)
a_new = pi_theta(s)
actor_loss = -(a_new * d_proj.detach()).sum(dim=-1).mean()

# Logging
log('q_mean', q.mean()); log('q_bar', q_bar)
log('valid_frac', valid_mask.float().mean())
log('gate_frac', gate_rel.float().mean())
log('T_mean_valid', T[valid_mask].mean() if valid_mask.any() else 0.)
log('clipping_rate', ((a_leaf.detach() + delta_rel).abs() > 1).float().mean())
log('effective_rank', compute_effective_rank(Sigma_hat))
log('pairwise_cosine', compute_pairwise_cosine(grads))
lambda_min_M = torch.linalg.eigvalsh(M).min(dim=-1).values
log('jitter_dominance', (jitter / (lambda_min_M + jitter)).mean())
```

### 4.2 TD3+BC + Geometry

$$\mathcal{L}_\text{actor} = -\omega_\text{geom}\,\mathbb{E}_s[\pi_\theta(s)^\top \text{sg}(d_\text{proj}(s))] + \lambda'_\text{BC}\,\mathbb{E}_s[|\pi_\theta(s) - a_\mathcal{D}(s)|^2]$$

여기서 $d_\text{proj}(s) = \Pi_\mathcal{A}(\pi_{\theta_\text{old}}(s) + \hat\delta_\text{rel}(s)) - \pi_{\theta_\text{old}}(s)$. Gate 꺼진 state에서 $d_\text{proj} = 0$이므로 BC만 작동.

**기호 구분:** $\omega_\text{geom}$, $\lambda'_\text{BC}$는 원본 TD3+BC의 coefficient와 구분된다. 원본 TD3+BC는 adaptive Q-value scaling을 포함하며 우리 method와 단위가 달라 직접 이식 불가.

**비교 공정성:** 모든 ablation variant에서 동일한 $\omega_\text{geom}$, $\lambda'_\text{BC}$, actor optimizer, update frequency, critic ensemble, bootstrap masks 유지. 환경마다 별도 $\omega_\text{geom}$ 최적화 금지. 고정 $\omega_\text{geom}$ sweep 후 단일값 고정.

### 4.3 Ablation: Raw vs. Norm-Matched

Variant 1-4는 displacement scale이 다르므로 두 종류의 비교를 명확히 구분한다:

| 비교 유형 | 방법 | 무엇을 비교하나 |
|-----------|------|----------------|
| **Algorithmic** | 동일 $\omega_\text{geom}$ | 전체 효과 (방향 + 크기) |
| **Geometry-controlled** | Sample-wise Euclidean norm 일치 | 방향 효과만 |

Variant 5와 두 isotropic control의 비교 의미는 서로 다르다:

- **Variant 5 vs. 6:** 동일 gate와 동일 sample-wise Euclidean norm을 사용하므로 Euclidean norm-controlled direction 비교다.
- **Variant 5 vs. 7:** 동일 gate와 동일 $M$-budget을 사용하므로 uncertainty-budget-controlled 비교다. 두 update의 Euclidean norm은 일반적으로 같지 않다.

### 4.4 Gating Variants

| Variant | 조건 |
|---------|------|
| No gating | `gate = valid_mask` |
| Hard absolute (theoretical) | `gate = valid_mask & (N_eff * T > beta**2)` |
| Relative filtering (메인) | valid $T$의 $\rho$-quantile 기준 |
| **Theoretical soft gate** | `valid_mask.float() * sigmoid((sqrt(T) - beta) / tau)` |
| **Practical soft gate** | $w(s) = \sigma((\log(T+\epsilon_T) - \log(q_\rho(T_\text{valid})+\epsilon_T))/\tau)$ |
| Random gate (control) | valid 중 무작위 동일 비율 |
| Low-$T$ gate (control) | valid 중 낮은 $T$ |
| Value-uncertainty gate (control) | $\text{Var}(Q_j)$ 기준 |

Practical soft gate에서도 valid sample이 없으면 모든 weight를 0으로 설정한다.

### 4.5 Ensemble Diversity

Critic loss 구조는 변경하지 않는다. Diversity는 sampling recipe로 확보한다.

| Variant | 방법 | 비고 |
|---------|------|------|
| Bootstrap (Main) | Bernoulli mask $m_{ij} \sim \text{Bernoulli}(p)$, 고정 mask | Critic loss 유지 |
| Independent init (Ablation) | Random initialization만 | |
| EDAC diversity reg (Diagnostic) | Gradient diversification loss 추가 | Calibration 재검증 필수 |

**Bootstrap 명세:**
- Mask 생성: transition별 고정 (classical bootstrap; 매 minibatch 재샘플링 아님)
- $p \in \{0.5, 0.8\}$ pilot 비교 후 고정
- Critic별 loss를 유효 sample 수로 정규화 (유효 sample 0개이면 해당 critic update skip)
- Bootstrap mask seed와 training seed 분리
- **TD3+BC-N baseline과 proposed method는 정확히 동일한 bootstrap masks 사용** (causal comparison의 핵심)
- Min-N target이 critics를 다시 강하게 결합한다는 한계 명시

### 4.6 $T$ Score Ablation

| Score | 수식 | 의미 |
|-------|------|------|
| Combined (default) | $T = \mu^\top M^{-1}\mu$ | Signal + inverse uncertainty |
| Inverse uncertainty only | $1/\text{tr}(M)$ | Uncertainty만 |
| Raw signal | $\|\mu\|^2$ | Signal만 |

Gating 효과가 signal 때문인지 uncertainty 때문인지 분리한다.

### 4.7 Hyperparameters

| Parameter | 역할 | Default |
|-----------|------|---------|
| $\lambda_\text{rel}$ | Relative regularization | 0.1 |
| $\epsilon_q$ | EMA floor scale factor | 0.01 |
| `min_ema_steps` | EMA warm-up length | 1000 |
| `ema_decay` | $q$ running average decay | pilot 후 고정 |
| $\tau_\text{collapse}$ | Near-collapse threshold | 0.05 (검증: 0.01, 0.05, 0.1) |
| `jitter` | Numerical solve jitter | 1e-8 |
| $\epsilon_T$ | Log/denominator numerical guard | 1e-8 |
| $\eta$ | Dimensionless step size | tuned |
| $\rho$ | Percentile threshold | 0.5 |
| $\omega_\text{geom}$, $\lambda'_\text{BC}$ | TD3+BC 결합 | $\omega_\text{geom}$ 고정 sweep |
| $\beta$, $N_\text{eff}$ | Theoretical algorithm only | — |

---

## 5. Comparison with Related Work

| 방법 | Uncertainty type | 활용 방식 |
|------|-----------------|-----------|
| CDQ/SAC-N | Zeroth-order (value) | Value target selection |
| EDAC | First-order (gradient) | Critic regularization |
| vMFER | First-order (direction) | Transition resampling |
| **본 연구** | **First-order (directional)** | **Actor update geometry** |

**Contribution:**
> We formulate robust first-order policy improvement under directional critic uncertainty and derive a closed-form action update that jointly determines its direction, magnitude, and whether the update should be taken.

---

## 6. Research Hypotheses

| 가설 | 실험 방법 |
|------|-----------|
| H1a: Ensemble covariance eigenvector가 true-gradient error와 within-state align된다 | Synthetic: subspace $R_k/(k/d)$ (핵심) + within-state rank correlation (보조) |
| H1b: Null-space에서 gradient error가 크다 | Synthetic: $\|P_\text{null}e\|^2$ |
| H2: Relative confidence filtering이 실제 Q-improvement와 상관된다 | Synthetic: gate 통과/미통과 state의 true Q-improvement |
| H3: Hard vs. soft gating의 학습 안정성 | Ablation |
| H4: State-wise normalization의 효과 | Ablation |
| H5: Scale-aware $M$이 reward scale에 강건하다 | Synthetic + offline: reward $\times\{0.1, 1, 10\}$ |

---

## 7. Go/No-Go Criteria

**핵심 Go 조건: Synthetic (H1, H2) + Offline Stage 1.** Online Phase A는 supporting.

| 단계 | 기준 | 통계 |
|------|------|------|
| **H1a (Synthetic)** | Well-specified/mild misspec에서: $R_k/(k/d) > 1$ ($k$ pilot 후 고정) | Bootstrap 95% CI > 1 |
| **A1 coverage (Synthetic)** | Well-specified/mild misspec에서: empirical marginal/adaptive coverage consistent with A1; gate acceptance ≥ 20%; accepted state positive-improvement rate > random gate | Coverage–sharpness curve; shared-bias는 limitation 검증으로 분리 |
| **H2 (Synthetic)** | High-$T$ group의 positive-improvement rate > random gate | Bootstrap 95% CI for difference > 0 |
| **Online Phase A** (supporting) | Full method > Euclidean norm-matched baseline | 3개 환경 중 2개 이상, effect size 보고 |
| **Offline Stage 1** (핵심) | TD3+BC-N + geometry > TD3+BC-N baseline: aggregate paired-seed CI > 0, 3개 중 2개 non-negative, catastrophic degradation 없음, **theory-aligned ($M$-budget) control보다도 개선** | Bootstrap 95% CI, effect size |

**Pilot/Confirmatory 분리:**
- Pilot: 별도 synthetic seeds + 별도 offline dataset으로 $\tau_\text{collapse}$, `min_ema_steps`, $k$ 고정
- Confirmatory: 사용하지 않은 seeds로 최종 평가
- 최종 CI는 confirmatory runs만 사용
- Offline: tuning seeds와 reporting seeds 분리

**H1/H2 결과별 의사결정:**

| H1 | H2 | 판단 |
|----|----|------|
| 성공 | 성공 | Direction + normalization + gating의 full method 진행 |
| 성공 | 실패 | Direction + normalization은 유지하고 gating은 제거하거나 재설계 |
| 실패 | 성공 | Sample-selection 효과일 가능성. Directional uncertainty novelty 재검토 |
| 실패 | 실패 | 핵심 가설 No-Go |

---

## 8. Implementation Notes

### 8.1 Rank Condition

| 환경 | $d$ | 상태 ($N=10$) |
|------|-----|---------------|
| Hopper | 3 | ✅ |
| Walker2d / HalfCheetah | 6 | ✅ |
| Ant | 8 | ⚠️ $M$ invertible |
| Humanoid | 17 | Ledoit-Wolf 권장 |

---

## 9. Synthetic Calibration Protocol

**환경:** Contextual quadratic bandit, $Q^*(s,a) = -\frac{1}{2}(a-a^*(s))^\top H(s)(a-a^*(s))$.

**Action dimension:** $d \in \{4, 8, 16\}$ (낮은 $d$에서 rank correlation 불안정).

**세 가지 critic regime:**
1. **Well-specified** — Go/No-Go 적용
2. **Underparameterized/misspecified** — Go/No-Go 적용
3. **Shared-bias** — limitation 검증으로 분리 (A1 실패 예상)

**데이터 분할:**

1. **Critic-training split:** ensemble critic 학습에만 사용
2. **Calibration split:** Mahalanobis residual의 $(1-\alpha)$ quantile로 $\beta$ 결정
3. **Test split:** 고정된 $\beta$의 marginal coverage와 sharpness 평가
4. **Adaptive-policy test points:** 학습 중 actor가 선택한 action에 동일한 고정 $\beta$를 적용

Calibration split에서:

$$
r_m(s)=\sqrt{N_\text{eff}(g^*(s)-\mu(s))^\top M(s)^{-1}(g^*(s)-\mu(s))}
$$

를 계산하고:

$$
\beta=\operatorname{Quantile}_{1-\alpha}
\left(\{r_m(s)\}_{s\in\mathcal D_\text{cal}}\right)
$$

로 고정한다. Test 또는 adaptive actions를 이용해 $\beta$를 다시 적합하지 않는다.

**측정:**

1. **Alignment (H1a):**
   - **Subspace metric (핵심):** $R_k(s) = |P_\text{top-k}e|^2/|e|^2$; Go 기준: $R_k/(k/d) > 1$ (bootstrap CI). $k$ pilot 후 고정.
   - **Within-state rank correlation (보조):** 각 $s$마다 $(u_k^\top e)^2$ vs. $\lambda_k(\hat\Sigma)$의 rank correlation, 평균
   - **Across-state (보조):** $\text{tr}(\hat\Sigma)$ vs. $|e|^2$ correlation
   - **분리 측정:** In-distribution / moderately OOD / strongly OOD / adaptive actor actions
   - **Corollary 1 직접 검증:** Calibrated $\beta$ + 동일 $M$-budget에서 $\delta^*_\text{rob}$ vs. $\delta^*_\text{iso,M}$ worst-case linear improvement 비교

2. **Null-space error (H1b):** $\|P_\text{null}e\|^2$.

3. **Coverage (A1) — regime 1, 2만, 두 가지 분리:**
   - Marginal: random held-out actions
   - Adaptive: 학습 중 actor가 선택한 actions (후자가 낮으면 핵심 failure mode)
   - Coverage–sharpness curve: $\beta$ vs. (coverage, gate acceptance, positive-improvement rate)
   - Pointwise A1: 소수 고정 $(s,a)$에서 여러 ensemble 재학습으로 별도 diagnostic

4. **$N_\text{eff}$ 비교:** Coverage, ellipsoid sharpness, Mahalanobis residual stability, $\beta$ stability across ensemble sizes.

5. **Gating (H2):** Linear $g^{*\top}\delta$와 actual $Q^*(s,a+\delta)-Q^*(s,a)$ 모두 측정.

6. **Scale invariance (H5):** Reward $\times\{0.1, 1, 10\}$.

7. **Per-dimension rescaling robustness.**

8. **Random rotation control (appendix):** $M_\text{rot} = RMR^\top$.

---

## 10. Experiment Plan

### Phase A: Online Go/No-Go (현재 진행)

Base: TD3+N (N=10), 환경: HalfCheetah-v5 / Hopper-v5 / Walker2d-v5, Seeds: 5.
Go/No-Go: §7 Online Phase A (supporting).

### Phase B: Synthetic Calibration

§9의 protocol.
Go/No-Go: §7 H1a, A1 (regime 1, 2), H2 (핵심 Go 조건).

### Phase C: Offline D4RL

**Staged approach:**

**Step 0 (구현 검증):** TD3+N (N=10) + geometry vs. TD3+N (N=10) baseline. 1개 환경, 2-3 seeds.

**Step 1 (핵심 ablation):** 대표 3개 dataset, 핵심 5개 variant:

| # | Variant | 비교 유형 |
|---|---------|-----------|
| 2 | Mean gradient ($\mu$, isotropic) | Algorithmic |
| 5 | Full method ($\hat\delta_\text{rel}$) | — |
| 6 | Isotropic norm-matched (Euclidean) | Geometry-controlled |
| 7 | Theory-aligned control ($M$-budget) | Geometry-controlled |
| Random gate | Control | Gating 정보성 |

Base: TD3+BC-N (N=10). 3 seeds. Norm-matched variants (6, 7)와 full method (5)의 핵심 comparison.

**Step 2 (full ablation, Step 1 GO 후):** Variants 1-7 + 모든 gating controls. Variants 1-4: raw + norm-matched 둘 다. 5 seeds.

**Step 3 (benchmark, Step 2 GO 후):** Full 9 dataset. 5 seeds.

**Capacity-matched baseline 정의 (TD3+BC-N):**

주 causal comparison에서 TD3+BC-N baseline과 proposed method는 다음을 동일하게 유지한다:
- $N=10$, 동일 bootstrap masks
- 동일 min-N target, critic architecture, update 수, replay batches
- **Actor update만 다름**

Actor aggregation 효과와 geometry 효과를 분리하기 위해 capacity-matched baseline을 다음처럼 구분한다:

- **TD3+BC-N(Q1):** 공식 TD3+BC처럼 첫 critic의 Q objective 사용
- **TD3+BC-N(mean):** ensemble mean Q objective 사용
- **TD3+BC-N(geometry):** ensemble mean gradient를 중심으로 proposed geometry 적용

핵심 causal comparison은 TD3+BC-N(mean)과 TD3+BC-N(geometry)이다. TD3+BC-N(Q1)은 공식 actor objective와의 연결을 확인하는 보조 baseline이다.

외부 기준: TD3+BC (N=2, 원본 objective 그대로, 동일 코드베이스 재실행).

**$T$ score ablation:** Combined $T$ vs. $1/\text{tr}(M)$ vs. $|\mu|^2$ (§4.6).

**Ensemble diversity:** Bootstrap (main, $p$ pilot 결정) / Independent init (ablation) / EDAC reg (diagnostic).

Go/No-Go: §7 Offline Stage 1 (핵심 Go 조건).

### Phase D: 고차원 + Ledoit-Wolf

Ant ($d=8$), Humanoid ($d=17$).

### Phase E: 확장 (여력에 따라)

AntMaze / OGBench. SAC-N/EDAC + proposed actor.

---

## 11. Theoretical Roadmap

**완료:** Theorem 1, Corollary 1, Theorem 2, Proposition 1.

**Theorem 3 (exploratory):**
- B: Finite-horizon cumulative improvement bound.
- C (고위험): Value-only pessimism 대비 tighter suboptimality.

**발전 방향:** Split calibration — out-of-bag gradient error, held-out Bellman disagreement 등을 gradient-error proxy로 사용하면 theory–practice gap 감소 가능. 본 논문의 필수 요소로 만들지 않는다.

**인용 정정:** arXiv:2402.15703 = Zhang, Zhai, Zanette (offline bandit, sequential RL 미적용).

논문 본문 contribution에는 완성된 결과(Theorem 1, Corollary 1, Theorem 2, Proposition 1)만 포함한다.

---

## 12. Target Venue

**1순위:** ICLR / NeurIPS / ICML

**핵심 차별화:**
- EDAC: 같은 $\Sigma$를 critic에 썼지만 actor에는 안 씀
- vMFER: First-order uncertainty를 data-side에 씀, actor geometry에는 안 씀
- 본 연구: 하나의 robust formulation에서 direction + magnitude + gating이 동시에 도출. Theory–practice gap 명확히 구분.
