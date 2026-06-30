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

**Offline 적합성:** Gate ("불확실하면 update 안 함"), $M^{-1}\mu$ ("불확실한 방향 억제"), magnitude scaling이 합쳐지면 actor update geometry 자체가 implicit offline conservatism을 제공한다. 이는 기존 offline RL의 두 축 — value pessimism (CDQ/SAC-N) 또는 explicit behavioral constraint (TD3+BC, IQL) — 과 다른 세 번째 축이다. 이 implicit conservatism이 explicit BC 없이도 작동하는지가 핵심 실증 질문이며 (§10 Phase B, Variant 1–3), base algorithm 선택에 직접 영향을 준다 (§4.2).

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

**역할 명시 (contribution 아님):** 이 dominance는 $\delta^*_\text{rob}$가 해당 max-min 문제의 optimizer라는 사실에서 거의 직접 따라온다 — 별도의 강한 정리라기보다 Theorem 1의 즉각적 귀결이다. 논문에서는 이를 "value-pessimistic methods 대비 우월"이라는 주장이 아니라, **geometry-controlled 실험 비교(§4.3)의 정당화 — 즉 동일 $M$-budget에서 방향만 다른 비교가 sound한 sanity check임을 보장하는 역할**로 사용한다.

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

### 3.6 Target-Action Projection (Details in Appendix)

$$a_\text{target}(s) = \Pi_\mathcal{A}(\pi_{\theta_\text{old}}(s) + \delta^*_\text{rob}(s)), \quad d_\text{proj}(s) = a_\text{target}(s) - \pi_{\theta_\text{old}}(s)$$
$$\mathcal{L}_\text{actor} = -\mathbb{E}_s[\pi_\theta(s)^\top \text{sg}(d_\text{proj}(s))]$$

$\theta = \theta_\text{old}$에서 $\mathcal{L}_\text{actor}$의 gradient와 projection objective의 gradient는 clipping 여부와 무관하게 상수배로 일치한다 (Appendix Proposition A1, 정의에 의해 자명).

### 3.7 Theory–Practice Gap

$$\hat\delta_\text{rel}(s) = \mathbf{1}[T(s) > q_\rho(T_{\text{valid}})] \cdot \sqrt{\frac{r(s)^2}{T(s)}} \cdot M(s)^{-1}\mu(s)$$

$q_\rho(T_\text{valid})$: valid sample만으로 계산한 $\rho$-percentile. Valid sample 없으면 gate = 0.

Practical method에서 $T(s)$는 **relative gradient signal-to-disagreement score**이다. High $T$는 낮은 uncertainty뿐 아니라 큰 $|\mu|$ 때문에 생길 수도 있다.

**Remark 1 (Conditional relation between relative and calibrated gates):**

Practical gate와 theoretical gate는 동일한 score $T(s)$를 사용하며 threshold만 다르다. $q_\rho(T_\text{valid}) \geq \beta^2/N_\text{eff}$이면:

$$\{s : T(s) > q_\rho(T_\text{valid})\} \subseteq \{s : N_\text{eff}T(s) > \beta^2\}$$

**이 Remark가 보장하는 것과 보장하지 않는 것:** 이 관계는 threshold 비교에서 나오는 조건부 진술이며, offline RL에서 $\beta$ 자체를 모르므로 조건이 성립하는지 직접 확인할 수 없다. Remark 1은 percentile gate를 정당화하는 **guarantee가 아니라**, synthetic에서 true $\beta$가 관측 가능할 때 percentile gate가 theoretical gate의 qualitative behavior를 얼마나 보존하는지 측정하는 **diagnostic**으로 사용한다. Offline에서는 이 관계를 가정하지 않는다.

**LOO-β: ensemble self-calibration (theory-practice gap을 줄이는 대안적 시도):**

$\beta$를 알 수 없는 문제에 대한 data-driven 대안으로, leave-one-out residual을 이용한 self-calibration을 고려한다. Critic $j$를 제외한 $N-1$개로 $\mu_{-j}(s)$, $\hat\Sigma_{-j}(s)$, $M_{-j}(s)$를 계산하고:

$$r_j(s) = \sqrt{(g_j(s) - \mu_{-j}(s))^\top M_{-j}(s)^{-1} (g_j(s) - \mu_{-j}(s))}$$

$N$개의 $\{r_j(s)\}$ 또는 여러 state에 걸친 pooled residual의 $(1-\alpha)$ quantile을 $\hat\beta_\text{LOO}$로 사용한다.

**한계 (반드시 명시):** $g_j$는 $g^*$의 independent sample이 아니다 — critics는 같은 dataset, 같은 target, 유사 architecture를 공유하므로 shared bias가 있으면 leave-one-out residual은 작아도 실제 $g^*$와는 멀 수 있다. 즉 $\hat\beta_\text{LOO}$는 **ensemble self-consistency calibration**이지 **true-gradient calibration**이 아니다. 논문에서는 "leave-one-out residual을 internal calibration proxy로 사용하고, synthetic에서 이 proxy가 true gradient-error calibration을 얼마나 추적하는지 평가한다"고 명시한다.

**Rank condition 추가 위험:** LOO는 $N-1$개 샘플로 $\hat\Sigma_{-j}$를 추정하므로 (§8.1) rank deficiency가 main algorithm보다 한 단계 더 심해진다. $d=8$ (Ant) 이상에서는 LOO 적용 전 synthetic에서 $N$에 따른 $\hat\beta_\text{LOO}$ stability를 먼저 확인한다.

**사용 방식:** LOO-β gate는 main algorithm을 대체하지 않고 별도 ablation variant (§4.4)로 추가한다. Synthetic에서 oracle $\beta$ (true $g^*$ 기반) 및 percentile gate와 비교하여, 정렬되면 theory-practice bridge로 채택하고 불안정하면 percentile gate를 그대로 유지한다.

### 3.8 Ensemble Collapse: Key Failure Mode

Critic gradients가 거의 같으면 $q \approx 0$, $T$가 커져서 practical method가 오히려 확신한다. Ensemble diversity가 이 방법의 핵심 전제다.

**현재 mitigation:** EMA 기반 near-collapse detection (§3.1)은 collapse를 **detect**하지만 **prevent**하지 않는다. Min-N target이 critics를 다시 coupling시키므로 bootstrap만으로 충분한 diversity가 유지되는지는 실험적 검증이 필요하다.

**더 심각한 failure mode — Partial collapse (covariance가 0이 아니지만 잘못된 geometry):** $q$가 collapse threshold를 넘지 않아 `valid_mask`를 통과하더라도, $\hat\Sigma$의 eigenstructure가 실제 gradient error 방향과 무관할 수 있다. 이 경우 $q \not\approx 0$이므로 현재 validity check로는 잡히지 않지만, $M^{-1}\mu$는 여전히 잘못된 방향을 가리킬 수 있다. 이는 단순 collapse detection과 별개의 문제이며, H1a (alignment)와 연결해서 다뤄야 한다.

**Synthetic alignment diagnostic (필수 추가):** $e(s) = g^*(s) - \mu(s)$에 대해 $\text{alignment}(M, e)$를 collapse diagnostic과 함께 측정한다 — "covariance가 존재하는가"가 아니라 "covariance eigenvector가 실제 error를 설명하는가"를 직접 본다. H1a의 subspace metric $R_k(s)$ (§9)와 동일 지표를 collapse regime 라벨과 cross-tabulate하여, collapse 여부와 alignment 품질이 독립적으로 발생할 수 있음을 확인한다.

**Offline proxy (g\* 미지):** Offline에서는 true $g^*$가 없으므로 alignment를 직접 측정할 수 없다. 핵심 proxy 하나를 선택한다 — **accepted states vs. rejected states 간 next-step critic target instability 비교** (gate가 의미 있는 alignment를 반영한다면, accepted states에서 target이 더 안정적이어야 함). 여러 proxy를 병렬로 도입하면 diagnostic이 과다해지므로, 이 proxy를 우선 검증하고 결과가 모호할 때만 추가 proxy(OOD distance, ensemble disagreement mismatch)를 고려한다.

**Diagnostic plan (Phase B+):**
1. Pairwise cosine similarity 추이: 학습 진행에 따른 diversity 변화 모니터링
2. Bootstrap vs. independent init 비교: diversity source의 효과 정량화
3. Intentional diversity degradation: $p \to 1$ (bootstrap 비활성화)로 diversity를 줄였을 때 성능 열화 정도 → "diversity가 부족하면 어떻게 되는가"의 failure case
4. 위 결과를 단순 부록이 아니라 **method assumption validation**으로 제시: "본 method는 ensemble gradient가 의미 있는 directional information을 가질 때만 작동한다"는 claim을 diversity ablation으로 직접 검증한다.

### 3.9 Assumptions and Limitations

1. Deterministic policy only.
2. Ensemble agreement ≠ correctness (§3.8).
3. $N_\text{eff}$는 모델링 가정.
4. Percentile gate ≠ confidence gate; Remark 1은 보장이 아닌 조건부 diagnostic (§3.7).
5. Action constraint: clipping active 시 Theorem 1, 2 미적용. Proposition A1은 항상 성립.
6. Parameter-space 간극.
7. Theorem 2는 pointwise 보장.
8. Scale invariance는 조건부.
9. Adaptive coverage 미보장.
10. LOO-β는 ensemble self-consistency calibration이지 true-gradient calibration이 아니다 — critics 간 shared bias에 취약 (§3.7).
11. Partial collapse: $q \not\approx 0$이어도 $\hat\Sigma$의 alignment 품질이 낮을 수 있으며, 현재 validity check는 이를 detect하지 못한다 (§3.8).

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

### 4.2 Base Algorithm: No-BC vs. TD3+BC

**왜 base algorithm 선택이 중요한가:** Gate (불확실하면 update 안 함), $M^{-1}\mu$ (불확실 방향 억제), magnitude scaling은 그 자체로 offline conservatism을 제공할 수 있다. TD3+BC 위에 geometry를 얹으면, 성능 향상이 geometry 때문인지 BC regularization 때문인지 분리하기 어려운 confound가 생긴다. 따라서 **TD3+N (no BC) + geometry를 이론적으로 가장 깔끔한 instantiation으로, TD3+BC-N + geometry를 practical fallback / complementary variant**로 위치시킨다.

**4.2.1 Primary: TD3+N + Geometry (no BC)**

$$\mathcal{L}_\text{actor} = -\mathbb{E}_s[\pi_\theta(s)^\top \text{sg}(d_\text{proj}(s))]$$

BC term 없이, robust geometry가 offline RL의 sole conservatism mechanism이다. Gate가 꺼진 state에서는 $d_\text{proj}=0$이므로 actor gradient가 0이다 (policy가 멈춤, dataset 쪽으로 끌려가지 않음 — 이는 BC와의 질적 차이).

**알려진 위험:** Random initialization에서 policy가 dataset support와 무관할 수 있고, 이 경우 critic gradient 자체가 OOD에서 신뢰하기 어렵다. 초기 단계에 대부분의 state가 gate에서 reject되면 학습이 정체될 수 있다. 두 가지 변형을 함께 실험한다:

- **Pure no-BC:** Warm-up 없이 순수 geometry. 가장 강한 claim이지만 실패 위험 높음.
- **BC warm-up + geometry fine-tune:** 초기 $K$ step은 BC로 pre-train, 이후 BC를 끄고 geometry만으로 학습. "Geometry가 improvement phase의 sole mechanism"이라는 약화된 claim.

**4.2.2 Fallback: TD3+BC-N + Geometry**

$$\mathcal{L}_\text{actor} = -\omega_\text{geom}\,\mathbb{E}_s[\pi_\theta(s)^\top \text{sg}(d_\text{proj}(s))] + \lambda'_\text{BC}\,\mathbb{E}_s[|\pi_\theta(s) - a_\mathcal{D}(s)|^2]$$

여기서 $d_\text{proj}(s) = \Pi_\mathcal{A}(\pi_{\theta_\text{old}}(s) + \hat\delta_\text{rel}(s)) - \pi_{\theta_\text{old}}(s)$. Gate 꺼진 state에서 $d_\text{proj} = 0$이므로 BC만 작동.

**기호 구분:** $\omega_\text{geom}$, $\lambda'_\text{BC}$는 원본 TD3+BC의 coefficient와 구분된다. 원본 TD3+BC는 adaptive Q-value scaling을 포함하며 우리 method와 단위가 달라 직접 이식 불가.

**비교 공정성:** 모든 ablation variant에서 동일한 $\omega_\text{geom}$, $\lambda'_\text{BC}$, actor optimizer, update frequency, critic ensemble, bootstrap masks 유지. 환경마다 별도 $\omega_\text{geom}$ 최적화 금지. 고정 $\omega_\text{geom}$ sweep 후 단일값 고정.

**4.2.3 결과에 따른 역할 분리:** No-BC가 성공하면 (§10 Case A) TD3+BC-N + geometry는 appendix로 내려간다. No-BC가 TD3+BC보다 약하지만 TD3+BC-N + geometry가 TD3+BC-N(mean)을 명확히 이기면 (Case B), "BC = global behavioral constraint, geometry = local directional constraint"로 역할을 분리하고 "BC 없이 해결한다"는 claim은 하지 않는다.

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

| Variant | 조건 | 역할 |
|---------|------|------|
| No gating | `gate = valid_mask` | Baseline |
| Hard absolute (theoretical) | `gate = valid_mask & (N_eff * T > beta**2)` | Synthetic only (true $\beta$ 필요) |
| Relative filtering (메인) | valid $T$의 $\rho$-quantile 기준 | Practical default |
| **LOO-β gate** | `gate = valid_mask & (N_eff * T > beta_loo**2)`, $\hat\beta_\text{LOO}$는 §3.7 | Theory-practice bridge ablation |
| **Theoretical soft gate** | `valid_mask.float() * sigmoid((sqrt(T) - beta) / tau)` | Synthetic only |
| **Practical soft gate** | $w(s) = \sigma((\log(T+\epsilon_T) - \log(q_\rho(T_\text{valid})+\epsilon_T))/\tau)$ | Practical alternative |
| Oracle $\beta$ gate (synthetic only) | True $g^*$ 기반 calibrated $\beta$ | 이론적 상한 — gate information content의 upper bound |
| Random gate (control) | valid 중 무작위 동일 비율 | Gating 정보성 검증 |
| Low-$T$ gate (control) | valid 중 낮은 $T$ | Score 방향성 검증 |
| Value-uncertainty gate (control) | $\text{Var}(Q_j)$ 기준 | First-order vs. zeroth-order 분리 |

Practical soft gate에서도 valid sample이 없으면 모든 weight를 0으로 설정한다.

**Synthetic gate 비교 우선순위:** Oracle $\beta$ gate vs. no gate vs. random gate vs. percentile gate vs. LOO-β gate를 모두 비교하여 (1) gate의 information content가 얼마나 있는지 (oracle vs. random/no-gate), (2) practical gate가 oracle에 얼마나 가까운지 (percentile/LOO-β vs. oracle)를 동시에 검증한다. 이는 H2의 가장 직접적인 검증이다. Oracle gate에서도 gain이 작으면, method가 약속하는 improvement 자체가 작다는 뜻이므로 method 한계의 중요한 진단이 된다.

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

**해석 주의:** $T$는 confidence가 아니다. 정확히는 **signal-strength under uncertainty metric**이다. High $T$는 (1) $\mu$가 크거나 (2) $M$이 작은 두 경우 모두에서 발생하므로, high $T$가 "uncertainty가 낮다"를 의미하지 않는다. 이 분리를 실험에서 명시적으로 하지 않으면, gate가 단순히 "large gradient selection"으로 환원될 위험이 있다 — 이는 method의 핵심 novelty (uncertainty-aware gating)를 약화시키는 가장 직접적인 반박이므로 반드시 분리 검증한다.

| Score | 수식 | 의미 |
|-------|------|------|
| Combined (default) | $T = \mu^\top M^{-1}\mu$ | Signal + inverse uncertainty |
| Inverse uncertainty only | $1/\text{tr}(M)$ | Uncertainty만 |
| Raw signal | $\|\mu\|^2$ | Signal만 |

Gating 효과가 signal 때문인지 uncertainty 때문인지 분리한다. Combined $T$ gate가 raw signal gate와 의미 있게 다른 state를 선택하는지 (state overlap rate), 그리고 두 gate의 positive-improvement rate 차이를 synthetic과 offline 양쪽에서 측정한다.

### 4.7 Hyperparameters

**핵심 claim (정정):** "Effective tuning은 2개"라는 강한 주장 대신, 다음과 같이 역할을 분리하여 제시한다 — *"The method introduces two geometry-specific knobs, $\eta$ and $\rho$, on top of the base offline actor-regularization tradeoff."* No-BC variant (§4.2.1)에서는 $\omega_\text{geom}$, $\lambda'_\text{BC}$가 아예 없으므로 이 claim이 가장 깨끗하게 성립한다. TD3+BC-N + geometry (fallback)에서는 $\omega_\text{geom}$, $\lambda'_\text{BC}$가 base offline tradeoff로서 별도로 영향을 미친다는 점을 인정한다.

**Geometry-specific tuning (no-BC variant에서 핵심 2개):**

| Parameter | 역할 | Default | 비고 |
|-----------|------|---------|------|
| $\eta$ | Dimensionless step size | tuned | 환경별 sweep 필요 |
| $\rho$ | Percentile threshold | 0.5 | 0.3–0.7 sweep |

**Base offline actor-regularization tradeoff (TD3+BC-N + geometry variant에서만 추가):**

| Parameter | 역할 | Default | 비고 |
|-----------|------|---------|------|
| $\omega_\text{geom}$, $\lambda'_\text{BC}$ | Geometry-BC 결합 weight | 고정 sweep | TD3+BC와 독립적으로 method performance를 좌우할 수 있음을 인정. No-BC에서는 해당 없음 |

**Fixed after pilot (환경 불문 고정 가능 여부를 pilot에서 검증):**

| Parameter | 역할 | Default | 비고 |
|-----------|------|---------|------|
| $\lambda_\text{rel}$ | Relative regularization | 0.1 | Pilot에서 {0.05, 0.1, 0.2} 비교 후 고정 |
| `ema_decay` | $q$ running average decay | pilot 후 고정 | |
| $\tau_\text{collapse}$ | Near-collapse threshold | 0.05 | {0.01, 0.05, 0.1} 검증 후 고정 |

**Numerical constants (tuning 불필요):**

| Parameter | 역할 | Default |
|-----------|------|---------|
| $\epsilon_q$ | EMA floor scale factor | 0.01 |
| `min_ema_steps` | EMA warm-up length | 1000 |
| `jitter` | Numerical solve jitter | 1e-8 |
| $\epsilon_T$ | Log/denominator guard | 1e-8 |

**Theoretical algorithm / synthetic only:**

| Parameter | 역할 |
|-----------|------|
| $\beta$, $N_\text{eff}$ | Synthetic 검증, LOO-β ablation에만 사용 |
| $\alpha$ (LOO-β confidence level) | LOO-β gate ablation에서 $\rho$를 대체 |

**Sensitivity analysis 계획:** $\eta$, $\rho$, $\lambda_\text{rel}$에 대한 sensitivity를 offline 대표 3개 환경에서 측정한다. No-BC variant와 TD3+BC-N + geometry variant 양쪽에서 측정하여, $\omega_\text{geom}$/$\lambda'_\text{BC}$가 실제로 결과를 좌우하는 정도를 정량적으로 보고한다 (claim을 약화시키지 않고 정직하게 제시).

---

## 5. Comparison with Related Work

| 방법 | Uncertainty type | 활용 방식 |
|------|-----------------|-----------|
| CDQ/SAC-N | Zeroth-order (value) | Value target selection |
| EDAC | First-order (gradient) | Critic regularization |
| vMFER | First-order (direction) | Transition resampling |
| **본 연구** | **First-order (directional)** | **Actor update geometry** |

**EDAC와의 차별화 (mechanism-level, 단순 "사용 위치" 차이 이상):**

EDAC는 critic이 학습되는 방식 자체를 바꾼다 — gradient diversification loss를 critic objective에 추가하여, 적은 critic 수로도 pessimistic value estimate가 유용하도록 ensemble을 명시적으로 다양화시킨다. 즉 EDAC의 $\Sigma$는 critic training을 위한 regularizer다.

본 연구는 critic objective를 (diversity 확보를 위한 sampling recipe 외에는) 그대로 두고, 학습된 critic들로부터 관측되는 gradient covariance를 actor-side robust local optimization 문제의 metric으로 사용한다. EDAC가 "ensemble을 다양화시켜 pessimism을 돕는다"면, 본 연구는 "관측된 covariance를 이용해 action displacement를 precondition하고 gate한다"이다.

> EDAC modifies how critics are trained so that pessimistic value estimates become useful. Our method leaves the critic objective largely unchanged and uses the induced gradient covariance to solve a robust local actor improvement problem.

이 구분이 중요한 이유: "EDAC가 이미 action-gradient diversity를 쓰는데 같은 신호를 재사용하는 것 아닌가"라는 reviewer 질문에 대해, 신호의 출처가 아니라 **신호가 풀고 있는 문제 자체가 다르다** (critic training objective vs. actor-side robust optimization problem)는 것으로 답한다.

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

**핵심 Go 조건: Synthetic (H1, H2) + Offline Stage 1 (Internal Go).** Online Phase C는 supporting이며 Go/No-Go 판정에 영향 없음. ICLR 제출 여부는 별도의 **ICLR-ready Go** 기준으로 판단한다 (아래).

| 단계 | 기준 | 통계 |
|------|------|------|
| **H1a (Synthetic)** | Well-specified/mild misspec에서: $R_k/(k/d) > 1$ ($k$ pilot 후 고정) | Bootstrap 95% CI > 1 |
| **A1 coverage (Synthetic)** | Well-specified/mild misspec에서: empirical marginal/adaptive coverage consistent with A1; gate acceptance ≥ 20%; accepted state positive-improvement rate > random gate | Coverage–sharpness curve; shared-bias는 limitation 검증으로 분리 |
| **Remark 1 diagnostic (Synthetic)** | $\rho \in [0.3, 0.7]$ 범위에서 percentile gate가 oracle $\beta$ gate와 얼마나 정렬되는지 측정 (보장 아닌 diagnostic, §3.7) | Empirical subset rate, oracle 대비 overlap |
| **LOO-β diagnostic (Synthetic)** | $\hat\beta_\text{LOO}$가 oracle $\beta$를 얼마나 추적하는지 | Correlation, bias 측정. 불안정하면 percentile gate를 main으로 유지 |
| **H2 (Synthetic)** | High-$T$ group의 positive-improvement rate > random gate; oracle $\beta$ gate가 random/no-gate 대비 의미 있는 gain을 가짐 (method 자체의 상한 확인) | Bootstrap 95% CI for difference > 0 |
| **T score 분리 (Synthetic + Offline)** | Combined $T$ gate가 raw signal ($\|\mu\|^2$) gate와 다른 state를 선택하고, positive-improvement rate가 더 높음 | State overlap rate, CI for difference |
| **Online Phase C** (supporting) | Full method > Euclidean norm-matched baseline | 3개 환경 중 2개 이상, effect size 보고. **Online 결과 단독으로 논문 accept/reject 결정 안 함** |

**Offline Stage 1 (Internal Go — 연구 지속 여부):**

| Variant 비교 | 기준 | 통계 |
|---|------|------|
| No-BC geometry vs. No-BC mean | Geometry의 pure effect 존재 (양의 방향이거나 최소 catastrophic 아님) | Aggregate paired-seed CI |
| No-BC geometry vs. No-BC isotropic norm-matched | 방향 효과 분리: 최소 동등 이상 | Aggregate paired-seed CI |
| TD3+BC-N + geometry vs. TD3+BC-N (mean) baseline | aggregate paired-seed CI > 0, 3개 중 2개 non-negative, catastrophic degradation 없음, theory-aligned ($M$-budget) control보다도 개선 | Bootstrap 95% CI, effect size |

**ICLR-ready Go (제출 여부 — Internal Go보다 높은 기준):**

| 기준 | 세부 |
|------|------|
| D4RL 범위 | 6개 이상 dataset에서 improvement |
| Dataset type 일관성 | medium / medium-replay / medium-expert 중 최소 2개 type에서 일관성 |
| Baseline 대비 | TD3+BC-N(mean) (또는 No-BC variant 성공 시 No-BC mean) 대비 statistically meaningful gain |
| Geometry-controlled 비교 | Norm-matched isotropic control 대비 명확한 gain (방향 효과 입증) |
| Gating 정보성 | Random gate / low-$T$ gate보다 명확히 우월 |
| Signal vs. uncertainty 분리 | Combined $T$가 raw signal-only gate보다 명확히 우월 |
| Synthetic 뒷받침 | H1a, H2가 well-specified/mild misspec에서 강하게 성립 |
| 정직한 한계 제시 | Collapse failure case, partial collapse (alignment) diagnostic, runtime overhead를 모두 figure로 포함 |

이 중 하나라도 명확히 약하면 (특히 norm-matched control 대비 gain, gating 정보성, T score 분리) "elegant theory, limited empirical gain"으로 평가될 위험이 크다. Internal Go는 연구를 계속할 근거로 충분하지만, ICLR 제출 결정은 위 기준을 별도로 통과해야 한다.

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
   - **Corollary 1 직접 검증 (sanity check 목적, §3.4):** Calibrated $\beta$ + 동일 $M$-budget에서 $\delta^*_\text{rob}$ vs. $\delta^*_\text{iso,M}$ worst-case linear improvement 비교
   - **Collapse × alignment cross-tabulation (§3.8 partial collapse):** $q$ (collapse 여부)와 $R_k(s)$ (alignment 품질)를 독립적으로 측정하여, $q \not\approx 0$이지만 alignment가 낮은 partial collapse states가 존재하는지 확인

2. **Null-space error (H1b):** $\|P_\text{null}e\|^2$.

3. **Coverage (A1) — regime 1, 2만, 두 가지 분리:**
   - Marginal: random held-out actions
   - Adaptive: 학습 중 actor가 선택한 actions (후자가 낮으면 핵심 failure mode)
   - Coverage–sharpness curve: $\beta$ vs. (coverage, gate acceptance, positive-improvement rate)
   - Pointwise A1: 소수 고정 $(s,a)$에서 여러 ensemble 재학습으로 별도 diagnostic

4. **$N_\text{eff}$ 비교:** Coverage, ellipsoid sharpness, Mahalanobis residual stability, $\beta$ stability across ensemble sizes.

5. **Gating (H2):** Linear $g^{*\top}\delta$와 actual $Q^*(s,a+\delta)-Q^*(s,a)$ 모두 측정. Oracle $\beta$ gate / no gate / random gate / percentile gate / LOO-β gate 전부 비교 (§4.4) — gate information content와 practical gate의 oracle 근접도를 동시에 확인.

6. **LOO-β calibration 검증 (§3.7):** $\hat\beta_\text{LOO}$ vs. oracle $\beta$ (true $g^*$ 기반) correlation과 bias. $N$에 따른 $\hat\beta_\text{LOO}$ stability (특히 $d$가 큰 regime에서 rank deficiency 영향).

7. **T score 분리 (§4.6):** Combined $T = \mu^\top M^{-1}\mu$ vs. $1/\text{tr}(M)$ vs. $\|\mu\|^2$의 state selection overlap과 positive-improvement rate 비교.

8. **Scale invariance (H5):** Reward $\times\{0.1, 1, 10\}$.

9. **Per-dimension rescaling robustness.**

10. **Random rotation control (appendix):** $M_\text{rot} = RMR^\top$.

---

## 10. Experiment Plan

**Main contribution은 offline RL에서의 directional actor geometry이다.** Online은 core mechanism validation으로, offline 결과와 함께 supporting evidence를 제공한다. 이유: (1) offline에서 critic uncertainty의 anisotropy가 구조적이고 persistent (dataset coverage에 의해 결정), (2) gating의 practical value가 offline에서 훨씬 큼 (새 데이터로 교정 불가), (3) reviewer interest와 impact.

**결과별 논문 story (Phase B Step -1 결과에 따라 결정):**

| Case | 조건 | Main algorithm | Narrative |
|------|------|----------------|-----------|
| **A** | No-BC geometry ≳ TD3+BC-N(mean) | TD3+N + geometry (no BC) | "기존 offline RL은 explicit BC 또는 value pessimism으로 conservatism을 만들었다. 본 연구는 actor update geometry 자체가 offline conservatism을 제공할 수 있음을 보인다." TD3+BC-N + geometry는 appendix. |
| **B** | No-BC geometry < TD3+BC-N(mean)이지만 TD3+BC-N+geometry > TD3+BC-N(mean) | TD3+BC-N + geometry | "Geometry alone does not replace behavioral regularization, but provides a complementary local directional constraint on top of global BC regularization." BC=global, geometry=local 역할 분리. "BC 없이 해결한다"는 claim 금지. |
| **C** | No-BC geometry, TD3+BC-N+geometry 모두 marginal gain만 | (재검토 필요) | "Interesting preconditioner, limited empirical gain"으로 평가될 위험. ICLR 어려움. Synthetic 결과가 강하면 theory-focused venue (workshop, 또는 synthetic-heavy 재구성) 고려. |

이 분기를 미리 설계해두면 Step -1 결과가 나오는 즉시 이후 실험 우선순위와 논문 구조를 바로 결정할 수 있다.

### Phase A: Synthetic Calibration (핵심 Go/No-Go)

§9의 protocol.
Go/No-Go: §7 H1a, A1 (regime 1, 2), H2 (핵심 Go 조건).
**추가:** Remark 1 diagnostic — percentile gate가 oracle $\beta$ gate와 얼마나 정렬되는지 $\rho$ 범위에 걸쳐 측정 (보장이 아닌 진단, §3.7). LOO-β diagnostic — $\hat\beta_\text{LOO}$가 oracle $\beta$를 얼마나 추적하는지, $N$에 따른 stability 포함.

### Phase B: Offline D4RL (Main)

**Step -1 (최우선, base algorithm 결정 실험):** 본격 ablation 전에 base algorithm 선택 (no-BC vs. TD3+BC)을 결정하는 pilot. 대표 1–2개 dataset, 2–3 seeds, 4개 variant:

| # | Variant | 역할 |
|---|---------|------|
| 1 | TD3+N no-BC, mean ($\mu$, isotropic) | No-BC 하한, geometry 없는 baseline |
| 2 | TD3+N no-BC, geometry ($\hat\delta_\text{rel}$) | Core claim: geometry alone이 offline conservatism 제공하는지 |
| 3 | TD3+N no-BC, isotropic norm-matched | 방향 효과 분리 (geometry의 gain이 direction 때문인지 magnitude/gate 때문인지) |
| 4 | TD3+BC-N, mean | Strong offline baseline (기존 SOTA류) |

**결과 해석과 분기 (§10 결과별 논문 story 참조):**
- **Case A:** Variant 2 ≈ 또는 > Variant 4, 그리고 Variant 2 > Variant 3 → No-BC geometry가 BC를 대체. Main algorithm = TD3+N + geometry (no BC). TD3+BC-N + geometry는 appendix.
- **Case B:** Variant 2 < Variant 4이지만 Variant 2 > Variant 1, 3 → Geometry는 단독으로 BC를 대체 못하지만 효과는 있음. Main algorithm = TD3+BC-N + geometry (fallback), "BC=global, geometry=local directional" 역할 분리 narrative 채택.
- **Case C:** Variant 2 ≈ Variant 1 ≈ Variant 3 → Geometry 자체의 offline 기여가 약함. TD3+BC-N + geometry로 진행하되 gain이 marginal하면 ICLR 위험.

Variant 2 ≈ 1이면 (no-BC mean과 geometry가 비슷) §4.2.1의 policy initialization 위험이 현실화된 것일 수 있음 — 이 경우 BC warm-up + geometry fine-tune 변형을 추가로 테스트.

**Step 0 (구현 검증):** Step -1에서 결정된 base algorithm + geometry vs. 동일 base mean baseline. 1개 환경, 2-3 seeds. (Step -1과 일부 중복되므로, Step -1 결과를 그대로 Step 0로 carry-over 가능)

**Step 1 (핵심 ablation):** 대표 3개 dataset, 핵심 5개 variant 이상 (base algorithm은 Step -1 결과에 따라 no-BC 또는 TD3+BC):

| # | Variant | 비교 유형 |
|---|---------|-----------|
| 2 | Mean gradient ($\mu$, isotropic) | Algorithmic |
| 5 | Full method ($\hat\delta_\text{rel}$) | — |
| 6 | Isotropic norm-matched (Euclidean) | Geometry-controlled |
| 7 | Theory-aligned control ($M$-budget) | Geometry-controlled |
| Random gate | Control | Gating 정보성 |
| LOO-β gate | Theory-practice bridge | §3.7, §4.4 |

3 seeds. Norm-matched variants (6, 7)와 full method (5)의 핵심 comparison.

**Step 2 (full ablation, Step 1 GO 후):** Variants 1-7 + 모든 gating controls (LOO-β, oracle 제외 — oracle은 synthetic only). Variants 1-4: raw + norm-matched 둘 다. 5 seeds.

**Step 3 (benchmark, Step 2 GO 후):** Full 9 dataset. 5 seeds.

**Capacity-matched baseline 정의 (no-BC variant 성공 시):**

- **TD3+N(mean):** ensemble mean Q objective, no BC
- **TD3+N(geometry):** ensemble mean gradient를 중심으로 proposed geometry 적용, no BC

**Capacity-matched baseline 정의 (TD3+BC-N fallback 시):**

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

**$T$ score ablation:** Combined $T$ vs. $1/\text{tr}(M)$ vs. $|\mu|^2$ (§4.6). State overlap rate와 positive-improvement rate 차이 측정.

**Ensemble diversity:** Bootstrap (main, $p$ pilot 결정) / Independent init (ablation) / EDAC reg (diagnostic).

**Partial collapse / alignment proxy (§3.8):** Accepted vs. rejected states 간 next-step critic target instability 비교를 Step 1부터 함께 측정.

Go/No-Go: §7 Offline Stage 1 (Internal Go) 및 ICLR-ready Go.

### Phase B+ : 필수 추가 실험 (Step 2 이후 병행)

| 실험 | 내용 | 목적 |
|------|------|------|
| **Sensitivity analysis** | $\eta$, $\rho$, $\lambda_\text{rel}$ 각각 3-5개 값, 대표 3개 환경 (no-BC와 TD3+BC-N+geometry 양쪽에서, §4.7) | "Geometry-specific tuning은 2개" claim 뒷받침 + $\omega_\text{geom}$/$\lambda'_\text{BC}$ 영향 정직하게 보고 |
| **Runtime overhead** | Wall-clock 비교: mean baseline vs. geometry variant (base algorithm은 Step -1 결과에 따름). Gradient covariance 계산 비용 분리 측정 | Reviewer 필수 질문 대비 |
| **Visualization** | 2D toy example에서 $\hat\Sigma$ eigenvector, $M^{-1}\mu$ 방향, isotropic $\mu$ 방향, true gradient error 방향을 한 figure에 표시 | 핵심 mechanism 직관적 설명 |
| **Failure case analysis** | Gate가 잘못 작동한 states 시각화: (1) collapse로 인한 false confidence, (2) partial collapse (정상 covariance, 낮은 alignment), (3) 높은 $T$인데 실제 improvement 없는 경우 | Limitation의 실증적 뒷받침 |
| **Diversity collapse diagnostic** | Pairwise cosine similarity 추이, bootstrap vs. independent init에서 diversity 비교, diversity 부족 시 성능 열화 정도 | §3.8 ensemble collapse 위험 정량화 |

### Phase C: Online (Supporting)

Base: TD3+N (N=10), 환경: HalfCheetah-v5 / Hopper-v5 / Walker2d-v5, Seeds: 5.
Go/No-Go: §7 Online Phase C (supporting). Online 결과는 논문의 accept/reject을 결정하지 않는다.

**논문에서의 위치:** "Core mechanism이 online에서도 작동함을 확인" — main body 1 paragraph + appendix에 full curves.

### Phase D: 고차원 + Ledoit-Wolf

Ant ($d=8$), Humanoid ($d=17$).

### Phase E: 확장 (여력에 따라)

AntMaze / OGBench. SAC-N/EDAC + proposed actor.

---

## 11. Theoretical Roadmap

**본문:** Theorem 1, Corollary 1, Theorem 2, Remark 1.
**Appendix:** Proposition A1 (target-action projection equivalence, trivial).

**본문 theorem density 설계:** Theorem 2개 + Corollary 1개 + Remark 1개. Corollary 1은 Theorem 1 직후에 배치하여 독립 정리로 세지 않는다. Proposition A1은 증명이 자명하므로 appendix가 적절하다.

**Contribution hierarchy (논문 writing 시):**

| 순위 | Contribution | 비고 |
|------|-------------|------|
| 1 (핵심) | Robust first-order policy improvement formulation under directional critic uncertainty | 기존에 없던 문제 정의 |
| 2 | Closed-form optimal update: direction + magnitude + gate 동시 도출 (Theorem 1) | 핵심 기술적 결과 |
| 3 | Theory-practice gap의 명시적 분리와 practical relaxation | Reviewer 방어력 |
| 4 | Offline RL algorithm (TD3+BC-N + geometry) | 실험적 instantiation |

**Theorem 3 (exploratory):**
- B: Finite-horizon cumulative improvement bound.
- C (고위험): Value-only pessimism 대비 tighter suboptimality.

**발전 방향:** Split calibration — out-of-bag gradient error, held-out Bellman disagreement 등을 gradient-error proxy로 사용하면 theory–practice gap 감소 가능. 본 논문의 필수 요소로 만들지 않는다.

**인용 정정:** arXiv:2402.15703 = Zhang, Zhai, Zanette (offline bandit, sequential RL 미적용).

**Riemannian geometry analogy에 대한 주의:**

$M(s)$가 state마다 다른 PD matrix이므로 형식적으로 state-dependent metric처럼 보이지만, 현재 formulation은 pointwise local linearization이다. 같은 state에서 서로 다른 action point에서의 metric consistency가 보장되지 않으므로 엄밀한 Riemannian metric이 아니다. Natural gradient와의 analogy를 Related Work에서 가볍게 언급하는 것은 가능하지만, main framing으로 사용하면 differential geometry를 아는 reviewer에게 공격당한다. 현재의 "robust optimization" framing이 더 정확하고 방어 가능하다.

---

## 12. Target Venue

**1순위:** ICLR / NeurIPS / ICML

**논문 구조 전략 (base algorithm은 Phase B Step -1 결과에 따라 결정, §10 Case A/B/C):**
- Abstract/Intro: Robust formulation → closed-form → theory-practice gap 분리 → offline RL instantiation (no-BC 성공 시 "explicit BC 없이" framing, 실패 시 "complementary to BC" framing)
- Main body: Theorem 1, Corollary 1 (sanity-check role), Theorem 2 + Remark 1 (conditional relation, diagnostic role) — 4개. Proposition A1은 appendix.
- Experiments: Synthetic → Offline D4RL (main) → Online (supporting, 본문 1 paragraph + appendix)
- 본문 theorems를 2+1 (Corollary)로 유지하여 "theory 과다" 인상 방지

**핵심 차별화 (§5 mechanism-level 버전 사용):**
- EDAC: critic training 자체를 바꿔 pessimism을 돕는 regularizer. 본 연구는 critic objective를 그대로 두고 actor-side robust optimization 문제를 푼다.
- vMFER: First-order uncertainty를 data-side (transition resampling)에 씀, actor geometry에는 안 씀.
- 본 연구: 하나의 robust formulation에서 direction + magnitude + gating이 동시에 도출. Theory–practice gap을 보장이 아닌 진단으로 명확히 구분.

**ICLR 예상 공격과 방어 (v3, 약화된 claim 반영):**

| 예상 공격 | 방어 |
|-----------|------|
| "Theory는 장식, practical algorithm이 다르다" | Remark 1을 처음부터 diagnostic으로 제시 (guarantee 주장 안 함) + LOO-β를 data-driven 대안으로 병행 제시 + synthetic에서 두 방식 모두 oracle 대비 검증 |
| "그 Remark는 tautological 아닌가" | Remark 1을 보장이 아닌 "synthetic에서 측정 가능한 alignment diagnostic"으로 명시적으로 한정하여 선제 방어 |
| "Hyperparameter 너무 많다" | §4.7: "geometry-specific tuning 2개" (no-BC에서 깨끗하게 성립) + base offline tradeoff는 별도 인정 + sensitivity analysis |
| "Ensemble collapse면 어떡하나" | §3.8 diagnostic (full collapse + partial collapse/alignment) + failure case figure |
| "Partial collapse(낮은 alignment, 정상 covariance)는?" | Collapse × alignment cross-tabulation (§9) + offline proxy (critic target instability) |
| "Σ eigenvector가 실제 gradient error를 설명하나" | H1a synthetic (subspace metric) + collapse-alignment cross-tab |
| "T는 그냥 큰 gradient를 고르는 것 아닌가" | §4.6 T score ablation: combined T vs. raw signal의 state overlap, improvement rate 분리 |
| "EDAC가 이미 같은 신호를 쓰는데" | §5 mechanism-level 차별화: critic training regularizer vs. actor-side robust optimization |
| "Corollary 1의 dominance는 자명한 것 아닌가" | §3.4에서 contribution이 아닌 실험 설계 정당화(sanity check)로 명시적으로 격하 |
| "TD3+BC 위에 얹은 거면 BC 덕 아닌가" | Phase B Step -1: no-BC variant로 confound 직접 분리. Case A/B/C 결과에 따라 claim 조정 |
| "Runtime overhead" | Phase B+ runtime 비교표 |
| "이 정도 gain으로 ICLR인가" | §7 ICLR-ready Go 기준을 Internal Go와 분리하여 사전에 자체 검증 |
