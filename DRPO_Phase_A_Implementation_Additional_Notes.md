# SPG Phase A 구현 전 최종 주의사항

**대상:** Codex / Claude Code  
**목적:** `SPG_Phase_A_implementation_spec_v2.md`를 구현하기 전에 반드시 반영해야 할 추가 주의사항이다.  
**우선순위:** 이 문서의 내용은 기존 spec을 보완한다. 기존 spec과 충돌하지 않으며, 구현 안정성과 실험 해석 가능성을 높이기 위한 체크리스트다.

---

## 1. Critic training은 full-batch가 아니라 minibatch로 구현할 것

현재 spec의 skeleton code는 설명 편의를 위해 epoch마다 전체 데이터에 대해 loss를 계산하는 형태처럼 보일 수 있다.

```python
pred = net(s_j, a_j)
loss = ((pred - q_j) ** 2).mean()
```

하지만 실제 구현에서는 반드시 **minibatch training**을 사용한다.

이유:

- Regime 1/2는 critic당 최대 50,000 samples를 사용한다.
- N=10 critics, 200 epochs를 full-batch로 돌리면 비효율적이다.
- 문서상 의도도 "minibatch bootstrap"에 가깝다.
- 실제 RL critic 학습 조건과도 minibatch가 더 자연스럽다.

권장 구현:

```python
batch_size = 1024

for ep in range(epochs):
    perm = torch.randperm(len(s_j), device=s_j.device)
    for start in range(0, len(s_j), batch_size):
        idx = perm[start:start + batch_size]

        pred = net(s_j[idx], a_j[idx])
        loss = ((pred - q_j[idx]) ** 2).mean()

        opt.zero_grad()
        loss.backward()
        opt.step()
```

추가 권장:

- critic별 train loss를 매 epoch 또는 일정 interval마다 저장한다.
- 최종 train loss뿐 아니라 validation-like held-out loss도 가능하면 기록한다.
- Regime 2(`misspecified`)는 loss가 높게 남는 것이 정상이다.

---

## 2. Strong OOD action 정의를 하나 더 추가할 것

현재 spec의 strong OOD는 다음과 같다.

```python
a = Uniform(-1, 1)^d
```

하지만 Phase A는 `USE_ACTION_CLIPPING = False`이고, ground-truth optimal action도

```python
a_star(s) = tanh(W_a s)
```

라서 `a_star(s)` 역시 `[-1, 1]^d` 안에 있다. 따라서 `Uniform(-1, 1)^d`는 생각보다 강한 OOD가 아닐 수 있다.

기존 strong OOD-A는 유지하되, 아래 중 하나를 **strong OOD-B**로 추가한다.

권장안 1:

```python
a = a_star(s) + 3.0 * torch.randn_like(a_star)
```

권장안 2:

```python
a = torch.empty(n, d).uniform_(-3, 3)
```

추천은 권장안 1이다. 이유는 in-distribution action 분포와 같은 중심 `a_star(s)`를 기준으로 noise scale만 키우므로 OOD 정도를 해석하기 쉽다.

최종 test split 구분:

| Split | Action distribution |
|---|---|
| In-distribution | `a_star(s) + 0.5 * N(0, I)` |
| Moderate OOD | `a_star(s) + 1.5 * N(0, I)` |
| Strong OOD-A | `Uniform(-1, 1)^d` |
| Strong OOD-B | `a_star(s) + 3.0 * N(0, I)` 또는 `Uniform(-3, 3)^d` |

분석 시 strong OOD-A와 strong OOD-B를 별도 key로 저장한다.

---

## 3. 모든 `torch.eye`에는 device를 명시할 것

spec 코드 일부에는 다음 형태가 있다.

```python
eye = torch.eye(d).unsqueeze(0)
```

CPU에서만 돌리면 문제 없지만, GPU로 옮기는 순간 device mismatch가 발생할 수 있다.

반드시 아래처럼 작성한다.

```python
eye = torch.eye(d, device=a.device).unsqueeze(0)
```

또는 context tensor가 `a_cal`, `mu`, `M`, `grads`이면 해당 tensor의 device를 따른다.

예:

```python
device = mu.device
eye = torch.eye(d, device=device).unsqueeze(0)
```

적용 대상:

- `compute_spg_quantities`
- `calibrate_beta`
- `calibrate_beta_loo`
- `random_rotation_control`
- any function using `torch.linalg.solve`
- synthetic actor training loop 내부의 metric 계산

추가로 dtype도 필요한 경우 맞춘다.

```python
eye = torch.eye(d, device=device, dtype=mu.dtype).unsqueeze(0)
```

---

## 4. `overall_go = all(checks.values())`를 그대로 신뢰하지 말 것

Confirmatory 결과에서 하나의 `overall_go`만으로 Phase B 진입 여부를 결정하면 과도하게 보수적일 수 있다.

특히 아래 항목은 diagnostic 성격이 강하다.

- `d=16` 결과
- LOO-beta stability
- shared-bias expected failure
- adaptive coverage degradation
- rank-deficiency 영향

따라서 Go/No-Go는 두 층으로 분리한다.

### 4.1 Core GO

Phase B로 넘어갈지 결정하는 핵심 기준.

필수 조건:

- H1a alignment: `d=4,8`, regime 1/2에서 `R_k/(k/d)`의 bootstrap 95% CI lower bound > 1
- A1 coverage: `d=4,8`, regime 1/2에서 coverage rate가 `1-alpha` 근처 또는 그 이하 tolerance 안
- H2 gating informativeness: oracle/percentile gate가 matched random보다 positive-improvement rate가 높음
- oracle gate acceptance가 0% 또는 100%가 아님
- `lin_pos_actual_neg_rate`가 과도하게 높지 않음

### 4.2 Diagnostic GO

논문 limitation / appendix / failure mode 분석용.

- `d=16`에서 rank deficiency 영향
- LOO-beta와 oracle beta의 correlation/bias
- shared-bias regime에서 A1 failure가 의도대로 나타나는지
- adaptive coverage가 marginal coverage보다 얼마나 떨어지는지
- collapse × alignment crosstab에서 partial collapse가 얼마나 있는지
- random rotation control이 원래 `T`와 충분히 다른 distribution을 만드는지

`overall_go`는 참고값으로만 사용하고, 실제 의사결정은 `core_go`와 사람이 보는 요약 테이블을 기준으로 한다.

권장 구현:

```python
def summarize_go_no_go(checks):
    core_keys = [
        k for k in checks
        if (
            ('H1a_' in k or 'A1_' in k or 'H2_' in k)
            and 'd16' not in k
            and 'FAILURE_EXPECTED' not in k
        )
    ]

    diagnostic_keys = [
        k for k in checks
        if k not in core_keys
    ]

    core_go = all(checks[k] for k in core_keys)
    diagnostic_pass_rate = sum(checks[k] for k in diagnostic_keys) / max(len(diagnostic_keys), 1)

    return {
        'core_go': core_go,
        'diagnostic_pass_rate': diagnostic_pass_rate,
        'core_keys': core_keys,
        'diagnostic_keys': diagnostic_keys,
    }
```

---

## 5. Random baselines는 gate별 acceptance count를 반드시 맞출 것

이미 spec v2에 반영되어 있지만, 구현 시 반드시 유지한다.

잘못된 비교:

```text
oracle_beta vs random_matched_percentile
loo_beta    vs random_matched_percentile
```

올바른 비교:

```text
oracle_beta vs random_matched_oracle_beta
loo_beta    vs random_matched_loo_beta
percentile  vs random_matched_percentile
```

이유:

- gate마다 accepted state 비율이 다르다.
- positive-improvement rate는 acceptance rate가 낮을수록 유리하게 보일 수 있다.
- 따라서 matched random을 쓰지 않으면 gate informativeness를 공정하게 평가할 수 없다.

---

## 6. `q_bar_ref`는 calibration split에서 한 번만 계산하고 고정할 것

이미 spec v2에 반영되어 있지만, 구현 중 실수하기 쉬운 부분이다.

반드시 다음 순서를 지킨다.

```python
s_cal, a_cal = sample_calibration_split(...)
q_bar_ref = compute_q_bar_ref(critics, s_cal, a_cal)

# 이후 모든 평가에서 동일한 q_bar_ref 사용
quantities_in = compute_spg_quantities(critics, s_in, a_in, q_bar_ref)
quantities_ood = compute_spg_quantities(critics, s_ood, a_ood, q_bar_ref)
quantities_adaptive = compute_spg_quantities(critics, s_adapt, a_adapt, q_bar_ref)
```

금지:

```python
# 금지: test/OOD/adaptive batch마다 q_bar를 새로 계산
q_bar_ref = q.mean().item()
```

예외:

- `train_synthetic_actor` 내부의 EMA `q_bar`는 실제 알고리즘을 시뮬레이션하기 위한 별도 값이다.
- evaluation용 고정 `q_bar_ref`와 혼동하지 말 것.

---

## 7. Smoke test를 반드시 통과한 뒤 pilot으로 넘어갈 것

Confirmatory는 물론이고 pilot도 바로 돌리지 않는다. 먼저 단일 조합 smoke test를 통과해야 한다.

Smoke test 설정:

| 항목 | 값 |
|---|---|
| d | 4 |
| Regime | `high_capacity_well_covered` |
| N | 10 |
| Seed | 0 |

통과 조건:

- `test_g_star_matches_autograd()` 통과
- critic train loss가 발산하지 않음
- `Sigma_hat`에 NaN/Inf 없음
- `M` solve가 정상 동작
- `T`가 모두 0이거나 모두 동일하지 않음
- `beta_oracle`, `beta_loo`가 비슷한 order of magnitude
- oracle gate acceptance rate가 0% 또는 100%가 아님
- gate별 matched random baseline 생성 정상 동작
- `evaluate_gate_improvement`에서 `pos_rate`, `lin_pos_actual_neg_rate`가 NaN만 나오지 않음

Shared-bias regime에 대해서는 별도 smoke test로 `verify_shared_bias_collapse`를 실행한다.

의도된 패턴:

```text
q_ood <= q_indist 또는 q_ood ≈ q_indist
e_ood_norm >> e_indist_norm
```

이 패턴이 나오지 않으면 shared-bias regime을 재설계한다.

---

## 8. Pilot에서 반드시 보고할 항목

Pilot은 논문 결론을 내기 위한 것이 아니라, confirmatory 설정을 고정하기 위한 단계다.

Pilot 후 사람에게 보고해야 할 항목:

1. `k` 후보별 `R_k/(k/d)` 평균과 CI
2. shared-bias collapse 검증 결과
3. `eta ∈ {0.03, 0.1, 0.3}`별:
   - positive-improvement rate
   - linear-positive but actual-negative rate
4. oracle beta vs LOO beta order of magnitude
5. oracle / percentile / LOO gate acceptance rate
6. combined T gate vs raw signal gate overlap
7. random rotation control에서 `T_rot`과 원래 `T`의 차이
8. NaN/Inf 발생 여부
9. 대략적인 runtime

Pilot 결과를 본 뒤 확정할 것:

- final `k`
- final `eta` 후보 또는 default
- `tau_collapse`
- `min_ema_steps`
- confirmatory에서 사용할 OOD split 정의
- confirmatory에서 LOO-beta를 core로 볼지 diagnostic으로 볼지

---

## 9. Confirmatory로 넘어가기 전 최종 체크리스트

아래가 모두 만족되면 confirmatory를 실행한다.

```text
[ ] g_star closed-form sanity check 통과
[ ] smoke test 통과
[ ] shared-bias collapse pattern 확인
[ ] minibatch critic training 구현 완료
[ ] all torch.eye device/dtype 처리 완료
[ ] q_bar_ref 고정 사용 확인
[ ] matched random baseline gate별 구현 확인
[ ] strong OOD-B 추가
[ ] A1 coverage와 H2 gate informativeness 분리 저장
[ ] eta sensitivity 저장
[ ] random rotation control에서 mu를 회전하지 않음 확인
[ ] pilot 결과 보고 및 k/eta/tau 확정
```

---

## 10. 최종 지시

바로 full confirmatory matrix를 실행하지 말 것.

권장 실행 순서:

```text
1. ground_truth sanity check
2. d=4 / high_capacity_well_covered / seed=0 smoke test
3. shared_bias collapse smoke test
4. d=8 pilot, seeds=2
5. pilot 결과 보고
6. k, eta, tau_collapse, OOD split 확정
7. confirmatory 실행
```

이 순서를 지키면 Phase A 결과가 실패하더라도 원인이 다음 중 무엇인지 분리할 수 있다.

- theory 자체 실패
- synthetic regime 설계 실패
- critic 학습 실패
- gate implementation 실패
- local linear approximation 실패
- LOO-beta calibration 실패
