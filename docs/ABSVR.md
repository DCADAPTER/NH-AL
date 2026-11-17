# P32 ABSVR: 구현과 기존 설정 비교

근거: Cheng & Lu, *Adaptive Bayesian support vector regression model for structural reliability analysis*, Reliability Engineering & System Safety 206 (2021), 107286, DOI: 10.1016/j.ress.2020.107286. 로컬 원문: [P32 ABSVR.pdf](../citations/P32%20ABSVR.pdf).

ABSVR 모델·ERF·정지식은 P32에 기반한다. **현재 두 YAML의 문제 구성은 사용자 요청에 따라 AK-MCS 비교 조건**(비절단 표준정규, 초기 10점 Optimal LHD, 독립 MC 각 60,000점)을 따른다. 논문 내부의 수식/절차 불일치와 공개되지 않은 최적화 조건도 있어 **Table 2 결과를 재현했다고 주장하지 않는다.** 다른 방법의 configs는 변경하지 않았다.

## 실행

```powershell
.venv/Scripts/python run.py --config configs/ABSVR-LS.yaml --check-config
.venv/Scripts/python run.py --config configs/ABSVR-Epsilon.yaml --check-config
.venv/Scripts/python run.py --config configs/ABSVR-LS.yaml
.venv/Scripts/python run.py --config configs/ABSVR-Epsilon.yaml
```

기본 실행은 reference 모드의 **100회 반복**이다. 각 반복은 `rep_001`부터 `rep_100`까지 별도 디렉터리에 저장되고, 메인 seed와 초기설계 seed에 반복마다 100,000씩 더한다. 중단된 실험은 같은 설정으로 `--resume`을 지정해 재개한다. 이미 존재하는 다른 출력 경로는 덮어쓰지 않으므로 별도 실행 시 `--output runs/새경로`를 지정한다. NH는 `--mode paired`로 사용할 수 있지만 P32 문헌 방법에는 포함되지 않는다.

ABSVR의 `--resume`은 저장된 관측·평가·선택 기록이 한 반복의 완전한 접두 구간임을 검증하고 마지막 완료 반복부터 이어간다. 과거 fit 시간은 저장되지 않아 이 경우 최종 `fit_seconds`와 `wall_seconds`에는 `post_resume_only` 범위를 명시한다. 다른 방법과 완료 경계가 아닌 ABSVR 기록은 기존 재생 경로를 사용한다.

## 원문 조건과 구현의 대응

| 항목 | 원문 근거 | 적용 |
|---|---|---|
| 문제 | §4.2, p.7 | `g(x)=10-sum(x_i^2-5*cos(2*pi*x_i))`, d=2, failure=`g<=0` |
| 입력분포 | §4.2 | 독립 N(0,1), 절단 없음. 기존 `g.Problem.g` 재사용 |
| 후보집합 S | §3.1.2 step 1, p.5 | 원문은 입력분포에서 LHS로 만든 공유 S. **현재 설정은 독립 정규 MC 후보·평가집합** |
| S 크기 | Table 2 | MCS 기준행은 100,000회 평가. 현재 설정은 비교 대상 AK-MCS처럼 **각 60,000점** |
| 초기 DOE | §3.1.2 step 1 | 원문 N0=20, 3-sigma rule의 균등 표본. **현재 설정은 10-point Optimal LHD** |
| 출력 정규화 | §4 첫 문단, p.6 | 현재 설정에서는 최초 10개 응답의 평균 E(Y0)으로 나누고 이후 고정. 원문은 최초 20개 |
| 커널 | 식 (3), p.2 | `exp(-sum(theta_j*(x_j-z_j)^2))`, 정규화된 응답 단위에서 진폭 1, 입력 좌표는 원래 단위 |
| B-LS-SVR | 식 (19), (27), Appendix B (45) | 제곱 손실, GLS 상수 b, Bayesian evidence로 theta/lambda 선택, 전체 훈련점 기반 분산 |
| B-epsilon-SVR | 식 (7), (13), (21), (28) | epsilon-insensitive **제곱** 손실, Laplace evidence, support vector 부분행렬로 분산 계산 |
| 학습점 선택 | §3.1.1, 식 (31) | 인쇄된 ERF를 최대화하여 한 점씩 추가 |
| 수치실험 정지 | §4 첫 문단, 식 (34) | `(Pf_upper-Pf_lower)/Pf < 0.05`, 기본 `criterion: ci` |
| 일반 알고리즘 정지 | §3.1.1, 식 (35) | 선택적으로 `criterion: combined`: 위 조건 AND `max(ERF)<0.001` |
| 구간 | 식 (33) | `mu +/- 1.96*sigma`; Pf 하한은 `mu+1.96*sigma<=0`, 상한은 `mu-1.96*sigma<=0` |

실제 응답 `g_calls.jsonl`과 `training.csv`는 원래 g 단위이다. 메타모델의 `Prediction`도 원래 단위로 복원하며, ERF에서만 고정 response_scale로 나누어 논문의 0.001 임계값과 단위를 맞춘다. 모델의 `training_log`에 정규화 상수, theta, lambda, epsilon, SV 수, evidence 및 최적화 성공 여부를 기록한다. 양수가 아닌 초기 응답 평균은 부호를 바꾸거나 0으로 나누지 않도록 명시적으로 거부한다. 현재 Rastrigin 설정을 넘어 다른 문제로 적용할 때 확인할 제한이다.

## 원문에서 확정할 수 없는 부분

1. **ERF 식의 부호**: p.5 식 (31)은 `|mu|*Phi(-|mu|/sigma) + sigma*phi(mu/sigma)`로 인쇄되어 있다. 통상적인 Gaussian 부호 오분류의 기대 손실은 첫 항이 음수인 `sigma*phi(z)-|mu|*Phi(-z)`이다. 이 구현은 임의 정정 없이 **인쇄된 plus 식**을 사용하고 이름/테스트에 표시했다. plus 식은 mu=0에서 미분 불가능하므로 NH에서는 0의 대칭 미분값을 사용한다. reference pool 선택에는 미분이 필요 없다.
2. **ERF 대 U**: §3.1.1은 ERF 최대화지만 §3.1.2 steps 2–4는 U 최소화라고 쓴다. 기본은 상세 정의가 있는 ERF를 택했다. U를 썼다는 저자 코드/확인이 확보되면 별도 설정으로 비교해야 한다.
3. **정지 식 (32), (34), (35)**: 절차 마지막은 (32), 일반 설명은 두 조건의 (35), 수치실험 도입은 (34)를 지정한다. 이번 요청의 “실제 문헌에서 사용한 실행조건”에 맞춰 **수치실험의 (34)**를 기본으로 두고 (35)를 선택 가능하게 했다. `epsilon1`은 `criterion: ci`일 때 로그에만 관련되고 정지를 제한하지 않는다.
4. **하이퍼파라미터의 최적값/탐색법/범위, 난수 seed, 반복횟수, 정확한 초기 좌표**는 제공되지 않는다. 아래 값은 문헌값이 아니라 재현 가능한 구현 선택이다. 10점 Optimal LHD와 독립 MC 60,000점도 사용자가 선택한 비교 조건이다.
5. Table 2의 292/302회는 결과이지 budget이 아니다. `max_true_calls=600`은 운영 상한이며, 도달하면 `budget_exhausted`로 기록한다. P32에 없는 MC CoV 0.05 정지조건이나 모집단 확장 조건은 추가하지 않았다. 출력의 `mc_cov`는 기존 프레임워크의 이항식 진단값이다. Pf 구간도 논문의 점별 예측구간을 집계한 것으로 동시 95% 확률 보장이나 MCS 신뢰구간과 같지 않다.

## 설정해야 할 파라미터

| 설정 | 현재 값 | 성격 / 변경할 때 의미 |
|---|---|---|
| `metamodel.loss` | LS / epsilon_squared 별도 YAML | 논문 두 변형을 각각 실행 |
| `initial_design.size`, `method` | 10, optimal_lhd | AK-MCS 비교 조건. 원문은 20개 균등 표본 |
| `sampling.population` | independent | 후보집합과 평가집합을 분리하는 AK-MCS 비교 조건 |
| `evaluation.integration_size` | 60000 | 독립 평가 MC 집합 크기 |
| `sampling.pool_size` | 60000 | 독립 후보 MC 집합 크기 |
| `evaluation.stop.population_mode` | holdout | 평가집합은 초기/적응 학습점으로 쓰지 않도록 파이프라인에서 검증 |
| `theta` / `theta_bounds` | [1,1] / [0.001,100] | 원좌표 커널 초기값/탐색범위. DACE 표준화 좌표 theta와 수치 직접 비교 불가 |
| `lambda` / `lambda_bounds` | 1000 / [1,1e8] | 정규화 응답 단위 손실의 가중치; 큰 lambda는 작은 허용잔차 |
| `epsilon` / `epsilon_bounds` | .01 / [1e-5,.5] | epsilon-SVR 전용, 정규화 응답 단위 tube 폭; evidence로 학습 |
| `optimize` | true | 각 fit에서 evidence 최적화. false는 테스트/고정 파라미터 실험용 |
| `optimizer_maxfev` | 1500 (Epsilon), 150 (LS) | log 파라미터 공간 Powell 함수평가 한도, 이전 fit 값으로 warm start. 원문 미기재. 전역 최적화 보장 없음 |
| `jitter` | 1e-10 | 수치 안정화; lambda에 따른 모델 잔차와 구분 |
| `batch_size` | 4096 | 예측 메모리 제어. 모든 후보를 평가하며 후보 축소를 하지 않음 |
| `criterion` | ci | 문헌 수치실험 해석. combined는 식 (35) |
| `epsilon1`, `epsilon2`, `ci_multiplier` | .001, .05, 1.96 | 문헌 임계값 |
| `seed`, `initial_design.seed` | 20261015, 20261026 | 기존 설정과 같은 관례를 택한 구현값, 저자 seed 아님 |
| `max_true_calls` | 600 | 운영 예산. 결과 비교 시 예산 정지/수렴 정지를 구분 |
| `repetitions` | 100 | AK-MCS 비교용 반복 수. 원문에는 미기재. 반복 seed는 `experiments.repetition_config`에서 결정 |
| `nh.*` | 기존 NH 기본 프로토콜 | P32 외 확장. baseline에는 작동하지 않음 |

lambda/epsilon을 기존 SVC의 `C`/`gamma` 값으로 복사하면 안 된다. 기존 SVM은 부호 레이블 분류이고 이번 모델은 실제 응답값 회귀이며, epsilon-SVR도 sklearn SVR의 선형 epsilon 손실과 다르다. B-LS-SVR는 이론적으로 noisy GP와 동등하지만, 현재 OrdinaryKriging의 profile variance 및 trend-uncertainty 식을 그대로 쓰는 것은 식 (27)과 다르다.

## 현재 configs와의 비교 (현재 파일값 기준)

| 설정 파일 | 문제/분포 | 초기 DOE | 후보/평가 집합 | 모델·획득함수·정지 |
|---|---|---|---|---|
| **ABSVR-LS / ABSVR-Epsilon** | 2D Rastrigin, 비절단 N(0,I) | 10, optimal LHD | 독립 정규 MC 각 60,000 | Bayesian SVR / printed ERF / holdout Pf 구간 상대폭 .05 |
| AK-MCS-U | 동일 Rastrigin, 비절단 | 10, optimal LHD | 독립 정규 MC 각 60,000 | OrdinaryKriging / min U / holdout min U>=2 + CoV<=.05 |
| AK-MCS-EFF | 동일 Rastrigin, 비절단 | 10, optimal LHD | 독립 정규 MC 각 60,000 | OrdinaryKriging / max EFF / holdout max EFF<=.001 + CoV<=.05 |
| AK-MCS-C2 | 동일 Rastrigin, 비절단 | 10, optimal LHD | 독립 정규 MC 각 60,000 | OrdinaryKriging + J+GP, alpha=.1 / C2 / epsilon_stop=.001 + CoV<=.05 |
| ASVM-MCS | 동일 Rastrigin, 비절단 | 16, LHS [-3.5,3.5]^2 | 공유 정규 MC 60,000 | SVC, C=1e6, gamma CV, balanced / ASVM / margin 비율 및 감소율 + CoV<=.05 |
| AL-BNN-PDD | Rastrigin, **±3σ 절단 정규** | 500, maximin LHS [-3,3]^2 | 독립 MC 각 10,000 | BNN / posterior std / 연속 3회 상대오차 .05 + CoV<=.05 |
| AL-SPCE | stochastic_linear_uniform, beta=1, 잠재폭=.6 | 30, MC에서 선택 | 반복별 후보 256, 평가 2000 | SPCE / density×epistemic variance / 5개 batch, budget=100 |
| Kriging_GP / BNN | linear_normal, beta=2.5 | 16, 정규 표본(search bound=5) | 반복별 후보 256, 평가 1500, audit 256 | GP 또는 BNN / U / audit U>=2 + CoV<=.2, budget=22 |
| SVM | linear_normal, beta=0 | 16, 정규 표본(search bound=5) | 반복별 후보 256, 평가 1500 | SVC / margin / budget=22 |
| PCE | linear_normal, beta=2.5 | 16, 정규 표본(search bound=5) | 반복별 후보 256, 평가 1500 | degree=3 PCE / mean boundary / budget=22 |

AK-MCS-U/EFF/C2, ASVM-MCS, AL-BNN-PDD는 현재 repetitions=100, max_true_calls=600이다. **현재 configs는 이미 사용자 비교 조건이 섞여 있으므로 모두 원문 재현 설정으로 볼 수 없다.** 특히 BNN의 입력 절단은 Pf 자체를 바꾼다. 같은 Rastrigin 식을 사용해도 그대로 비교하면 다른 목표 확률이다.

현재 두 ABSVR YAML은 AK-MCS와 목표분포·초기 설계법/점수·후보 및 평가 MC 크기를 맞춘다. seed와 운영 예산도 동일하다. 정지조건은 각 방법 고유 조건으로 유지하므로, 방법 간 정확도는 공통 독립 평가집합이나 동일 예산에서도 확인하는 것이 좋다. 구체적인 초기 좌표는 config를 실행할 때 생성되며, 같은 seed라도 모든 방법의 초기 좌표가 자동으로 같지는 않다.

## 모듈 경계와 검증

- `metamodels/bayesian_svr.py`: 회귀·Bayesian evidence·예측/미분. `factory`로 직접 등록되어 기존 registry 수정 불필요.
- `g.py:Problem`: 기존 비절단 표준정규 MC와 Rastrigin 함수를 그대로 사용. 문헌 공유 LHS 대안인 `NormalLHSProblem`도 구현되어 있으나 현재 YAML에서는 사용하지 않는다.
- `adaptive.py:ABSVRERFAcquisition`: ERF 점수와 NH용 energy/gradient. 선택기는 기존 BatchedPoolSelector 재사용.
- `stop/ABSVR.py`: 문헌 Pf 구간/ERF 검사. 기존 PluginMCEvaluation이 budget과 로깅을 담당.
- `pipeline.py`: 새 초기설계 방식 이름 허용만 추가. 실행 루프는 그대로 사용.

테스트 `tests/test_absvr.py`: LS 블록 방정식/evidence, epsilon MAP KKT와 SV 분산, epsilon→0 극한, 고정 정규화, 예측/ERF 유한차분 미분, Pf 구간 방향/zero-Pf 처리, LHS strata, 두 YAML의 reference/NH 소규모 실행을 검사한다.

앞서 만든 `runs/ABSVR-LS-smoke-verified`, `runs/ABSVR-Epsilon-smoke-verified`는 **설정 변경 전의 100,000-point 공유 LHS** 실행이다. 현재 YAML의 검증 결과로 해석하면 안 된다. 논문의 Table 2는 LS: Pf=.07245, 292 calls; epsilon: Pf=.07232, 302 calls; 기준 MCS: Pf=.07246이다. 현재 비교 설정의 전체 수렴 실험 및 100회 반복 비교는 아직 실행하지 않았다.

저장 iteration replay에서는 학습된 theta/lambda/epsilon과 초기 평균을 복원하여 예측값 일치를 검사한다. 현재 비교 설정의 reference/paired 사전 검증과 관련 테스트 28개가 통과했다. 실제 60,000점 독립 후보·평가 집합을 사용한 두 smoke run은 `runs/ABSVR-LS-AKMCS-smoke`, `runs/ABSVR-Epsilon-AKMCS-smoke`에 저장했다. 호출 상한을 11회로만 줄였고, 둘 다 `budget_exhausted`로 종료했다. 이때의 Pf 수치는 수렴 결과가 아니다. 전체 수렴 run, Table 2 수치 재현, 100회 반복실험 및 이번 변경 후 전체 테스트 모음은 미실행이다.
