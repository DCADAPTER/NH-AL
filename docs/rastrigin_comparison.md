# Rastrigin 대응 반복 실험 v1

각 문제에서 AK-MCS-EFF, AK-MCS-U, AK-MCS-C2, ABSVR-Epsilon, ABSVR-SSIS-Epsilon을 같은 30개 초기 설계로 비교한다. 반복마다 reference와 NH를 한 쌍으로 실행한다. 전체 목표는 300쌍이다.

| 조건 | 2D | 100D |
|---|---:|---:|
| 기존 실험의 문제 표기 | A=5, c=5 | A=0.15, c=5 |
| 실제 상수항 T | 10 | 150 |
| 반복별 초기점 수 | 10 | 50 |
| 첫 후보집합 / 고정 holdout 크기 | 60,000 / 60,000 | 1,000,000 / 1,000,000 |
| 초기점 포함 참함수 호출 상한 | 600 | 600 |
| 커널 행렬 계산 | 로컬 CPU | 서버 CUDA, 등방성 가법 Gaussian RBF |

두 문제 모두 독립 표준정규 입력에서 `g(x) = T − Σᵢ(xᵢ² − 5 cos(2πxᵢ))`를 사용한다. 실패 판정은 `g ≤ 0`이다. 100D 식은 사용자가 확인한 기존 관측식이다. 원점에서 각각 20과 650이 나온다. 100D 커널은 좌표별 RBF의 산술평균이고 단일 θ를 학습한다. Kriging은 각 입력축을 학습 표본으로 표준화하고 Bayesian SVR은 원 입력 좌표를 사용한다. GPU에서 학습 및 예측의 커널 행렬을 float64로 계산하며 SciPy 최적화·선형계 풀이, 참함수, SSIS의 KDE는 CPU에서 실행한다.

## 초기 설계와 버전

반복 번호를 1부터 세면 실험 seed는 `20261015 + 100000 × (rep−1)`, 초기 설계 seed는 `20261026 + 100000 × (rep−1)`이다. 각 NPZ는 초기 설계 seed를 키로 가지며 순서가 고정된 float64 좌표를 담고 있다. 모든 방법과 두 모드가 같은 배열을 읽는다. 참함수 응답은 각 실행에서 기록한다.

| 설계 파일 | 출처 | SHA-256 |
|---|---|---|
| `designs/rastrigin2d_olhd30.npz` | 기존 2D EFF reference, rep 001–030 | `b95e508d831c2e93553d85b3bc14c07cd1547d1e80e3cee70e9b331e1dc1a90a` |
| `designs/rastrigin100d_olhd30.npz` | 기존 100D EFF reference, rep 001–005. 006–030은 저장소의 centered optimal LHD, 재시작 8회, 교환 2,000회로 생성 | `62098c18a1e70b60cf60611fac57e52993db55367587d06ece163e28c4ca9f72` |

기준 저장소 커밋은 `61c658c`이다. 생성을 수행한 로컬 환경은 Python 3.14.4, NumPy 2.5.4, SciPy 1.18.1이다. 실행 폴더의 `runtime_*.json`에 실행 소스와 설계 파일의 체크섬 및 패키지 버전을 기록한다. 기존 결과의 원 실행 코드 버전은 남아 있는 기록 범위에서만 식별할 수 있다.

## 기존 결과의 판정

2026-12-10의 로컬 보관본에서 실험 설정, 각 모드의 실제 초기 좌표 순서, 참함수 기록 및 완료 여부를 확인했다. EFF를 기준으로 첫 30개 반복 중 다음 2D 쌍이 재사용 대상이다.

| 방법 | 재사용 가능한 반복 | 추가 실행 |
|---|---|---|
| AK-MCS-EFF | 001–030 | 없음 |
| AK-MCS-U, AK-MCS-C2 | 각각 001–018, 020–030 | 각각 019 |
| ABSVR-Epsilon | 001–007 | 008–030 |
| ABSVR-SSIS-Epsilon | 없음 | 001–030 |

U와 C2의 기존 019 폴더에는 다른 seed가 기록되어 있다. ABSVR-Epsilon은 기존 008–010의 초기 좌표가 기준 설계와 다르다. 재사용 후보는 차원별 원본 폴더인 `runs/Rastrigin10_A_5_c_5`와 `runs/Rastrigin100_A_0_15_c_5`에서만 수집한다. `runs/Misconditioned`는 모든 방법에서 제외한다. 어떤 초기 설계에서 실패점이 하나도 나오지 않아도 그 반복과 종료 사유를 유지한다.

100D의 로컬 재사용 후보 폴더에는 EFF, C2, ABSVR-Epsilon이 있다. EFF와 C2의 첫 학습 로그에는 차원별 θ가 기록되어 있다. ABSVR-Epsilon의 첫 5쌍은 50개 초기 좌표가 일치하지만, 로컬에 보관된 학습 로그로는 실제 GPU 사용을 확인할 수 없다. CUDA 이름을 가진 구버전 팩토리는 이 저장소에서 CPU 리플레이 별칭으로도 사용된다. 서버에 실제 장치 기록이 있는 원본이 있으면 수집 단계에서 다시 판정할 수 있다.

## 실행과 판독

프로젝트 루트에서 차원에 맞는 명령을 실행한다. 기존 결과의 검증·수집을 먼저 수행하고 누락된 실행을 이어간다. `--method AK-MCS-U`처럼 방법 하나만 선택할 수도 있다. 같은 방법·차원에 쓰는 작업자는 한 개로 유지한다.

```sh
python comparison_batch.py 2
python comparison_batch.py 100
```

산출물 위치는 `runs/comparison_v1/rastrigin{2,100}d/<방법>/rep_NNN/{reference,nh}/`이다. 각 실행의 완료 표지는 `summary.json`이다. 재사용 결과에는 `reused_from`이 들어가고, 복사한 `effective_config.json`에는 원 실행의 설정이 남는다. 방법 폴더의 `experiment.json`이 현재 비교 설정이다.

| 비교할 항목 | 기록과 해석 |
|---|---|
| 초기 설계 | `initial_design.json`의 X, Y, 좌표 SHA-256. `g_calls.jsonl`의 initial 행과 같은 순서 |
| 학습·선택 | `training.csv`의 x0…g, `selection.jsonl`의 x_reference·x_selected, `evaluation.jsonl`의 n_true_calls·training_log |
| 공통 실패확률 | `evaluation.jsonl` 및 `summary.final.pf_holdout`. 실험 seed+22에서 생성한 고정 holdout의 예측 실패 비율. AK의 MC 모집단이 확장되어도 원래 holdout에 대한 값을 따로 유지 |
| 방법 자체 추정량 | SSIS 학습 행에는 level, threshold, conditional_failure_fraction이 들어간다. 최종 행은 `phase=final_is`이고 `pf_surrogate`는 IS 추정값이다. 추정 불가 시 null과 is_status를 기록한다. 기존 SSIS의 pf_holdout은 저장된 학습점과 파라미터로 사후 계산하며 기존 측정 시간에 합산하지 않는다 |
| 종료 | 공통 필드는 `summary.final.stop_reason`과 `converged`. AK는 방법별 학습 기준과 MC 정밀도를 검사한다. 두 ABSVR은 기존 budget-only 정책을 유지하며 SSIS의 중간 레벨 전환은 별도로 기록한다. 비용 비교에는 실제 n_true_calls를 사용한다 |

축소 실행과 초기 설계 검증 명령은 `python -m unittest tests.test_rastrigin_comparison tests.test_ssis`이다. CUDA 호스트에서 같은 테스트를 실행하면 커널의 NumPy 기준값과 CUDA 계산도 대조한다.
