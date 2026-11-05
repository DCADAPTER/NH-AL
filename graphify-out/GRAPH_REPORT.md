# Graph Report - NH-AL  (2026-10-30)

## Corpus Check
- 318 files · ~608,268 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 12 file(s) not represented in the graph (top: .npz 5, .ipynb 4, .csv 2)

## Summary
- 608 nodes · 1458 edges · 23 communities (17 shown, 6 thin omitted)
- Extraction: 91% EXTRACTED · 9% INFERRED · 0% AMBIGUOUS · INFERRED: 135 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `999bc47b`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- pipeline.py
- Prediction
- 30개 AL 신뢰성 해석 문헌의 4모듈 재정의
- BayesianNeuralNetwork
- test_adaptive.py
- CompatibilityError
- 5. 30편의 통일 모듈 매핑
- Problem
- BNNUncertaintyAcquisition
- ASVMMCSTests
- read_config
- NestedHamiltonianPrototype
- StochasticPCE
- 30개 AL 신뢰성 해석 문헌의 4모듈 재정의
- Stop
- Evaluator
- AGENTS.md
- 2. 네 모듈의 입출력 계약
- 3. NH 전후 비교 규약
- 6. Current implementation and execution
- ExperimentTests
- MeanBoundaryAcquisition

## God Nodes (most connected - your core abstractions)
1. `Prediction` - 35 edges
2. `read_config()` - 31 edges
3. `5. 30편의 통일 모듈 매핑` - 31 edges
4. `Problem` - 30 edges
5. `CompatibilityError` - 29 edges
6. `OrdinaryKriging` - 28 edges
7. `create_metamodel()` - 28 edges
8. `StochasticPCE` - 28 edges
9. `positive()` - 27 edges
10. `prepare()` - 26 edges

## Surprising Connections (you probably didn't know these)
- `AK-MCS-U / modified Rastrigin (P01)` --references--> `OrdinaryKriging`  [INFERRED]
  README.md → metamodels/ordinary_kriging.py
- `Population and stopping` --references--> `PluginMCEvaluation`  [INFERRED]
  README.md → evaluation.py
- `PipelineTests` --uses--> `UAcquisition`  [INFERRED]
  tests/test_pipeline.py → adaptive.py
- `RastriginTests` --uses--> `UAcquisition`  [INFERRED]
  tests/test_rastrigin.py → adaptive.py
- `StopTests` --uses--> `UAcquisition`  [INFERRED]
  tests/test_stop.py → adaptive.py

## Import Cycles
- None detected.

## Communities (23 total, 6 thin omitted)

### Community 0 - "pipeline.py"
Cohesion: 0.06
Nodes (19): observations(), repeat(), save_json(), initial_design(), list_metamodels(), execute(), factory(), prepare() (+11 more)

### Community 1 - "Prediction"
Cohesion: 0.07
Nodes (7): integer(), positive(), total_degree_indices(), exact(), Stop, Stop, Stop

### Community 2 - "30개 AL 신뢰성 해석 문헌의 4모듈 재정의"
Cohesion: 0.09
Nodes (20): BNN / BNN.yaml, Common contract, Configuration and reproducibility, GP / Kriging_GP.yaml, Implementation references, Metamodel plugins, Paper P01 ordinary Kriging factory, PCE / PCE.yaml (+12 more)

### Community 3 - "BayesianNeuralNetwork"
Cohesion: 0.10
Nodes (4): ArrayModel, BayesianNeuralNetwork, PolynomialChaos, ALBNNPDDTests

### Community 4 - "test_adaptive.py"
Cohesion: 0.09
Nodes (5): ALSPCEAcquisition, EFFAcquisition, UAcquisition, WeightedKMedoidsBatchSelector, AdaptiveTests

### Community 5 - "CompatibilityError"
Cohesion: 0.11
Nodes (9): ALSPCEEvaluation, BudgetMCEvaluation, _mc_metrics(), MCEvaluation, PluginMCEvaluation, CompatibilityError, require_capabilities(), _requirements() (+1 more)

### Community 6 - "5. 30편의 통일 모듈 매핑"
Cohesion: 0.06
Nodes (31): 5. 30편의 통일 모듈 매핑, P01. AK-MCS (2011), P02. AK-IS (2013), P03. AK-SYS (2014), P04. AK-SS (2016), P05. H learning (2015), P06. LIF (2017), P07. REIF / REIF2 (2019) (+23 more)

### Community 7 - "Problem"
Cohesion: 0.06
Nodes (15): BatchedPoolSelector, C2Acquisition, C2MinMaxAcquisition, distance2(), PoolSelector, Problem, antiderivative(), normal_cdf() (+7 more)

### Community 9 - "ASVMMCSTests"
Cohesion: 0.11
Nodes (4): ASVMAcquisition, SVMClassifier, Stop, ASVMMCSTests

### Community 10 - "read_config"
Cohesion: 0.08
Nodes (6): read_config(), run(), PipelineTests, __init__(), score(), StopTests

### Community 11 - "NestedHamiltonianPrototype"
Cohesion: 0.15
Nodes (7): _ChildEvaluationLimit, _InvalidChildEvaluation, NestedHamiltonianPrototype, objective(), BoxProblem, ChildTests, Quadratic

### Community 12 - "StochasticPCE"
Cohesion: 0.05
Nodes (12): Metamodel, Prediction, KrigingGP, create_metamodel(), StochasticPCE, fixed_noise_objective(), predict(), AnalyzeTests (+4 more)

### Community 13 - "30개 AL 신뢰성 해석 문헌의 4모듈 재정의"
Cohesion: 0.25
Nodes (8): 1. 전체 구조, 30개 AL 신뢰성 해석 문헌의 4모듈 재정의, 4. g 모듈 adapter 종류, 7. 구현 우선순위, 8. 이번 연구에서 검증할 가설, NH 경로, Reference 경로, Reference + 추가 NH 최적화 프레임워크

### Community 15 - "Evaluator"
Cohesion: 0.17
Nodes (4): accept_refinement(), Evaluator, Pipeline, ALSPCEPipelineTests

### Community 18 - "2. 네 모듈의 입출력 계약"
Cohesion: 0.40
Nodes (5): 2.1 g(x) 계산 모듈, 2.2 메타모델 학습 모듈, 2.3 적응 샘플링 모듈, 2.4 평가 모듈, 2. 네 모듈의 입출력 계약

### Community 19 - "3. NH 전후 비교 규약"
Cohesion: 0.40
Nodes (5): 3.1 동일 상태의 점수 비교, 3.2 U용 gradient 예시, 3.3 Sampling 시간 정의, 3.4 두 종류의 비교실험, 3. NH 전후 비교 규약

### Community 20 - "6. Current implementation and execution"
Cohesion: 0.50
Nodes (4): 6.1 Execution, 6.2 Method configuration, 6.3 Records and limitations, 6. Current implementation and execution

## Knowledge Gaps
- **6 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `OrdinaryKriging` connect `Problem` to `pipeline.py`, `Prediction`, `30개 AL 신뢰성 해석 문헌의 4모듈 재정의`, `BayesianNeuralNetwork`, `read_config`, `StochasticPCE`?**
  _High betweenness centrality (0.258) - this node is a cross-community bridge._
- **Are the 9 inferred relationships involving `Prediction` (e.g. with `BayesianNeuralNetwork` and `KrigingGP`) actually correct?**
  _`Prediction` has 9 INFERRED edges - model-reasoned connections that need verification._
- **Should `pipeline.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06335910652920962 - nodes in this community are weakly interconnected._
- **Why does `AK-MCS-U / modified Rastrigin (P01)` connect `30개 AL 신뢰성 해석 문헌의 4모듈 재정의` to `Problem`?**
  _High betweenness centrality (0.212) - this node is a cross-community bridge._
- **Are the 7 inferred relationships involving `Problem` (e.g. with `AdaptiveTests` and `AKMCSC2Tests`) actually correct?**
  _`Problem` has 7 INFERRED edges - model-reasoned connections that need verification._
- **Should `Prediction` be split into smaller, more focused modules?**
  _Cohesion score 0.07012987012987013 - nodes in this community are weakly interconnected._
- **Are the 6 inferred relationships involving `CompatibilityError` (e.g. with `ALSPCEEvaluation` and `MCEvaluation`) actually correct?**
  _`CompatibilityError` has 6 INFERRED edges - model-reasoned connections that need verification._