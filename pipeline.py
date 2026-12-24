"""Connect configured components and execute the adaptive-learning loop."""
import copy
import csv
import importlib
import json
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from adaptive import accept_refinement
from g import Evaluator
from initial_design import initial_design
from metamodels import Metamodel, create_metamodel, validate_pipeline

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "configs" / "linear_normal" / "Kriging_GP.yaml"


def read_config(path):
    """Read one standalone YAML/JSON configuration."""
    text = Path(path).read_text(encoding="utf-8-sig")
    try:
        config = json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("For block-style YAML install PyYAML") from exc
        config = yaml.safe_load(text)
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a mapping")
    return config


def factory(spec, *args):
    """Construct a non-metamodel adapter from an explicit module:class factory."""
    module, name = spec["factory"].split(":")
    return getattr(importlib.import_module(module), name)(*args)


def write_training(out, X, Y, dimension):
    with (out/"training.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([f"x{i}" for i in range(dimension)] + ["g"])
        writer.writerows([*x, y] for x, y in zip(X, Y))


def sample_recipe(cfg):
    sampling, evaluation, seed = cfg['sampling'], cfg['evaluation'], cfg['seed']
    return dict(storage='seeded_problem_sample', problem=cfg['problem'],
                integration_seed=seed+22, integration_size=evaluation['integration_size'],
                adaptive_seed=seed+55, adaptive_size=sampling.get('pool_size', sampling.get('level_size')),
                population_source='independent', audit_seed=seed+33, audit_size=evaluation.get('audit_size', 0))


@dataclass
class Pipeline:
    """A validated set of components for one Reference or NH run."""
    config: dict
    mode: str
    problem: object
    model: Metamodel
    selector: object
    refiner: object | None
    acquisition: object
    evaluator: object
    integration: list
    audit: list
    preparation_seconds: float
    initial_points: list
    initial_metadata: dict
    adaptive_population: list | None = None

    def run(self, out, replay=(), resume_from=None):
        """Execute this validated combination; only the oracle calls true g."""
        start_run=time.perf_counter()
        cfg, mode = self.config, self.mode
        problem, model = self.problem, self.model
        selector, refiner = self.selector, self.refiner
        evaluator = self.evaluator
        integration, audit = self.integration, self.audit
        out = Path(out)
        saved_calls = saved_selection = saved_evaluations = None
        if resume_from is not None:
            from experiments import budget_extension, resume_compatible
            source = Path(resume_from)
            saved_calls = [json.loads(s) for s in (source/'g_calls.jsonl').read_text(encoding='utf-8').splitlines()]
            saved_selection = [json.loads(s) for s in (source/'selection.jsonl').read_text(encoding='utf-8').splitlines()]
            saved_evaluations = [json.loads(s) for s in (source/'evaluation.jsonl').read_text(encoding='utf-8').splitlines()]
            expected = dict(cfg, mode=mode)
            previous = json.loads((source/'effective_config.json').read_text(encoding='utf-8'))
            if (len(saved_evaluations) == len(saved_selection)+1 and
                    saved_evaluations[-1]['n_true_calls'] == len(saved_calls)):
                saved_evaluations.pop()
            design = json.loads((source/'initial_design.json').read_text(encoding='utf-8'))
            fixed = json.loads((source/'fixed_samples.json').read_text(encoding='utf-8'))
            if (not resume_compatible(previous, expected) and not budget_extension(previous, expected) or
                    design['X'] != self.initial_points or
                    (fixed != sample_recipe(cfg) if cfg.get('sample_storage') == 'seeded_problem_sample'
                     else fixed['integration'] != integration or fixed.get('adaptive') != self.adaptive_population) or
                    len(saved_calls) < len(self.initial_points) or
                    len(saved_selection) != len(saved_calls)-len(self.initial_points) or
                    len(saved_evaluations) != len(saved_selection) or
                    not saved_evaluations or
                    saved_evaluations[-1]['n_true_calls'] != len(saved_calls)-1 or
                    saved_evaluations[-1]['iteration'] != len(saved_selection)-1 or
                    any(row['status'] != 'ok' for row in saved_calls) or
                    list(saved_calls) != list(replay)):
                raise ValueError('Saved ABSVR checkpoint does not match the prepared run')
            shutil.copytree(source, out)
            (out/'evaluation.jsonl').write_text(
                ''.join(json.dumps(row)+'\n' for row in saved_evaluations), encoding='utf-8')
            (out/'summary.json').unlink(missing_ok=True)
        else:
            out.mkdir(parents=True,exist_ok=False)
        (out/"effective_config.json").write_text(json.dumps(dict(cfg,mode=mode),indent=2),encoding="utf-8")
        seed=int(cfg["seed"])
        oracle=Evaluator(problem,out/"g_calls.jsonl",replay=() if saved_calls is not None else replay)
        if saved_calls is not None:
            oracle.cache = {tuple(row['x']): row['y'] for row in saved_calls}
            oracle.n_calls = len(saved_calls)
            oracle.total_seconds = sum(row['seconds'] for row in saved_calls)
        X = copy.deepcopy(self.initial_points)
        # Save coordinates BEFORE true g calls, even if an initial evaluation fails.
        design_record = dict(self.initial_metadata, X=X)
        (out/"initial_design.json").write_text(json.dumps(design_record, indent=2),encoding="utf-8")
        Y=[oracle.evaluate(x,0,"initial") for x in X]
        design_record["Y"] = list(Y)
        (out/"initial_design.json").write_text(json.dumps(design_record, indent=2),encoding="utf-8")
        records=[]
        totals={"fit_seconds":0.0,"evaluation_seconds":0.0,"candidate_seconds":0.0,"reference_seconds":0.0,
                "nh_seconds":0.0,"rescore_seconds":0.0,"sampling_score_points":0,
                "sampling_energy_points":0,"sampling_gradient_points":0}
        # Keep integration/audit keys compatible with existing analysis notebooks.
        samples = {"integration": integration, "audit": audit}
        if self.adaptive_population is not None:
            samples["adaptive"] = self.adaptive_population
        if cfg.get('sample_storage') == 'seeded_problem_sample':
            samples = sample_recipe(cfg)
        (out/"fixed_samples.json").write_text(json.dumps(samples),encoding="utf-8")
        iteration=0
        if saved_calls is not None:
            import numpy as np
            X.extend([row['x'] for row in saved_calls[len(X):]])
            Y.extend([row['y'] for row in saved_calls[len(Y):]])
            iteration = len(saved_selection)
            records = saved_selection
            log = saved_evaluations[-1]['training_log']
            if 'response_scale' in log:
                model.response_scale = log['response_scale']
                model._previous_parameters = np.log([
                    *log['theta'], log['regularization_lambda'], log['epsilon']]
                    if log['loss'] == 'epsilon_squared' else
                    [*log['theta'], log['regularization_lambda']])
            elif 'theta' in log:
                model.theta = np.asarray(log['theta'], dtype=float)
            totals['evaluation_seconds'] = sum(row['evaluation_seconds'] for row in saved_evaluations)
            for key in ('candidate_seconds','reference_seconds','nh_seconds','rescore_seconds'):
                totals[key] = sum(row[key] for row in records)
            for key in ('score_points','energy_points','gradient_points'):
                totals['sampling_'+key] = sum(row[key] for row in records)
        population_rng = random.Random(seed+44)
        while True:
            t=time.perf_counter()
            model.fit(X,Y)
            fit_seconds=time.perf_counter()-t
            totals["fit_seconds"]+=fit_seconds
            # Bind to the new fitted snapshot, then freeze across Reference/NH.
            self.acquisition = factory(cfg["acquisition"], model)
            acquisition = self.acquisition
            validate_pipeline(model, acquisition, evaluator, refiner)
            while True:
                metrics=evaluator.evaluate(model,acquisition,oracle.n_calls)
                totals["evaluation_seconds"]+=metrics["evaluation_seconds"]
                metrics.update(iteration=iteration,n_true_calls=oracle.n_calls,model_snapshot=model.snapshot,
                               model_capabilities=sorted(model.capabilities),training_log=dict(model.training_log))
                with (out/"evaluation.jsonl").open("a",encoding="utf-8") as f:
                    f.write(json.dumps(metrics,allow_nan=False)+"\n")
                if metrics["stop"] or not metrics.get("expand_population", False):
                    break
                count = min(evaluator.population_increment,
                            evaluator.max_population_size - len(integration))
                extra = problem.sample(population_rng, count)
                if isinstance(integration, list):
                    integration.extend(extra)
                else:
                    import numpy as np
                    integration = evaluator.integration = np.concatenate((integration, extra))
                # Recheck U and Pf on the enlarged population without fitting or calling g.
                record = (dict(seed=seed+44, size=len(integration)-cfg['evaluation']['integration_size'])
                          if cfg.get('sample_storage') == 'seeded_problem_sample' else integration)
                (out/"mc_population.json").write_text(json.dumps(record),encoding="utf-8")
            if metrics["stop"]:
                break
            # Independent RNG streams mean NH draws cannot change reference pools.
            t=time.perf_counter()
            if self.adaptive_population is not None:
                candidates = self.adaptive_population
            elif cfg["sampling"].get("population") == "integration":
                candidates = integration
            else:
                candidates = problem.sample(random.Random(seed+10000+iteration),cfg["sampling"]["pool_size"],search=True)
            candidate_seconds=time.perf_counter()-t
            t=time.perf_counter()
            before=(acquisition.score_points,acquisition.energy_points,acquisition.gradient_points)
            select_batch = getattr(selector, "select_batch", None)
            if callable(select_batch):
                remaining = cfg["evaluation"]["max_true_calls"] - oracle.n_calls
                reference_batch = select_batch(
                    candidates, acquisition, X, problem,
                    min(getattr(selector, "batch_size", 1), remaining))
            else:
                reference_batch = [selector.select(
                    candidates, acquisition, X, problem)]
            reference_seconds=time.perf_counter()-t
            nh_seconds=rescore_seconds=0.0
            selected_batch=[]
            diagnostics=[]
            for batch_index, (x_ref, a_ref) in enumerate(reference_batch):
                x_selected,a_selected=list(x_ref),a_ref
                item_diagnostics={}
                if mode=="nh":
                    t=time.perf_counter()
                    proposals,item_diagnostics=refiner.refine(
                        x_ref,acquisition,problem,
                        random.Random(seed+20000+iteration*len(reference_batch)+batch_index))
                    nh_seconds+=time.perf_counter()-t
                    t=time.perf_counter()
                    occupied = X + [point for point,_ in selected_batch]
                    x_selected,a_selected=accept_refinement(
                        x_ref,a_ref,proposals,acquisition,
                        lambda x:selector.valid(x,occupied,problem))
                    rescore_seconds+=time.perf_counter()-t
                delta=(a_ref-a_selected) if acquisition.direction=="min" else (a_selected-a_ref)
                if delta < -1e-12:
                    raise AssertionError("Original acquisition worsened")
                selected_batch.append((list(x_selected),a_selected))
                diagnostics.append(item_diagnostics)
            after=(acquisition.score_points,acquisition.energy_points,acquisition.gradient_points)
            x_ref,a_ref=reference_batch[0]
            x_selected,a_selected=selected_batch[0]
            gain=sum(
                (reference_score-selected_score)
                if acquisition.direction=="min" else
                (selected_score-reference_score)
                for (_,reference_score),(_,selected_score)
                in zip(reference_batch,selected_batch))
            rec={"iteration":iteration,"snapshot":model.snapshot,"mode":mode,"x_reference":x_ref,
                 "x_selected":x_selected,"a_reference":a_ref,"a_selected":a_selected,
                 "x_references":[point for point,_ in reference_batch],
                 "x_selected_batch":[point for point,_ in selected_batch],
                 "a_references":[score for _,score in reference_batch],
                 "a_selected_batch":[score for _,score in selected_batch],
                 "acquisition_gain":gain,"candidate_seconds":candidate_seconds,"reference_seconds":reference_seconds,"nh_seconds":nh_seconds,
                 "rescore_seconds":rescore_seconds,
                 "sampling_seconds":candidate_seconds+reference_seconds+nh_seconds+rescore_seconds,
                 "score_points":after[0]-before[0],"energy_points":after[1]-before[1],
                 "gradient_points":after[2]-before[2],"nh_diagnostics":diagnostics}
            with (out/"selection.jsonl").open("a",encoding="utf-8") as f:
                f.write(json.dumps(rec,allow_nan=False)+"\n")
            records.append(rec)
            for key in ("candidate_seconds","reference_seconds","nh_seconds","rescore_seconds"):
                totals[key]+=rec[key]
            for key in ("score_points","energy_points","gradient_points"):
                totals["sampling_"+key]+=rec[key]
            # Each selected point receives one stochastic simulator realization.
            for x_selected,_ in selected_batch:
                y=oracle.evaluate(x_selected,iteration+1,"selected")
                X.append(list(x_selected));Y.append(y)
            iteration+=1
        exact=problem.exact_pf()
        summary={"profile":cfg["profile"],"mode":mode,"target":problem.target,
                 "implementation":"demonstration_not_paper_reproduction",
                 "nh_implementation":"prototype_replace_with_verified_user_module" if mode=="nh" else None,
                 "n_true_calls":oracle.n_calls,
                 "n_selected":oracle.n_calls-len(self.initial_points),
                 "final":metrics,"exact_pf":exact,
                 "abs_pf_error":abs(metrics["pf_surrogate"]-exact) if exact is not None else None,
                 "true_seconds":oracle.total_seconds,**totals,"wall_seconds":time.perf_counter()-start_run+self.preparation_seconds}
        if oracle.n_calls < len(replay) and oracle.n_calls < cfg["evaluation"]["max_true_calls"]:
            raise ValueError("Resume stopped before consuming saved observations")
        summary["replayed_true_calls"] = min(oracle.n_calls, len(replay))
        if saved_calls is not None:
            summary['fast_resumed_true_calls'] = len(saved_calls)
            summary['fit_seconds_scope'] = 'post_resume_only'
            summary['wall_seconds_scope'] = 'post_resume_only'
        write_training(out, X, Y, problem.d)
        # Completion marker is published last, atomically.
        (out/"summary.tmp").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
        (out/"summary.tmp").replace(out/"summary.json")
        print(json.dumps({"output":str(out),"mode":mode,"n_calls":oracle.n_calls,
                          "stop":metrics["stop_reason"],"pf":metrics["pf_surrogate"]}))
        return summary

def prepare(cfg, mode):
    """Build and validate a combination before output creation or any true g call."""
    start = time.perf_counter()
    cfg = copy.deepcopy(cfg)
    if cfg["profile"] != "metamodel_demo":
        raise NotImplementedError("P01-P30 remain specifications. Use metamodel_demo.")
    if mode not in ("reference", "nh"):
        raise ValueError("Unsupported mode")
    seed = int(cfg["seed"])
    if cfg["problem"].get("type") == "stochastic_linear_uniform":
        cfg["problem"].setdefault("response_seed", seed+66)
    problem = factory(cfg["problem"], cfg["problem"])
    model_cfg = dict(cfg["metamodel"])
    model_cfg.setdefault("seed", seed)
    cfg["metamodel"] = model_cfg
    model = create_metamodel(model_cfg)
    selector = factory(cfg["sampling"], cfg["sampling"])
    refiner = factory(cfg["nh"], cfg["nh"]) if mode == "nh" else None
    initial = int(cfg["initial_design"]["size"])
    limit = int(cfg["evaluation"]["max_true_calls"])
    if initial < 2 or limit < initial:
        raise ValueError("Require 2 <= initial size <= max_true_calls")
    if min(cfg["sampling"]["pool_size"], cfg["evaluation"]["integration_size"], cfg["evaluation"]["audit_size"]) < 1:
        raise ValueError("Pool sizes must be positive")
    acquisition = factory(cfg["acquisition"], model)
    integration = problem.sample(random.Random(seed+22), cfg["evaluation"]["integration_size"])
    audit = problem.sample(random.Random(seed+33), cfg["evaluation"]["audit_size"], search=True)
    evaluator = factory(cfg["evaluation"], cfg["evaluation"], integration, audit)
    if (cfg.get("sample_storage") == "seeded_problem_sample" and
            cfg["evaluation"]["factory"] == "evaluation:PluginMCEvaluation" and
            cfg["acquisition"]["factory"] in ("adaptive:UAcquisition", "adaptive:EFFAcquisition", "adaptive:C2Acquisition")):
        evaluator.reuse_population_predictions = True
    population_source = cfg["sampling"].get("population")
    if population_source not in (None, "integration", "independent"):
        raise ValueError("sampling.population must be integration or independent, or omitted")
    if getattr(evaluator, "requires_shared_population", False):
        if cfg["sampling"].get("population") != "integration":
            raise ValueError("Stop plugin requires sampling.population=integration")
        if problem.search_bound != float("inf"):
            raise ValueError("Shared MC population requires problem.search_bound=null (untruncated)")
    holdout = getattr(evaluator, "requires_independent_population", False)
    if holdout:
        if population_source != "independent":
            raise ValueError("Holdout stop requires sampling.population=independent")
        if problem.search_bound != float("inf"):
            raise ValueError("Holdout MC population requires problem.search_bound=null (untruncated)")
    adaptive_population = (problem.sample(random.Random(seed+55), cfg["sampling"]["pool_size"], search=True)
                           if population_source == "independent" else None)
    design_population = adaptive_population if adaptive_population is not None else integration
    method = cfg["initial_design"].get("method", "normal_rejection_in_search_domain")
    if method not in ("random_from_mc_population", "normal_rejection_in_search_domain", "maximin_lhs",
                      "optimal_lhd",
                      "three_sigma_lhs", "uniform_box_lhd", "uniform_box_random"):
        raise ValueError("Unsupported initial_design.method")
    if method == "random_from_mc_population" and initial > len(design_population):
        raise ValueError("Initial design exceeds MC population")
    validate_pipeline(model, acquisition, evaluator, refiner, problem)
    for name in ("select", "valid"):
        if not callable(getattr(selector, name, None)):
            raise ValueError(f"Sampling adapter must implement {name}()")
    initial_points, initial_metadata = initial_design(cfg["initial_design"], problem, seed, design_population)
    if holdout and set(map(tuple, initial_points)).intersection(map(tuple, integration)):
        raise ValueError("Holdout evaluation points must not be used in the initial design")
    return Pipeline(cfg, mode, problem, model, selector, refiner, acquisition,
                    evaluator, integration, audit, time.perf_counter() - start,
                    initial_points, initial_metadata, adaptive_population)

def prepare_runs(cfg, mode):
    """Validate every requested mode before any run can consume true g budget."""
    if mode not in ("reference", "nh", "paired"):
        raise ValueError("Unsupported mode")
    modes = ("reference", "nh") if mode == "paired" else (mode,)
    pipelines = {name: prepare(cfg, name) for name in modes}
    if mode == "paired" and cfg.get('sample_storage') != 'seeded_problem_sample':
        # Copy exact coordinates; do not rely solely on matching RNG seeds.
        pipelines["nh"].initial_points = copy.deepcopy(pipelines["reference"].initial_points)
        pipelines["nh"].initial_metadata = copy.deepcopy(pipelines["reference"].initial_metadata)
        # Mutate in place to preserve evaluator references, without aliasing runs.
        for name in ("integration", "audit", "adaptive_population"):
            source = getattr(pipelines["reference"], name)
            if source is not None:
                getattr(pipelines["nh"], name)[:] = copy.deepcopy(source)
    return pipelines


def run(cfg, mode, out):
    """Programmatic entry point for a single run."""
    return prepare(cfg, mode).run(out)


def execute(cfg, mode, out):
    """Execute a single run or a paired comparison after complete preflight."""
    out = Path(out)
    if out.exists():
        raise FileExistsError("Choose a new output directory; runs are never overwritten")
    pipelines = prepare_runs(cfg, mode)
    return {name: pipeline.run(out/name if mode == "paired" else out)
            for name, pipeline in pipelines.items()}
