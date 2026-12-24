"""Resume must preserve observations, paired seeds and deterministic selection."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments import observations, repeat, repetition_config
from g import Problem
from pipeline import ROOT, read_config


class ExperimentTests(unittest.TestCase):
    def config(self):
        cfg = read_config(ROOT/'configs/rastrigin_2d/AK-MCS-U.yaml')
        cfg['repetitions'] = 2
        cfg['initial_design'].update(size=4, restarts=1, iterations=5)
        cfg['sampling']['pool_size'] = 16
        cfg['evaluation'].update(integration_size=20, max_true_calls=7)
        cfg['evaluation']['stop']['min_u'] = 1e12
        cfg['metamodel']['optimizer_restarts'] = 0
        cfg['nh'].update(steps=2, max_paths=2)
        return cfg

    def test_interrupted_resume_matches_clean_and_skips_completed(self):
        cfg = self.config()
        original = Problem.g
        attempts = []
        def interrupted(problem, x):
            attempts.append(list(x))
            if len(attempts) == 13:
                raise RuntimeError('simulated interruption')
            return original(problem, x)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            out = root/'resumed'
            with patch.object(Problem, 'g', interrupted), self.assertRaisesRegex(RuntimeError, 'simulated'):
                repeat(cfg, 'paired', out)
            completed = out/'rep_001/reference/summary.json'
            saved_summary = completed.read_bytes()
            with patch.object(Problem, 'g', autospec=True, side_effect=original) as oracle:
                results = repeat(cfg, 'paired', out, resume=True)
                self.assertEqual(oracle.call_count, 28-12)
            self.assertEqual(completed.read_bytes(), saved_summary)
            self.assertEqual(results[1]['summary']['replayed_true_calls'], 5)
            clean = root/'clean'
            repeat(cfg, 'paired', clean)
            for rep in ('rep_001', 'rep_002'):
                for mode in ('reference', 'nh'):
                    resumed = observations(out/rep/mode/'g_calls.jsonl')
                    expected = observations(clean/rep/mode/'g_calls.jsonl')
                    self.assertEqual([(r['x'], r['y']) for r in resumed], [(r['x'], r['y']) for r in expected])
                self.assertEqual((out/rep/'reference/initial_design.json').read_bytes(),
                                 (out/rep/'nh/initial_design.json').read_bytes())
                self.assertEqual((out/rep/'reference/fixed_samples.json').read_bytes(),
                                 (out/rep/'nh/fixed_samples.json').read_bytes())
            self.assertNotEqual((out/'rep_001/reference/initial_design.json').read_bytes(),
                                (out/'rep_002/reference/initial_design.json').read_bytes())
            with patch.object(Problem, 'g', side_effect=AssertionError('Repeated g call')):
                repeat(cfg, 'paired', out, resume=True)
            cfg['repetitions'] = 3
            with patch.object(Problem, 'g', autospec=True, side_effect=original) as oracle:
                self.assertEqual(len(repeat(cfg, 'paired', out, resume=True)), 6)
                self.assertEqual(oracle.call_count, 14)
            cfg['nh']['dt'] *= 2
            with patch.object(Problem, 'g') as oracle, self.assertRaisesRegex(ValueError, 'configuration differs'):
                repeat(cfg, 'paired', out, resume=True)
            oracle.assert_not_called()

    def test_resume_interrupted_again_during_replay_preserves_longest_prefix(self):
        cfg = self.config()
        cfg['repetitions'] = 1
        from g import Evaluator
        original = Evaluator.evaluate
        def interrupt_after_five(oracle, x, iteration, role):
            if oracle.n_calls == 5:
                raise RuntimeError('interrupt')
            return original(oracle, x, iteration, role)
        def interrupt_after_two(oracle, x, iteration, role):
            if oracle.n_calls == 2:
                raise RuntimeError('interrupt replay')
            return original(oracle, x, iteration, role)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp)/'repeat'
            with patch.object(Evaluator, 'evaluate', interrupt_after_five), self.assertRaises(RuntimeError):
                repeat(cfg, 'reference', out)
            with patch.object(Evaluator, 'evaluate', interrupt_after_two), self.assertRaises(RuntimeError):
                repeat(cfg, 'reference', out, resume=True)
            with patch.object(Problem, 'g', autospec=True, side_effect=Problem.g) as oracle:
                result = repeat(cfg, 'reference', out, resume=True)
                self.assertEqual(oracle.call_count, 2)
                self.assertEqual(result[0]['summary']['replayed_true_calls'], 5)

    def test_validation_and_partial_log(self):
        for invalid in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                repetition_config(dict(self.config(), repetitions=invalid), 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'calls.jsonl'
            valid = {'status': 'ok', 'y': 2., 'cumulative_calls': 1}
            path.write_text(json.dumps(valid)+'\n{"partial":', encoding='utf-8')
            self.assertEqual(observations(path), [valid])
            path.write_text('{bad}\n'+json.dumps(valid), encoding='utf-8')
            with self.assertRaises(json.JSONDecodeError): observations(path)

    def test_stochastic_response_seed_advances_per_repetition(self):
        cfg = self.config()
        cfg["problem"].update(type="stochastic_linear_uniform", response_seed=91)
        first = repetition_config(cfg, 0)
        second = repetition_config(cfg, 1)
        self.assertEqual(first["problem"]["response_seed"], 91)
        self.assertEqual(second["problem"]["response_seed"], 100091)

    def test_completed_absvr_can_extend_to_budget_in_new_directory(self):
        cfg = read_config(ROOT/'configs/rastrigin_2d/ABSVR-LS.yaml')
        cfg['repetitions'] = 1
        cfg['initial_design'].update(restarts=1, iterations=5)
        cfg['sampling']['pool_size'] = 32
        cfg['evaluation'].update(integration_size=32, max_true_calls=12)
        cfg['metamodel']['optimize'] = False
        old = json.loads(json.dumps(cfg))
        old['evaluation']['stop'].pop('budget_only')
        old['evaluation']['stop']['epsilon2'] = 100.
        cfg['evaluation']['stop']['epsilon2'] = 100.
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            source, target = Path(tmp)/'old', Path(tmp)/'budget'
            repeat(old, 'reference', source)
            source_calls = (source/'rep_001/reference/g_calls.jsonl').read_bytes()
            results = repeat(cfg, 'reference', target, source=source)
            self.assertEqual(results[0]['summary']['n_true_calls'], 12)
            self.assertEqual(results[0]['summary']['final']['stop_reason'], 'budget_exhausted')
            self.assertEqual((source/'rep_001/reference/g_calls.jsonl').read_bytes(), source_calls)
            self.assertEqual(len(observations(target/'rep_001/reference/g_calls.jsonl')), 12)
            repeat(cfg, 'reference', target, resume=True, source=source)

    def test_completed_absvr_checkpoint_fast_resumes_in_new_directory(self):
        cfg = read_config(ROOT/'configs/rastrigin_2d/ABSVR-LS.yaml')
        cfg['repetitions'] = 1
        cfg['initial_design'].update(restarts=1, iterations=5)
        cfg['sampling']['pool_size'] = 32
        cfg['evaluation'].update(integration_size=32, max_true_calls=12)
        cfg['evaluation']['stop']['epsilon2'] = 1e-12
        cfg['metamodel']['optimize'] = False
        old = json.loads(json.dumps(cfg))
        old['evaluation']['stop'].pop('budget_only')
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            source, target = Path(tmp)/'old', Path(tmp)/'budget'
            repeat(old, 'reference', source)
            result = repeat(cfg, 'reference', target, source=source)
            self.assertEqual(result[0]['summary']['fast_resumed_true_calls'], 12)
            self.assertEqual(result[0]['summary']['n_true_calls'], 12)

    def test_interrupted_absvr_fast_resumes_when_output_changes_or_target_missing(self):
        cfg = read_config(ROOT/'configs/rastrigin_2d/ABSVR-LS.yaml')
        cfg['repetitions'] = 1
        cfg['output'] = 'runs/original-dir'
        cfg['initial_design'].update(restarts=1, iterations=5)
        cfg['sampling']['pool_size'] = 32
        cfg['evaluation'].update(integration_size=32, max_true_calls=12)
        cfg['evaluation']['stop']['epsilon2'] = 1e-12
        cfg['metamodel']['optimize'] = False
        from metamodels.bayesian_svr import BayesianSVR
        original = BayesianSVR.fit
        def interrupt_at_eleven(model, X, Y):
            if len(X) == 11:
                raise RuntimeError('simulated interruption')
            return original(model, X, Y)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp)/'absvr'
            with patch.object(BayesianSVR, 'fit', interrupt_at_eleven), self.assertRaises(RuntimeError):
                repeat(cfg, 'reference', out)
            # Change cfg['output'] (allowed on resume) and simulate an archived target with missing active dir.
            cfg['output'] = 'runs/different-dir'
            rep_dir = out/'rep_001'
            (rep_dir/'reference').rename(rep_dir/'.reference_interrupted_manual')
            rows = observations(rep_dir/'.reference_interrupted_manual/g_calls.jsonl')
            (rep_dir/'.reference_replay.json').write_text(json.dumps(rows), encoding='utf-8')
            result = repeat(cfg, 'reference', out, resume=True)
            self.assertEqual(result[0]['summary']['fast_resumed_true_calls'], 11)
            self.assertEqual(result[0]['summary']['n_true_calls'], 12)

    def test_completed_paired_absvr_epsilon_final_fast_resumes_into_budget_run(self):
        cfg = read_config(ROOT/'configs/rastrigin_2d/ABSVR-Epsilon-final.yaml')
        cfg['repetitions'] = 1
        cfg['initial_design'].update(restarts=1, iterations=5)
        cfg['sampling']['pool_size'] = 32
        cfg['evaluation'].update(integration_size=32, max_true_calls=13)
        cfg['metamodel']['optimize'] = False
        cfg['nh'].update(steps=1, max_paths=1, max_depth=0)
        old = json.loads(json.dumps(cfg))
        old['evaluation']['stop'].pop('budget_only')
        from stop.ABSVR import Stop as ABSVRStop
        orig_eval = ABSVRStop.evaluate
        def stop_at_eleven(self, model, acquisition, population, metrics, moments=None):
            res = orig_eval(self, model, acquisition, population, metrics, moments=moments)
            if not self.budget_only and len(model.X) >= 11:
                res.update(learning_converged=True, converged=True, stop=True, stop_reason='converged_absvr_ci')
            return res
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            source, target = Path(tmp)/'old', Path(tmp)/'budget'
            with patch.object(ABSVRStop, 'evaluate', stop_at_eleven):
                repeat(old, 'paired', source)
                results = repeat(cfg, 'paired', target, source=source)
            for row, mode in zip(results, ('reference', 'nh')):
                src_calls = observations(source/'rep_001'/mode/'g_calls.jsonl')
                dst_calls = observations(target/'rep_001'/mode/'g_calls.jsonl')
                self.assertEqual(len(src_calls), 11)
                self.assertEqual(row['summary']['n_true_calls'], 13)
                self.assertEqual(row['summary']['final']['stop_reason'], 'budget_exhausted')
                self.assertEqual(row['summary']['fast_resumed_true_calls'], 11)
                self.assertEqual(dst_calls[:11], src_calls)
