import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from experiments import repetition_config
from g import Problem
from initial_design import initial_design
from metamodels import create_metamodel
from metamodels.base import additive_rbf, torch_additive_rbf
from pipeline import prepare
from run import COMPARISON_METHODS, comparison_config
from run_ssis import run_one


class ComparisonTests(unittest.TestCase):
    def test_all_thirty_designs_are_shared(self):
        for d, size in ((2, 10), (100, 50)):
            seen = {}
            for method in COMPARISON_METHODS:
                base = comparison_config(method, d)
                self.assertEqual((base['repetitions'], base['mode']), (30, 'paired'))
                self.assertEqual(base['problem']['threshold'], 10 if d == 2 else 150)
                for i in range(30):
                    cfg = repetition_config(base, i)
                    x, meta = initial_design(cfg['initial_design'], Problem(cfg['problem']), cfg['seed'], [])
                    self.assertEqual(np.shape(x), (size, d))
                    self.assertEqual(meta['coordinates_sha256'], seen.setdefault(i, meta['coordinates_sha256']))
            self.assertEqual(len(set(seen.values())), 30)

    def test_cpu_runs_share_design_and_holdout_for_both_dimensions(self):
        for d in (2, 100):
            initial = []
            for method in COMPARISON_METHODS:
                cfg = repetition_config(comparison_config(method, d), 0)
                model = cfg['metamodel']
                if d == 100:
                    self.assertEqual((model['kernel_device'], model['kernel'], model['isotropic']),
                                     ('cuda', 'additive', True))
                    if not torch.cuda.is_available():
                        with self.assertRaisesRegex(RuntimeError, 'visible GPU'):
                            create_metamodel(model)
                        model['kernel_device'] = 'cpu'  # Exercise the pipeline on a CPU-only host.
                model['optimize'] = False
                n = cfg['initial_design']['size']
                cfg['evaluation'].update(max_true_calls=n+1, integration_size=100)
                with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
                    out = Path(temp)/'run'
                    if 'level_size' in cfg['sampling']:
                        cfg['sampling'].update(p0=.1, level_size=100, is_size=100)
                        summary = run_one(cfg, out)
                    else:
                        cfg['sampling']['pool_size'] = 100
                        summary = prepare(cfg, 'reference').run(out)
                    initial.append(json.loads((out/'initial_design.json').read_text()))
                    final = summary['final']
                    self.assertEqual(final['holdout_size'], 100)
                    self.assertTrue(0 <= final['pf_holdout'] <= 1)
                    self.assertEqual(final['training_log']['kernel_device'], model['kernel_device'])
                    self.assertEqual(len((out/'training.csv').read_text().splitlines()), summary['n_true_calls']+1)
                    self.assertEqual(final, json.loads((out/'evaluation.jsonl').read_text().splitlines()[-1]))
            self.assertTrue(all(record == initial[0] for record in initial))

    def test_torch_additive_kernel_matches_numpy(self):
        rng = np.random.default_rng(28)
        a, b = rng.normal(size=(40, 100)), rng.normal(size=(9, 100))
        scales = np.full(100, 12.)
        expected = additive_rbf(a, b, scales)
        for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
            np.testing.assert_allclose(torch_additive_rbf(a, b, scales, device), expected, rtol=1e-13)
