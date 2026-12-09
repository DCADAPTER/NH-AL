"""Checks for cache identity and comparable cohorts in the all-in-one notebook."""
import ast
import json
import os
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import numpy as np


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "Analyze_all_in_one.ipynb"
namespace = dict(json=json, pd=pd, np=np)
for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
    if cell["cell_type"] != "code":
        continue
    functions = [node for node in ast.parse("".join(cell["source"])).body
                 if isinstance(node, ast.FunctionDef)
                 and node.name in {"problem_key", "pair_fingerprint", "paired_rows", "signed_pf_relative_error", "newest_cache"}]
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(NOTEBOOK), "exec"), namespace)


class AnalyzeAllInOneTests(unittest.TestCase):
    def test_fresh_sparse_refresh_replaces_old_dense_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            old = Path(directory) / "old_copy.json"
            fresh = Path(directory) / "refreshed.json"
            old.write_text("{}")
            fresh.write_text("{}")
            os.utime(old, ns=(1_000_000_000, 1_000_000_000))
            os.utime(fresh, ns=(2_000_000_000, 2_000_000_000))
            chosen, _ = namespace["newest_cache"]([
                (old, {"metrics": [{}] * 60}), (fresh, {"metrics": [{}] * 6}),
            ])
            self.assertEqual(chosen, fresh)

    def test_pf_error_sign_and_undefined_denominator(self):
        signed_error = namespace["signed_pf_relative_error"]
        np.testing.assert_array_equal(signed_error([3, 1, 2], [1, 3, 2], 4), [.5, -.5, 0])
        self.assertTrue(np.isnan(signed_error([1], [0], 0)).all())
        with self.assertRaises(ValueError):
            signed_error([-1], [0], 4)

    def test_problem_grouping_preserves_distribution_and_response(self):
        key = namespace["problem_key"]
        normal = dict(factory="g:Problem", type="rastrigin", dimension=2)
        self.assertEqual(key(normal), key(dict(normal, search_bound=5, response_seed=7)))
        self.assertNotEqual(key(normal), key(dict(normal, truncation_sigma=3)))
        self.assertNotEqual(key(normal), key(dict(normal, amplitude=10, input_std=2)))
        self.assertEqual(key(dict(factory="darcy_problem:DarcyProblem", mcs_size=20001)),
                         key(dict(factory="darcy_problem:DarcyProblem", mcs_size=1000000)))

    def test_pairing_drops_only_unmatched_checkpoint(self):
        rows = [dict(repetition="rep_001", mode="reference", n_true_calls=10),
                dict(repetition="rep_001", mode="nh", n_true_calls=10),
                dict(repetition="rep_001", mode="reference", n_true_calls=20),
                dict(repetition="rep_002", mode="nh", n_true_calls=10)]
        frame = namespace["paired_rows"](rows)
        self.assertEqual(len(frame), 2)
        self.assertEqual(set(frame.n_true_calls), {10})
        self.assertEqual(set(frame.repetition), {"rep_001"})
        with self.assertRaisesRegex(ValueError, "중복"):
            namespace["paired_rows"](rows + [rows[0]])

    def test_fingerprint_order_is_stable_and_content_changes_invalidate(self):
        fingerprint = namespace["pair_fingerprint"]
        first = dict(reference={"config": "a", "calls": "b"}, nh={"config": "c", "calls": "d"})
        reordered = dict(nh={"calls": "d", "config": "c"}, reference={"calls": "b", "config": "a"})
        self.assertEqual(fingerprint(first), fingerprint(reordered))
        reordered["reference"]["calls"] = "changed"
        self.assertNotEqual(fingerprint(first), fingerprint(reordered))


if __name__ == "__main__":
    unittest.main()
