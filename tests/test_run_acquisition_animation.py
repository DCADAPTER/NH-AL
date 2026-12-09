"""Tests for true-field and run-driven acquisition animation data."""
import json
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from g import Problem
from metamodels import create_metamodel
from run_acquisition_animation import (
    iter_run_acquisition_frames,
    render_run_acquisition_animation,
    render_run_acquisition_videos,
    true_field_grid,
)


class RunAcquisitionAnimationTests(unittest.TestCase):
    def _write_citation_bnn_run(self, run_dir):
        problem_config = {
            "factory": "g:Problem",
            "type": "rastrigin",
            "dimension": 2,
            "truncation_sigma": 2.0,
        }
        model_config = {
            "factory": "metamodels.bnn_citation:BayesianNeuralNetwork",
            "initial_epochs": 2,
            "adaptive_epochs": 2,
            "posterior_samples": 8,
            "prediction_batch_size": 16,
            "training_batch_size": 4,
            "hidden_dim1": 5,
            "hidden_dim2": 4,
            "pdd_sobol_size": 8,
            "hyperparameter_search": {"enabled": False},
            "seed": 91,
        }
        acquisition_config = {
            "factory": "adaptive:BNNUncertaintyAcquisition",
            "type": "BNN_STD",
            "direction": "max",
        }
        config = {
            "problem": problem_config,
            "metamodel": model_config,
            "acquisition": acquisition_config,
        }
        (run_dir / "effective_config.json").write_text(
            json.dumps(config), encoding="utf-8"
        )

        problem = Problem(problem_config)
        X = np.asarray([
            [-1.0, -0.5],
            [0.2, 0.8],
            [1.1, -0.3],
            [-0.4, 1.2],
            [0.6, -1.0],
        ])
        Y = np.asarray([problem.g(point.tolist()) for point in X])
        model = create_metamodel(model_config)
        evaluation_rows = []
        for iteration, count in enumerate((4, 5)):
            model.fit(X[:count], Y[:count])
            evaluation_rows.append({
                "iteration": iteration,
                "n_true_calls": count,
                "model_snapshot": model.snapshot,
                "training_log": dict(model.training_log),
            })

        with (run_dir / "evaluation.jsonl").open("w", encoding="utf-8") as file:
            for row in evaluation_rows:
                file.write(json.dumps(row) + "\n")
        with (run_dir / "g_calls.jsonl").open("w", encoding="utf-8") as file:
            for index, (point, response) in enumerate(zip(X, Y), start=1):
                file.write(json.dumps({
                    "status": "ok",
                    "x": point.tolist(),
                    "y": float(response),
                    "cumulative_calls": index,
                }) + "\n")
        with (run_dir / "selection.jsonl").open("w", encoding="utf-8") as file:
            for iteration, index in enumerate((4,)):
                point = X[index].tolist()
                file.write(json.dumps({
                    "iteration": iteration,
                    "x_selected_batch": [point],
                }) + "\n")
        (run_dir / "initial_design.json").write_text(
            json.dumps({"X": X[:4].tolist()}), encoding="utf-8"
        )
        return X

    def test_true_field_grid_uses_run_problem_and_draws_zero_crossing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir)
            self._write_citation_bnn_run(run_dir)
            grid_x, grid_y, field, bound, problem = true_field_grid(
                run_dir, grid_size=41
            )

        self.assertEqual(problem.kind, "rastrigin")
        self.assertEqual(bound, 2.0)
        self.assertEqual(field.shape, (41, 41))
        self.assertTrue(np.isfinite(field).all())
        self.assertLessEqual(float(field.min()), 0.0)
        self.assertGreaterEqual(float(field.max()), 0.0)
        self.assertEqual(grid_x.shape, grid_y.shape)

    def test_frames_retrain_sequentially_and_use_configured_acquisition(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir)
            self._write_citation_bnn_run(run_dir)
            frames = list(iter_run_acquisition_frames(
                run_dir, frame_step=1, grid_size=16
            ))
            self.assertEqual([frame["iteration"] for frame in frames], [0, 1])
            self.assertTrue(all(frame["snapshot_matches"] for frame in frames))
            self.assertTrue(all(frame["acquisition_name"] == "BNN_STD" for frame in frames))
            self.assertTrue(all(frame["acquisition_values"].shape == (16, 16) for frame in frames))
            self.assertTrue(all(frame["response_values"].shape == (16, 16) for frame in frames))
            self.assertEqual(len(frames[0]["selected_points"]), 1)
            self.assertEqual(len(frames[1]["selected_points"]), 1)
            self.assertTrue(np.isfinite(frames[1]["acquisition_values"]).all())
            self.assertTrue(np.isfinite(frames[1]["response_values"]).all())

            with (run_dir / "evaluation.jsonl").open(encoding="utf-8") as file:
                first_evaluation = file.readline()
            (run_dir / "evaluation.jsonl").write_text(
                first_evaluation, encoding="utf-8"
            )
            output = render_run_acquisition_animation(
                run_dir,
                frame_step=1,
                grid_size=12,
                interval_ms=50,
                plot_style={
                    "title_fontsize": 16,
                    "label_fontsize": 13,
                    "tick_fontsize": 9,
                    "legend_fontsize": 8,
                    "colorbar_fontsize": 10,
                },
            )
            self.assertTrue(output.is_file())
            self.assertGreater(output.stat().st_size, 1000)
            self.assertNotIn("data:image/png;base64", output.read_text(encoding="utf-8"))
            self.assertEqual(len(list((run_dir / "acquisition_animation_frames").glob("*.png"))), 1)

    @unittest.skipUnless(importlib.util.find_spec("imageio_ffmpeg"), "MP4 encoder unavailable")
    def test_separate_mp4_videos(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir)
            self._write_citation_bnn_run(run_dir)
            videos = render_run_acquisition_videos(run_dir, grid_size=12, interval_ms=100)
            self.assertEqual(set(videos), {"acquisition", "surrogate_mean"})
            for video in videos.values():
                self.assertTrue(video.is_file())
                self.assertGreater(video.stat().st_size, 1000)
                self.assertEqual(video.read_bytes()[4:8], b"ftyp")


if __name__ == "__main__":
    unittest.main()
