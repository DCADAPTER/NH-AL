"""Record and render BNN epistemic uncertainty maps during an AL-BNN-PDD run."""
from pathlib import Path
import json

import numpy as np


class BNNUncertaintyAnimation:
    """Capture fitted-model uncertainty frames and save a cumulative-selection HTML animation."""

    def __init__(self, output_path, initial_points, config, domain_bound):
        self.output_path = Path(output_path)
        self.initial_points = np.asarray(initial_points, dtype=float)
        if self.initial_points.size == 0:
            self.initial_points = np.empty((0, 2), dtype=float)
        if self.initial_points.ndim != 2 or self.initial_points.shape[1] != 2:
            raise ValueError("initial_points must have shape (n, 2)")
        if not np.isfinite(self.initial_points).all():
            raise ValueError("initial_points must be finite")

        self.frame_step = int(config.get("frame_step", 5))
        self.grid_size = int(config.get("grid_size", 110))
        self.interval_ms = int(config.get("interval_ms", 140))
        self.domain_bound = float(domain_bound)
        if self.frame_step < 1 or self.grid_size < 2 or self.interval_ms < 1:
            raise ValueError("frame_step, grid_size, and interval_ms must be positive")
        if not np.isfinite(self.domain_bound) or self.domain_bound <= 0:
            raise ValueError("domain_bound must be finite and positive")

        axis = np.linspace(-self.domain_bound, self.domain_bound, self.grid_size)
        grid_x, grid_y = np.meshgrid(axis, axis)
        self.grid_points = np.column_stack((grid_x.ravel(), grid_y.ravel()))
        self.frames = []

    def capture(self, iteration, model, selected_points, new_points=(), force=False):
        """Capture a model's epistemic standard deviation when the configured cadence is met."""
        iteration = int(iteration)
        if iteration < 0:
            raise ValueError("iteration must be nonnegative")
        if not force and iteration % self.frame_step:
            return False

        points = np.asarray(selected_points, dtype=float)
        if points.size == 0:
            points = np.empty((0, 2), dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError("selected_points must have shape (n, 2) and be finite")
        newest = np.asarray(new_points, dtype=float)
        if newest.size == 0:
            newest = np.empty((0, 2), dtype=float)
        if newest.ndim != 2 or newest.shape[1] != 2 or not np.isfinite(newest).all():
            raise ValueError("new_points must have shape (n, 2) and be finite")

        _, variance = model.predict_moments(self.grid_points)
        variance = np.asarray(variance, dtype=float)
        if variance.shape != (len(self.grid_points),) or not np.isfinite(variance).all():
            raise ValueError("model.predict_moments must return finite variance for every grid point")
        std = np.sqrt(np.maximum(variance, 0.0)).reshape(self.grid_size, self.grid_size)
        frame = {
            "iteration": iteration,
            "std": std,
            "selected": points.copy(),
            "new": newest.copy(),
        }
        if self.frames and self.frames[-1]["iteration"] == iteration:
            self.frames[-1] = frame
        else:
            self.frames.append(frame)
        return True

    def save(self):
        """Render captured frames to a self-contained HTML file."""
        if not self.frames:
            raise RuntimeError("No uncertainty frames were captured")

        import matplotlib.pyplot as plt
        from IPython.display import HTML
        from matplotlib.animation import FuncAnimation
        from matplotlib.lines import Line2D

        all_std = np.concatenate([frame["std"].ravel() for frame in self.frames])
        vmax = max(float(np.quantile(all_std, 0.995)), 1e-8)
        bound = self.domain_bound
        plt.rcParams["animation.embed_limit"] = 50.0
        fig, ax = plt.subplots(figsize=(7, 6), dpi=80, constrained_layout=True)
        heatmap = ax.imshow(
            self.frames[0]["std"], origin="lower",
            extent=(-bound, bound, -bound, bound), cmap="magma",
            vmin=0.0, vmax=vmax, interpolation="bilinear", aspect="equal",
        )
        fig.colorbar(heatmap, ax=ax, label="BNN epistemic predictive std")
        ax.scatter(
            self.initial_points[:, 0], self.initial_points[:, 1],
            marker="X", s=78, c="#202020", edgecolors="white",
            linewidths=0.8, zorder=4,
        )
        selected_artist = ax.scatter(
            [], [], s=38, c="#39d6c2", edgecolors="white",
            linewidths=0.45, zorder=5,
        )
        latest_artist = ax.scatter(
            [], [], marker="*", s=210, c="#ffd400",
            edgecolors="#171717", linewidths=0.9, zorder=6,
        )
        for boundary in (-bound, bound):
            ax.axvline(boundary, color="white", linestyle="--", linewidth=0.8, alpha=0.8)
            ax.axhline(boundary, color="white", linestyle="--", linewidth=0.8, alpha=0.8)
        ax.set(
            xlim=(-bound, bound), ylim=(-bound, bound),
            xlabel="$x_1$", ylabel="$x_2$",
        )
        ax.set_aspect("equal", adjustable="box")
        ax.legend(
            handles=[
                Line2D([0], [0], marker="X", linestyle="", color="#202020",
                       markeredgecolor="white", markersize=9, label="Initial design"),
                Line2D([0], [0], marker="o", linestyle="", color="#39d6c2",
                       markeredgecolor="white", markersize=7, label="Selected (cumulative)"),
                Line2D([0], [0], marker="*", linestyle="", color="#ffd400",
                       markeredgecolor="#171717", markersize=13, label="New selection"),
            ],
            loc="upper right", framealpha=0.95,
        )

        def update(frame_index):
            frame = self.frames[frame_index]
            heatmap.set_data(frame["std"])
            selected_artist.set_offsets(frame["selected"])
            latest_artist.set_offsets(frame["new"])
            ax.set_title(
                f"BNN uncertainty | model iteration: {frame['iteration']} "
                f"| selected points: {len(frame['selected'])}"
            )
            return heatmap, selected_artist, latest_artist

        animation = FuncAnimation(
            fig, update, frames=len(self.frames), interval=self.interval_ms,
            blit=False, repeat=True, cache_frame_data=False,
        )
        plt.close(fig)
        html = HTML(animation.to_jshtml())
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text(html.data, encoding="utf-8")
        return self.output_path


def render_run_uncertainty_animation(run_dir, frame_step=5, grid_size=110, interval_ms=140):
    """Reconstruct logged BNN snapshots and render an animation for an existing run."""
    from metamodels import create_metamodel

    if any(isinstance(value, bool) or int(value) != value or value < 1
           for value in (frame_step, grid_size, interval_ms)):
        raise ValueError("frame_step, grid_size, and interval_ms must be positive integers")
    run_dir = Path(run_dir).expanduser().resolve()
    required = ("effective_config.json", "evaluation.jsonl", "g_calls.jsonl", "selection.jsonl")
    missing = [name for name in required if not (run_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing run files in {run_dir}: {missing}")

    def read_json_lines(path):
        rows = []
        with path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path.name}:{line_number} JSON parsing failed") from error
        return rows

    with (run_dir / "effective_config.json").open(encoding="utf-8") as file:
        run_config = json.load(file)
    evaluations = read_json_lines(run_dir / "evaluation.jsonl")
    selections = read_json_lines(run_dir / "selection.jsonl")
    calls = [
        row for row in read_json_lines(run_dir / "g_calls.jsonl")
        if row.get("status") == "ok"
    ]
    if not evaluations or not selections:
        raise ValueError(f"Run logs contain no evaluation or selection records: {run_dir}")

    frame_evaluations = evaluations[::int(frame_step)]
    if frame_evaluations[-1]["iteration"] != evaluations[-1]["iteration"]:
        frame_evaluations.append(evaluations[-1])

    initial_points = np.empty((0, 2), dtype=float)
    initial_path = run_dir / "initial_design.json"
    if initial_path.is_file():
        with initial_path.open(encoding="utf-8") as file:
            initial_record = json.load(file)
        if "X" in initial_record:
            initial_points = np.asarray(initial_record["X"], dtype=float)

    problem_cfg = run_config.get("problem", {})
    domain_bound = problem_cfg.get("truncation_sigma") or problem_cfg.get("search_bound")
    if domain_bound is None or not np.isfinite(float(domain_bound)):
        raise ValueError("Run configuration must define a finite truncation_sigma or search_bound")

    recorder = BNNUncertaintyAnimation(
        run_dir / "uncertainty_animation.html",
        initial_points,
        {"frame_step": frame_step, "grid_size": grid_size, "interval_ms": interval_ms},
        domain_bound,
    )
    for evaluation in frame_evaluations:
        iteration = int(evaluation["iteration"])
        n_train = int(evaluation["training_log"]["n_samples"])
        if n_train < 2 or len(calls) < n_train:
            raise ValueError(f"Iteration {iteration} has insufficient logged training observations")
        X_train = np.asarray([row["x"] for row in calls[:n_train]], dtype=float)
        y_train = np.asarray([row["y"] for row in calls[:n_train]], dtype=float)
        model = create_metamodel(run_config["metamodel"])
        model.fit(X_train, y_train)

        iteration_selections = [
            row for row in selections if int(row["iteration"]) <= iteration
        ]
        selected_points = []
        for row in iteration_selections:
            points = row.get("x_selected_batch")
            if points is None:
                point = row.get("x_selected")
                points = [] if point is None else [point]
            selected_points.extend(points)
        current_selection = next(
            (row for row in iteration_selections if int(row["iteration"]) == iteration),
            None,
        )
        newest = []
        if current_selection is not None:
            newest = current_selection.get("x_selected_batch")
            if newest is None:
                point = current_selection.get("x_selected")
                newest = [] if point is None else [point]

        expected_snapshot = evaluation.get("model_snapshot")
        if expected_snapshot and model.snapshot != expected_snapshot:
            raise RuntimeError(
                f"Recreated BNN snapshot mismatch at iteration {iteration}: "
                f"{model.snapshot} != {expected_snapshot}"
            )
        recorder.capture(iteration, model, selected_points, newest, force=True)
    return recorder.save()
