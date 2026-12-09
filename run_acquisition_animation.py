"""Recreate and animate acquisition fields and decision boundaries from a run."""
import importlib
import json
import math
import subprocess
import warnings
from pathlib import Path

import numpy as np


def _read_json_lines(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _create_component(spec, *args):
    factory = spec.get("factory")
    if not isinstance(factory, str) or factory.count(":") != 1:
        raise ValueError("Run component configuration requires a module:class factory")
    module_name, class_name = factory.split(":")
    component_class = getattr(importlib.import_module(module_name), class_name)
    return component_class(*args)


def load_run_config(run_dir):
    """Load a run's effective configuration and validate its core input files."""
    run_dir = Path(run_dir).expanduser().resolve()
    required = ("effective_config.json", "evaluation.jsonl", "g_calls.jsonl")
    missing = [name for name in required if not (run_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing run files in {run_dir}: {missing}")
    with (run_dir / "effective_config.json").open(encoding="utf-8") as file:
        config = json.load(file)
    return run_dir, config


def _plot_bound(problem_config, points, plot_bound=None):
    if plot_bound is not None:
        bound = float(plot_bound)
    else:
        bound = problem_config.get("truncation_sigma")
        if bound is None:
            bound = problem_config.get("search_bound")
        if bound is None or not math.isfinite(float(bound)):
            bound = 4.0
            if len(points):
                observed_extent = float(np.max(np.abs(points)))
                bound = max(bound, observed_extent * 1.05)
        bound = float(bound)
    if not math.isfinite(bound) or bound <= 0:
        raise ValueError("The animation plot bound must be finite and positive")
    return bound


def _grid(bound, grid_size):
    if isinstance(grid_size, bool) or int(grid_size) != grid_size or grid_size < 2:
        raise ValueError("grid_size must be an integer >= 2")
    axis = np.linspace(-bound, bound, int(grid_size))
    grid_x, grid_y = np.meshgrid(axis, axis)
    points = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    return axis, grid_x, grid_y, points


def _plot_style(style):
    defaults = {
        "true_figure_size": (8, 6),
        "animation_figure_size": (13, 5.5),
        "figure_dpi": 100,
        "title_fontsize": 14,
        "suptitle_fontsize": 15,
        "label_fontsize": 12,
        "tick_fontsize": 10,
        "legend_fontsize": 10,
        "colorbar_fontsize": 11,
    }
    if style is None:
        return defaults
    unknown = set(style) - set(defaults)
    if unknown:
        raise ValueError(f"Unknown plot style options: {sorted(unknown)}")
    result = {**defaults, **style}
    for key in (
        "figure_dpi", "title_fontsize", "suptitle_fontsize", "label_fontsize",
        "tick_fontsize", "legend_fontsize", "colorbar_fontsize",
    ):
        value = result[key]
        if isinstance(value, bool) or not math.isfinite(float(value)) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")
        result[key] = float(value)
    for key in ("true_figure_size", "animation_figure_size"):
        size = tuple(result[key])
        if len(size) != 2 or any(
            isinstance(value, bool) or not math.isfinite(float(value)) or value <= 0
            for value in size
        ):
            raise ValueError(f"{key} must contain two finite positive values")
        result[key] = tuple(float(value) for value in size)
    return result


def true_field_grid(run_dir, grid_size=180, plot_bound=None):
    """Return the configured 2D true field and its zero-boundary grid."""
    run_dir, config = load_run_config(run_dir)
    problem_config = config.get("problem")
    if not isinstance(problem_config, dict):
        raise ValueError("Run configuration must define a problem mapping")
    problem = _create_component(problem_config, problem_config)
    if problem.d != 2:
        raise ValueError(f"2D field plotting requires dimension=2; run has {problem.d}")

    calls_path = run_dir / "g_calls.jsonl"
    calls = [
        row for row in _read_json_lines(calls_path)
        if row.get("status") == "ok"
    ]
    observed = np.asarray([row["x"] for row in calls], dtype=float)
    bound = _plot_bound(problem_config, observed, plot_bound)
    _, grid_x, grid_y, points = _grid(bound, grid_size)
    values = np.asarray([problem.g(point.tolist()) for point in points], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("The configured true problem returned non-finite field values")
    return grid_x, grid_y, values.reshape(grid_x.shape), bound, problem


def _model_response_field(model, points):
    capabilities = getattr(model, "capabilities", frozenset())
    if "mean" in capabilities:
        if callable(getattr(model, "predict_moments", None)):
            mean, _ = model.predict_moments(points)
            values = np.asarray(mean, dtype=float)
        else:
            values = np.asarray([
                model.predict(point).require("mean") for point in points
            ], dtype=float)
        label = "Surrogate mean response"
    elif "decision_function" in capabilities:
        if callable(getattr(model, "predict_decision_function", None)):
            values = np.asarray(model.predict_decision_function(points), dtype=float)
        else:
            values = np.asarray([
                model.predict(point).require("decision_function")
                for point in points
            ], dtype=float)
        label = "Surrogate decision function"
    else:
        raise ValueError(
            "The run's metamodel must provide mean or decision_function "
            "to plot a decision boundary"
        )
    if values.shape != (len(points),) or not np.isfinite(values).all():
        raise ValueError("The metamodel returned an invalid response field")
    return values, label


def _acquisition_field(config, model, points):
    acquisition_config = config.get("acquisition")
    if not isinstance(acquisition_config, dict):
        raise ValueError("Run configuration must define an acquisition mapping")
    acquisition = _create_component(acquisition_config, model)
    score_many = getattr(acquisition, "score_many", None)
    if callable(score_many):
        values = np.asarray(score_many(points), dtype=float)
    else:
        values = np.asarray([acquisition.score(point) for point in points], dtype=float)
    if values.shape != (len(points),) or not np.isfinite(values).all():
        raise ValueError("The acquisition returned invalid scores")
    return acquisition, values


def iter_run_acquisition_frames(
    run_dir, frame_step=1, grid_size=100, plot_bound=None,
):
    """Yield reconstructed acquisition/decision fields for saved run iterations."""
    from metamodels import create_metamodel

    if isinstance(frame_step, bool) or int(frame_step) != frame_step or frame_step < 1:
        raise ValueError("frame_step must be a positive integer")
    run_dir, config = load_run_config(run_dir)
    required = ("selection.jsonl",)
    missing = [name for name in required if not (run_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing run files in {run_dir}: {missing}")

    evaluations = _read_json_lines(run_dir / "evaluation.jsonl")
    selections = _read_json_lines(run_dir / "selection.jsonl")
    calls = [
        row for row in _read_json_lines(run_dir / "g_calls.jsonl")
        if row.get("status") == "ok"
    ]
    if not evaluations:
        raise ValueError(f"Run has no evaluation records: {run_dir}")
    if not calls:
        raise ValueError(f"Run has no successful true evaluations: {run_dir}")

    initial_points = np.empty((0, 2), dtype=float)
    initial_path = run_dir / "initial_design.json"
    if initial_path.is_file():
        with initial_path.open(encoding="utf-8") as file:
            initial_record = json.load(file)
        if "X" in initial_record:
            initial_points = np.asarray(initial_record["X"], dtype=float)

    all_points = np.asarray([row["x"] for row in calls], dtype=float)
    if all_points.ndim != 2 or all_points.shape[1] != 2:
        raise ValueError("Acquisition animation requires two-dimensional run data")
    problem_config = config.get("problem", {})
    bound = _plot_bound(problem_config, all_points, plot_bound)
    _, grid_x, grid_y, grid_points = _grid(bound, grid_size)

    # Multiple MC expansions can log evaluations for the same model iteration.
    # Keep the last record but refit only once per distinct iteration.
    by_iteration = {}
    for row in evaluations:
        if "iteration" not in row:
            raise ValueError("Every evaluation record must have an iteration")
        by_iteration[int(row["iteration"])] = row
    ordered = [by_iteration[key] for key in sorted(by_iteration)]
    model = create_metamodel(config["metamodel"])
    fitted_count = 0
    frame_number = 0
    for evaluation in ordered:
        iteration = int(evaluation["iteration"])
        training_log = evaluation.get("training_log", {})
        n_train = int(training_log.get("n_samples", evaluation.get("n_true_calls", 0)))
        if n_train < 2 or n_train > len(calls):
            raise ValueError(
                f"Iteration {iteration} has invalid training count {n_train}; "
                f"the run contains {len(calls)} successful calls"
            )
        if n_train < fitted_count:
            raise ValueError("Run evaluation training counts must be nondecreasing")
        if n_train > fitted_count:
            X_train = np.asarray([row["x"] for row in calls[:n_train]], dtype=float)
            y_train = np.asarray([row["y"] for row in calls[:n_train]], dtype=float)
            model.fit(X_train, y_train)
            fitted_count = n_train

        expected_snapshot = evaluation.get("model_snapshot")
        snapshot_matches = not expected_snapshot or model.snapshot == expected_snapshot
        if expected_snapshot and not snapshot_matches:
            warnings.warn(
                f"Recreated snapshot differs at iteration {iteration}; "
                "rendering the sequentially refitted model instead.",
                RuntimeWarning,
                stacklevel=2,
            )

        if frame_number % int(frame_step) == 0 or evaluation is ordered[-1]:
            acquisition, acquisition_values = _acquisition_field(
                config, model, grid_points
            )
            response_values, response_label = _model_response_field(model, grid_points)
            upto = [
                row for row in selections
                if int(row.get("iteration", -1)) <= iteration
            ]
            selected = []
            newest = []
            current_selection = None
            for row in upto:
                batch = row.get("x_selected_batch")
                if batch is None:
                    point = row.get("x_selected")
                    batch = [] if point is None else [point]
                selected.extend(batch)
                if int(row.get("iteration", -1)) == iteration:
                    current_selection = row
            if current_selection is not None:
                newest = current_selection.get("x_selected_batch")
                if newest is None:
                    point = current_selection.get("x_selected")
                    newest = [] if point is None else [point]

            yield {
                "iteration": iteration,
                "acquisition_name": str(
                    config["acquisition"].get("type", type(acquisition).__name__)
                ),
                "acquisition_direction": acquisition.direction,
                "acquisition_values": acquisition_values.reshape(grid_x.shape),
                "response_label": response_label,
                "response_values": response_values.reshape(grid_x.shape),
                "selected_points": np.asarray(selected, dtype=float).reshape(-1, 2),
                "new_points": np.asarray(newest, dtype=float).reshape(-1, 2),
                "initial_points": initial_points.reshape(-1, 2),
                "grid_x": grid_x,
                "grid_y": grid_y,
                "bound": bound,
                "snapshot_matches": snapshot_matches,
            }
        frame_number += 1


def render_run_acquisition_animation(
    run_dir, frame_step=1, grid_size=100, interval_ms=160, plot_bound=None,
    plot_style=None, output_format="html",
):
    """Render HTML with external frames or an MP4 for reference or NH runs."""
    if isinstance(interval_ms, bool) or int(interval_ms) != interval_ms or interval_ms < 1:
        raise ValueError("interval_ms must be a positive integer")
    if output_format not in ("html", "mp4"):
        raise ValueError("output_format must be html or mp4")
    frames = list(iter_run_acquisition_frames(
        run_dir, frame_step=frame_step, grid_size=grid_size,
        plot_bound=plot_bound,
    ))
    if not frames:
        raise RuntimeError("No animation frames could be reconstructed")

    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, HTMLWriter

    style = _plot_style(plot_style)
    acquisition_values = np.concatenate([
        frame["acquisition_values"].ravel() for frame in frames
    ])
    response_values = np.concatenate([
        frame["response_values"].ravel() for frame in frames
    ])
    acq_min, acq_max = float(acquisition_values.min()), float(acquisition_values.max())
    if math.isclose(acq_min, acq_max):
        acq_max = acq_min + 1e-12
    response_limit = max(
        float(np.quantile(np.abs(response_values), 0.99)), 1e-8
    )
    first = frames[0]
    bound = first["bound"]
    extent = (-bound, bound, -bound, bound)
    fig, (ax_acq, ax_boundary) = plt.subplots(
        1, 2, figsize=style["animation_figure_size"],
        dpi=style["figure_dpi"], constrained_layout=True
    )
    acq_image = ax_acq.imshow(
        first["acquisition_values"], origin="lower", extent=extent,
        cmap="magma", vmin=acq_min, vmax=acq_max, interpolation="bilinear",
        aspect="equal",
    )
    acq_colorbar = fig.colorbar(acq_image, ax=ax_acq, label="Acquisition score")
    acq_colorbar.ax.yaxis.label.set_size(style["colorbar_fontsize"])
    acq_colorbar.ax.tick_params(labelsize=style["tick_fontsize"])
    response_image = ax_boundary.imshow(
        first["response_values"], origin="lower", extent=extent,
        cmap="RdBu_r", vmin=-response_limit, vmax=response_limit,
        interpolation="bilinear", aspect="equal",
    )
    response_colorbar = fig.colorbar(
        response_image, ax=ax_boundary, label=first["response_label"]
    )
    response_colorbar.ax.yaxis.label.set_size(style["colorbar_fontsize"])
    response_colorbar.ax.tick_params(labelsize=style["tick_fontsize"])

    point_artists = []
    for axis in (ax_acq, ax_boundary):
        point_artists.append((
            axis.scatter(
                [], [], marker="X", s=38, c="#202020",
                edgecolors="white", linewidths=0.5, label="Initial DOE",
                zorder=4,
            ),
            axis.scatter(
                [], [], s=24, c="#39d6c2", edgecolors="white",
                linewidths=0.35, label="Selected (cumulative)", zorder=5,
            ),
            axis.scatter(
                [], [], marker="*", s=145, c="#ffd400",
                edgecolors="#171717", linewidths=0.8,
                label="Latest selection", zorder=6,
            ),
        ))
        axis.legend(
            loc="upper right", framealpha=0.9,
            fontsize=style["legend_fontsize"],
        )

    contour = None

    def update(index):
        nonlocal contour
        frame = frames[index]
        acq_image.set_data(frame["acquisition_values"])
        response_image.set_data(frame["response_values"])
        if contour is not None:
            contour.remove()
            contour = None
        response_min = float(np.min(frame["response_values"]))
        response_max = float(np.max(frame["response_values"]))
        if response_min <= 0.0 <= response_max:
            contour = ax_boundary.contour(
                frame["grid_x"], frame["grid_y"], frame["response_values"],
                levels=[0.0], colors=["#101010"], linewidths=2.0,
            )
        for artists in point_artists:
            for artist, points in zip(
                artists,
                (
                    frame["initial_points"],
                    frame["selected_points"],
                    frame["new_points"],
                ),
            ):
                artist.set_offsets(points)
        for axis in (ax_acq, ax_boundary):
            axis.set(
                xlim=(-bound, bound), ylim=(-bound, bound),
                xlabel="$x_1$", ylabel="$x_2$",
            )
            axis.xaxis.label.set_size(style["label_fontsize"])
            axis.yaxis.label.set_size(style["label_fontsize"])
            axis.tick_params(
                axis="both", which="major", labelsize=style["tick_fontsize"]
            )
            axis.set_aspect("equal", adjustable="box")
        ax_acq.set_title(
            f"{frame['acquisition_name']} field "
            f"({frame['acquisition_direction']})",
            fontsize=style["title_fontsize"],
        )
        ax_boundary.set_title(
            f"{frame['response_label']} and zero boundary",
            fontsize=style["title_fontsize"],
        )
        fig.suptitle(
            f"Iteration {frame['iteration']} | "
            f"selected: {len(frame['selected_points'])} | "
            f"snapshot match: {frame['snapshot_matches']}",
            fontsize=style["suptitle_fontsize"],
        )
        return acq_image, response_image

    update(0)
    animation = FuncAnimation(
        fig, update, frames=len(frames), interval=int(interval_ms),
        blit=False, repeat=True, cache_frame_data=False,
    )
    output_path = Path(run_dir).expanduser().resolve() / f"acquisition_animation.{output_format}"
    if output_format == "html":
        animation.save(output_path, writer=HTMLWriter(
            fps=1000 / int(interval_ms), embed_frames=False,
        ))
    else:
        import matplotlib as mpl
        from imageio_ffmpeg import get_ffmpeg_exe
        with mpl.rc_context({"animation.ffmpeg_path": get_ffmpeg_exe()}):
            animation.save(output_path, writer=FFMpegWriter(
                fps=1000 / int(interval_ms), codec="libx264",
                extra_args=["-pix_fmt", "yuv420p", "-crf", "20"],
            ))
    plt.close(fig)
    return output_path


def render_run_acquisition_videos(*args, **kwargs):
    """Save separate acquisition and surrogate-response MP4s from one render."""
    combined = render_run_acquisition_animation(*args, **kwargs, output_format="mp4")
    return split_run_acquisition_video(combined)


def split_run_acquisition_video(combined):
    """Crop the two panels of an already rendered animation."""
    from imageio_ffmpeg import get_ffmpeg_exe

    combined = Path(combined)
    _, config = load_run_config(combined.parent)
    acquisition_name = str(config["acquisition"].get("type", "acquisition")).lower()
    if not acquisition_name.isalnum():
        acquisition_name = "acquisition"
    outputs = {}
    for name, filename, x in (("acquisition", f"{acquisition_name}_field.mp4", "0"),
                              ("surrogate_mean", "surrogate_mean_field.mp4", "iw/2")):
        path = combined.with_name(filename)
        subprocess.run([
            get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(combined),
            "-vf", f"crop=iw/2:ih*0.95:{x}:ih*0.05",
            "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
            str(path),
        ], check=True)
        outputs[name] = path
    return outputs
