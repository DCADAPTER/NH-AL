import nbformat
from nbclient import NotebookClient
from pathlib import Path
import time

nb_path = Path("notebooks/Analyze_bootstrap.ipynb")
nb = nbformat.read(nb_path, as_version=4)

# Tighten top title + subtitle spacing in Cell 12
c12 = nb.cells[12].source
old_12 = '''        ax.set_title(f"Positive favors NH | B={N_RESAMPLES:,}, {CI_METHOD} | pointwise, no multiplicity correction", fontsize=FONT_SIZE_SUBTITLE, color="#444444", pad=8)
        ax.grid(axis="x", alpha=GRID_ALPHA)
        fig.suptitle(f"{problem_label(problem)} — {METRIC_LABELS[metric]} | actual final calls | {CONFIDENCE:.0%} paired bootstrap CI", fontsize=FONT_SIZE_TITLE, y=0.98)
        fig.tight_layout(rect=(0, 0, 1, 0.94))'''

new_12 = '''        ax.set_title(f"Positive favors NH | B={N_RESAMPLES:,}, {CI_METHOD} | pointwise, no multiplicity correction", fontsize=FONT_SIZE_SUBTITLE, color="#444444", pad=8)
        ax.text(0.5, 1.08, f"{problem_label(problem)} — {METRIC_LABELS[metric]} | actual final calls | {CONFIDENCE:.0%} paired bootstrap CI",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=FONT_SIZE_TITLE)
        ax.grid(axis="x", alpha=GRID_ALPHA)
        fig.tight_layout()'''

assert old_12 in c12, "Cell 12 target not found"
nb.cells[12].source = c12.replace(old_12, new_12, 1)

# Tighten top title + subtitle spacing in Cell 14
c14 = nb.cells[14].source
old_14 = '''            ax.set_title("Positive favors NH; observed run pairs and n vary by checkpoint", fontsize=FONT_SIZE_SUBTITLE, color="#444444", pad=8)
            ax.grid(alpha=GRID_ALPHA)
            ax.legend(fontsize=FONT_SIZE_LEGEND)
            fig.suptitle(f"{problem_label(problem)} — {METRIC_LABELS[metric]} | pointwise {CONFIDENCE:.0%} paired bootstrap CI", fontsize=FONT_SIZE_TITLE, y=0.98)
            fig.tight_layout(rect=(0, 0, 1, 0.94))'''

new_14 = '''            ax.set_title("Positive favors NH; observed run pairs and n vary by checkpoint", fontsize=FONT_SIZE_SUBTITLE, color="#444444", pad=8)
            ax.text(0.5, 1.08, f"{problem_label(problem)} — {METRIC_LABELS[metric]} | pointwise {CONFIDENCE:.0%} paired bootstrap CI",
                    transform=ax.transAxes, ha="center", va="bottom", fontsize=FONT_SIZE_TITLE)
            ax.grid(alpha=GRID_ALPHA)
            ax.legend(fontsize=FONT_SIZE_LEGEND)
            fig.tight_layout()'''

assert old_14 in c14, "Cell 14 target not found"
nb.cells[14].source = c14.replace(old_14, new_14, 1)

nbformat.write(nb, nb_path)
t0 = time.time()
client = NotebookClient(nb, timeout=600, kernel_name="python3")
client.execute()
nbformat.write(nb, nb_path)
print(f"Polished and re-executed Analyze_bootstrap.ipynb in {time.time() - t0:.2f}s!")
