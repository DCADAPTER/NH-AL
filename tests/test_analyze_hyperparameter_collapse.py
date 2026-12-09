import unittest
from pathlib import Path
import nbformat
import pandas as pd


class TestAnalyzeHyperparameterCollapse(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parent.parent
        self.nb_path = self.root / "notebooks" / "Analyze_hyperparameter_collapse.ipynb"
        self.artifacts_dir = self.root / "artifacts" / "analyze" / "collapse"

    def test_notebook_exists_and_valid(self):
        self.assertTrue(self.nb_path.is_file(), "Notebook file must exist.")
        with open(self.nb_path, "r", encoding="utf-8") as f:
            nb = nbformat.read(f, as_version=4)
        self.assertGreaterEqual(len(nb.cells), 8, "Notebook must contain all required cells.")

    def test_artifacts_exist(self):
        expected_files = [
            "collapse_summary_table.csv",
            "collapse_per_run.csv",
            "fig1_trajectory_collapse.png",
            "fig2_method_comparison.png",
            "fig3_spatial_collapse.png",
            "fig4_impact_on_budget.png",
        ]
        for name in expected_files:
            file_path = self.artifacts_dir / name
            self.assertTrue(file_path.is_file(), f"Artifact {name} must exist.")

    def test_statistical_findings(self):
        summary_csv = self.artifacts_dir / "collapse_summary_table.csv"
        self.assertTrue(summary_csv.is_file())
        df = pd.read_csv(summary_csv)
        
        # Verify C2 NH has high collapse rate (> 90%)
        c2_nh = df[(df["method"] == "AK-MCS-C2") & (df["mode"] == "nh")]
        self.assertFalse(c2_nh.empty)
        self.assertGreater(c2_nh["collapse_rate"].iloc[0], 90.0)
        self.assertGreater(c2_nh["mean_collapsed_calls"].iloc[0], 35.0)

        # Verify U function has low wasted calls (< 1 call)
        u_nh = df[(df["method"] == "AK-MCS-U") & (df["mode"] == "nh")]
        self.assertFalse(u_nh.empty)
        self.assertLess(u_nh["mean_collapsed_calls"].iloc[0], 1.0)


if __name__ == "__main__":
    unittest.main()
