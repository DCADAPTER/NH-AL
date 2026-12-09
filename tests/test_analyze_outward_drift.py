import unittest
from pathlib import Path
import nbformat
import pandas as pd


class TestAnalyzeOutwardDrift(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parent.parent
        self.nb_path = self.root / "notebooks" / "Analyze_outward_drift.ipynb"
        self.artifacts_dir = self.root / "artifacts" / "analyze" / "outward_drift"

    def test_notebook_exists_and_valid(self):
        self.assertTrue(self.nb_path.is_file(), "Notebook file must exist.")
        with open(self.nb_path, "r", encoding="utf-8") as f:
            nb = nbformat.read(f, as_version=4)
        self.assertGreaterEqual(len(nb.cells), 8, "Notebook must contain all required cells.")

    def test_artifacts_exist(self):
        expected_files = [
            "outward_drift_per_run.csv",
            "outward_drift_summary.csv",
            "outward_drift_clean_vs_collapsed.csv",
            "outward_drift_by_rbin.csv",
            "outward_drift_ssis_lf.csv",
            "fig1_outer_tail_oversampling.png",
            "fig2_periphery_slingshot.png",
            "fig3_spatial_quiver_and_ssis_control.png",
            "fig4_temporal_and_unified_waste.png",
        ]
        for name in expected_files:
            file_path = self.artifacts_dir / name
            self.assertTrue(file_path.is_file(), f"Artifact {name} must exist.")

    def test_outward_drift_findings(self):
        df = pd.read_csv(self.artifacts_dir / "outward_drift_summary.csv")
        c2_nh = df[(df["method"] == "AK-MCS-C2") & (df["mode"] == "nh")].iloc[0]
        c2_ref = df[(df["method"] == "AK-MCS-C2") & (df["mode"] == "reference")].iloc[0]
        u_nh = df[(df["method"] == "AK-MCS-U") & (df["mode"] == "nh")].iloc[0]

        # Variance-based C2 NH pushes >60% of moved points outward and oversamples R>4.0 >2.5x vs Reference
        self.assertGreater(c2_nh["outward_mv_pct"], 60.0)
        self.assertGreater(c2_nh["pct_gt4"], c2_ref["pct_gt4"] * 2.5)
        # Boundary-ratio U NH has much smaller radial drift than C2 NH
        self.assertLess(u_nh["mean_dr_mv"], c2_nh["mean_dr_mv"] * 0.25)

        # Controlled SSIS check: FNEIF > U on outer tail and box hits
        ssis = pd.read_csv(self.artifacts_dir / "outward_drift_ssis_lf.csv").set_index("Learning Function")
        self.assertGreater(ssis.loc["FNEIF", "pct_gt4"], 20.0)
        self.assertLess(ssis.loc["U", "pct_gt4"], 2.0)
        self.assertLess(ssis.loc["U", "box_hit_pct"], 0.5)


if __name__ == "__main__":
    unittest.main()
