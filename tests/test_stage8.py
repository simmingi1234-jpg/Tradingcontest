from pathlib import Path
import unittest


class DocumentationTest(unittest.TestCase):
    def test_reports_and_guide_present(self):
        root = Path(__file__).resolve().parents[1]
        for name in ("STRATEGY_REPORT.md", "CONTEST_STRATEGY_DRAFT.md",
                     "OPERATING_GUIDE.md", "NEXT_STEPS.md"):
            with self.subTest(name=name):
                self.assertTrue((root / name).read_text(encoding="utf-8").startswith("# "))
        guide = (root / "OPERATING_GUIDE.md").read_text(encoding="utf-8")
        for mode in ("TEST", "BACKTEST", "DRY_RUN", "PAPER_TRADE"):
            self.assertIn(mode, guide)
