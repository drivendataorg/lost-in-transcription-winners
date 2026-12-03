"""CPU-only failure-path checks for original source and vendor provenance."""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import source_profiles as profiles

class OriginalProfileTests(unittest.TestCase):
    def setUp(self):
        (ROOT / "runs").mkdir(exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(prefix="profile-test-", dir=ROOT / "runs")
        self.root = Path(self.tmp.name).resolve()
        self.assertTrue(self.root.is_relative_to((ROOT / "runs").resolve()))
        for name in ("configs/original_3378_files.json", "assets/original-3378/bundle.zip"):
            dst = self.root / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, dst)
        dst = self.root / "src/historical_inference_3378"
        dst.mkdir(parents=True)
        for src in (ROOT / "src/historical_inference_3378").iterdir():
            if src.is_file():
                shutil.copyfile(src, dst / src.name)
        profiles.ROOT = self.root

    def tearDown(self):
        profiles.ROOT = ROOT
        self.assertTrue(self.root.is_relative_to((ROOT / "runs").resolve()))
        self.tmp.cleanup()

    def test_original_accepted(self):
        self.assertEqual(profiles.original_sources(), self.root / "src/historical_inference_3378")

    def test_changed_source_rejected(self):
        p = self.root / "src/historical_inference_3378/main.py"
        p.write_bytes(p.read_bytes() + b"\n# changed\n")
        with self.assertRaisesRegex(ValueError, "source hash mismatch"):
            profiles.original_sources()

    def test_changed_bundle_rejected(self):
        p = self.root / "assets/original-3378/bundle.zip"
        p.write_bytes(p.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "bundle hash mismatch"):
            profiles.original_sources()

    def test_missing_models_rejected(self):
        with self.assertRaisesRegex(ValueError, "inventory mismatch"):
            profiles.verify_original(self.root / "missing-models")

    def test_vendor_staging_excludes_models(self):
        stage = self.root / "stage"
        stage.mkdir()
        profiles.stage_original_vendor(stage)
        self.assertTrue((stage / "onnx_asr").is_dir())
        self.assertFalse((stage / "models").exists())

if __name__ == "__main__":
    unittest.main()
