"""Verify the public profile selection contract without loading GPU dependencies."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_inference
import package_submission


class ProfileSelectionTests(unittest.TestCase):
    def test_inference_defaults_to_original(self):
        args = run_inference.build_parser().parse_args(["--data-dir", "audio"])
        self.assertEqual(args.source_profile, "original-3378")

    def test_packaging_defaults_to_original(self):
        self.assertEqual(package_submission.build_parser().parse_args([]).source_profile, "original-3378")

    def test_inference_rebuilt_is_explicit(self):
        args = run_inference.build_parser().parse_args([
            "--data-dir", "audio", "--source-profile", "reconstructed", "--model-manifest", "rebuilt.json"])
        self.assertEqual(args.source_profile, "reconstructed")
        self.assertEqual(args.model_manifest, Path("rebuilt.json"))

    def test_packaging_rebuilt_is_explicit(self):
        args = package_submission.build_parser().parse_args([
            "--source-profile", "reconstructed", "--model-manifest", "rebuilt.json"])
        self.assertEqual(args.source_profile, "reconstructed")
        self.assertEqual(args.model_manifest, Path("rebuilt.json"))


if __name__ == "__main__":
    unittest.main()
