import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from backend.artifact_bundle import required_files, unpack


class ArtifactBundleTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.archive = self.root / "bundle.zip"
        self.destination = self.root / "release"
        self.metadata = {"selected": "xgboost"}

    def write_bundle(self, names):
        with ZipFile(self.archive, "w") as archive:
            for name in sorted(names):
                contents = json.dumps(self.metadata) if name == "experiment.json" else "fixture"
                archive.writestr(name, contents)
        return hashlib.sha256(self.archive.read_bytes()).hexdigest()

    def test_selected_model_artifacts_are_extracted(self):
        for model, point in [("xgboost", "point.joblib"), ("catboost", "point.cbm")]:
            with self.subTest(model=model):
                self.metadata["selected"] = model
                expected = required_files(self.metadata)
                destination = self.root / model
                unpack(self.archive, self.write_bundle(expected), destination)
                self.assertEqual({path.name for path in destination.iterdir()}, expected)
                self.assertTrue((destination / point).is_file())

    def test_wrong_digest_leaves_no_output(self):
        self.write_bundle(required_files(self.metadata))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            unpack(self.archive, "0" * 64, self.destination)
        self.assertFalse(self.destination.exists())

    def test_incomplete_and_unexpected_entries_are_rejected(self):
        expected = required_files(self.metadata)
        for names in [expected - {"point.joblib"}, expected | {"../outside.csv"}]:
            with self.subTest(names=names):
                with self.assertRaisesRegex(ValueError, "Unexpected bundle contents"):
                    unpack(self.archive, self.write_bundle(names), self.destination)
                self.assertFalse(self.destination.exists())
                self.assertFalse((self.root / "outside.csv").exists())
