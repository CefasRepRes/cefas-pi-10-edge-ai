import json
import os
import random
import sys
import tempfile
import unittest
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "edge-ai"))
from training_augmentation import AugmentationConfig, TrainingAugmenter, plan_extra_images


def examples(*class_sizes):
    return [(f"{label}/{i}.tif", label) for label, size in enumerate(class_sizes) for i in range(size)]


class AugmentationPlanTests(unittest.TestCase):
    def test_fractional_percent_hits_rounded_total_and_preserves_class_proportions(self):
        items = examples(9, 4, 2)
        additions = list(plan_extra_images(items, 25, seed=1337))

        self.assertEqual(len(additions), 4)
        self.assertEqual(Counter(label for _, label in additions), {0: 2, 1: 1, 2: 1})
        self.assertEqual(len(set(additions)), len(additions))
        self.assertTrue(set(additions).issubset(items))
        self.assertEqual(additions, list(plan_extra_images(items, 25, seed=1337)))
        self.assertEqual(len(plan_extra_images(examples(2), 25, seed=1337)), 1)

    def test_large_percentages_reuse_all_originals_before_resampling(self):
        items = examples(9, 4, 2)
        additions = list(plan_extra_images(items, 175, seed=1337))

        self.assertEqual(len(additions), 26)
        self.assertEqual(Counter(label for _, label in additions), {0: 16, 1: 7, 2: 3})
        self.assertEqual(set(additions), set(items))
        self.assertEqual(set(Counter(additions).values()), {1, 2})
        max_plan = plan_extra_images(items, 1000, seed=1337)
        self.assertEqual(len(max_plan), 10 * len(items))
        self.assertEqual(max_plan[-1], items[-1])

    def test_invalid_settings_and_json_scale_range(self):
        self.assertFalse(AugmentationConfig().enabled)
        original = AugmentationConfig(turbidity_extra_percent=25.5, scale_percent_range=(80, 120))
        self.assertEqual(AugmentationConfig(**json.loads(json.dumps(asdict(original)))), original)
        for invalid in (
            {"scale_percent_range": (120, 80)},
            {"scale_percent_range": (0, 100)},
            {"turbidity_extra_percent": float("nan")},
            {"barcoding_extra_percent": -1},
            {"max_rotation_degrees": 181},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                AugmentationConfig(**invalid)


class AugmentationImageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import cv2
            import numpy as np
            from PIL import Image, ImageDraw
        except ModuleNotFoundError as err:
            raise unittest.SkipTest(f"image dependency missing: {err.name}") from err
        cls.np, cls.Image, cls.ImageDraw = np, Image, ImageDraw

    def test_bundled_artifacts_darken_or_preserve_brightness_at_model_resolution(self):
        source = self.Image.new("RGB", (81, 57), (200, 190, 160))
        self.ImageDraw.Draw(source).rectangle((27, 16, 53, 40), fill=(42, 75, 110))
        augmenter = TrainingAugmenter(AugmentationConfig(), (256, 256), {"turbidity", "barcoding"})
        baseline = self.np.asarray(source.resize((256, 256), self.Image.Resampling.BILINEAR))
        random_state = random.getstate()
        try:
            random.seed(1337)
            turbid = self.np.asarray(augmenter(source, "turbidity"))
            barcoded = self.np.asarray(augmenter(source, "barcoding"))
        finally:
            random.setstate(random_state)
        self.assertIs(augmenter(source), source)
        self.assertEqual(turbid.shape, baseline.shape)
        self.assertTrue((turbid <= baseline).all())
        self.assertTrue((turbid < baseline).any())
        self.assertTrue((barcoded != baseline).any())
        self.np.testing.assert_allclose(barcoded.max(axis=2), baseline.max(axis=2), atol=1)

    def test_rotation_rescaling_and_flips_move_the_subject_without_resizing_the_canvas(self):
        source = self.Image.new("RGB", (21, 21), (210, 210, 210))
        self.ImageDraw.Draw(source).rectangle((13, 7, 15, 9), fill=(20, 20, 20))
        options = (
            (AugmentationConfig(max_rotation_degrees=180), (6, 12)),
            (AugmentationConfig(scale_percent_range=(200, 200)), (18, 6)),
            (AugmentationConfig(horizontal_flip=True, vertical_flip=True), (6, 12)),
        )
        for config, marker in options:
            with self.subTest(config=config), patch("random.uniform", side_effect=lambda lo, hi: hi), patch("random.random", return_value=0):
                result = TrainingAugmenter(config, (21, 21), set())(source)
                self.assertEqual(result.size, source.size)
                self.assertEqual(result.getpixel(marker), (20, 20, 20))
                self.assertEqual(source.getpixel(marker), (210, 210, 210))


class TrainerAugmentationTests(unittest.TestCase):
    def test_both_effects_add_only_training_sources_and_report_counts(self):
        try:
            from PIL import Image
            from train import TrainConfig, build_training_dataset, stratified_split
        except ModuleNotFoundError as err:
            if err.name not in {"PIL", "torch", "torchvision", "sklearn"}:
                raise
            self.skipTest(f"trainer dependency missing: {err.name}")

        train, val = stratified_split(examples(8, 4), 0.25, 1337)
        augmenter = Mock(side_effect=lambda img, effect: effect)
        with patch("train.TrainingAugmenter", return_value=augmenter), patch(
            "train.load_image_safe", return_value=Image.new("RGB", (3, 3)),
        ):
            baseline, baseline_report = build_training_dataset(
                train, None, TrainConfig(), AugmentationConfig(), ["large", "small"],
            )
            self.assertEqual(len(baseline), len(train))
            self.assertIsNone(baseline_report)
            self.assertIsNone(baseline.augmenter)
            dataset, report = build_training_dataset(
                train, None, TrainConfig(),
                AugmentationConfig(turbidity_extra_percent=50, barcoding_extra_percent=100),
                ["large", "small"],
            )
            samples = [dataset[i] for i in range(len(dataset))]
        expected = set(train)
        self.assertEqual(len(samples), 23)
        self.assertEqual({(path, label) for _, label, path in samples}, expected)
        self.assertTrue(expected.isdisjoint(val))
        self.assertEqual(Counter(effect for effect, _, _ in samples), {None: 9, "turbidity": 5, "barcoding": 9})
        self.assertEqual(report["added_by_class"], {
            "turbidity": {"large": 3, "small": 2},
            "barcoding": {"large": 6, "small": 3},
        })


class GuiAugmentationTests(unittest.TestCase):
    def test_validation_library_is_optional_and_passed_to_manifest_worker(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        try:
            from PySide6.QtWidgets import QApplication
            from gui import train_tab
        except ModuleNotFoundError as err:
            if err.name not in {"PySide6", "azure", "yaml", "exifread", "requests", "PIL"}:
                raise
            self.skipTest(f"GUI dependency missing: {err.name}")

        self.app = QApplication.instance() or QApplication([])
        tab = train_tab.ModelTrainingTab()
        self.addCleanup(tab.close)
        tab._populate_roots(["training-lib", "validation-lib"])
        tab.roots_list.item(0).setSelected(True)
        self.assertIsNone(tab.validation_library.currentData())

        with patch.object(train_tab, "BlobScanWorker") as worker:
            tab.build_manifest()
            self.assertIsNone(worker.call_args.kwargs["validation_root"])

        tab.validation_library.setCurrentIndex(2)
        with patch.object(train_tab, "BlobScanWorker") as worker:
            tab.build_manifest()
            self.assertEqual(worker.call_args.kwargs["selected_roots"], ["training-lib"])
            self.assertEqual(worker.call_args.kwargs["validation_root"], "validation-lib")

        tab.roots_list.item(1).setSelected(True)
        with patch.object(train_tab, "BlobScanWorker") as worker:
            tab.build_manifest()
            worker.assert_not_called()
        self.assertIn("Deselect it from the training roots", tab.log.toPlainText())

    def test_clicked_settings_are_preserved_in_uploaded_json(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        try:
            from PySide6.QtWidgets import QApplication
            from gui import train_tab
        except ModuleNotFoundError as err:
            if err.name not in {"PySide6", "azure", "yaml", "exifread", "requests", "PIL"}:
                raise
            self.skipTest(f"GUI dependency missing: {err.name}")

        self.app = QApplication.instance() or QApplication([])
        tab = train_tab.ModelTrainingTab()
        self.addCleanup(tab.close)
        self.assertFalse(tab._selected_augmentation().enabled)
        tab.turbidity_extra.setValue(25.5)
        tab.barcoding_extra.setValue(125)
        tab.rotation_degrees.setValue(30)
        tab.enable_rescale.setChecked(True)
        tab.vertical_flip.setChecked(True)
        tab.roots_list.addItem("library")
        tab.roots_list.setCurrentRow(0)
        with patch.object(train_tab, "BlobScanWorker") as worker:
            tab.build_btn.click()
            options = worker.call_args.kwargs
        tab.turbidity_extra.setValue(0)

        with tempfile.TemporaryDirectory() as output_dir:
            scan = train_tab.BlobScanWorker(**(options | {"output_dir": output_dir}))
            container = Mock()
            container.list_blobs.return_value = []
            container.get_blob_client.return_value.download_blob.return_value.readall.return_value = b"{}"
            manifests = []
            scan.result_ready.connect(manifests.append)
            with patch.object(scan, "_make_blob_service_client", return_value=Mock(get_container_client=Mock(return_value=container))):
                scan.run()
            self.assertEqual(len(manifests), 1)
            uploads = {}
            container.upload_blob.side_effect = lambda name, data, **kwargs: uploads.update({name: data.read()})

            def fake_train(cmd, **kwargs):
                Path(cmd[cmd.index("--output") + 1]).write_bytes(b"model")
                return SimpleNamespace(stdout=(), wait=lambda: 0)

            manifest = manifests[0]
            worker = train_tab.ModelTrainWorker(manifest, manifest["outputs"]["run_dir"])
            with patch.object(train_tab.subprocess, "Popen", side_effect=fake_train), patch.object(
                train_tab, "get_blob_service_client", return_value=Mock(get_container_client=Mock(return_value=container)),
            ):
                worker.run()
            uploaded = json.loads(uploads[f"modeltrainsettings{manifest['runid']}.json"])
        self.assertEqual(uploaded["augmentation"], {
            "turbidity_extra_percent": 25.5,
            "barcoding_extra_percent": 125,
            "max_rotation_degrees": 30,
            "scale_percent_range": [80, 120],
            "horizontal_flip": False,
            "vertical_flip": True,
        })


if __name__ == "__main__":
    unittest.main()
