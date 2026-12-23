import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

try:
    from train import (
        calculate_classification_metrics,
        parse_train_config,
        quarter_epoch_checkpoint_steps,
        save_confusion_matrix_artifacts,
        save_per_class_metrics_artifacts,
        save_per_class_metrics_history_csv,
        split_training_validation_items,
    )
except ModuleNotFoundError as exc:
    if exc.name in {"torch", "torchvision", "matplotlib", "sklearn"}:
        raise unittest.SkipTest(f"skipping because dependency missing: {exc.name}") from exc
    raise


def _write_sized_file(directory, filename, size):
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, filename)
    with open(path, "wb") as handle:
        handle.write(b"x" * size)
    return path


class ConfusionMatrixArtifactTests(unittest.TestCase):
    def test_save_confusion_matrix_artifacts(self):
        matrix = [[3, 1], [0, 4]]
        class_labels = ["copepod", "other"]

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "confusion_matrix.csv")
            png_path = os.path.join(tmpdir, "confusion_matrix.png")

            info = save_confusion_matrix_artifacts(matrix, class_labels, csv_path, png_path)

            self.assertEqual(info["csv"], csv_path)
            self.assertEqual(info["png"], png_path)
            self.assertTrue(os.path.exists(csv_path))
            self.assertTrue(os.path.exists(png_path))
            with open(csv_path, "r", encoding="utf-8") as handle:
                self.assertEqual(handle.readline().rstrip(), "true_label,copepod,other")

    def test_save_per_class_metrics_artifacts(self):
        metrics = calculate_classification_metrics(
            [0, 0, 1, 1, 1],
            [0, 1, 1, 1, 0],
            ["copepod", "other"],
        )
        self.assertAlmostEqual(metrics["accuracy"], 0.6)
        self.assertAlmostEqual(metrics["macro_f1"], 7 / 12)
        self.assertEqual(metrics["per_class"][0]["support"], 2)
        self.assertNotIn("weighted_f1", metrics)

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "per_class_metrics.csv")
            png_path = os.path.join(tmpdir, "per_class_metrics.png")
            info = save_per_class_metrics_artifacts(metrics, csv_path, png_path)

            self.assertEqual(
                info,
                {
                    "csv": csv_path,
                    "png": png_path,
                    "pdf": os.path.splitext(png_path)[0] + ".pdf",
                    "svg": os.path.splitext(png_path)[0] + ".svg",
                },
            )
            self.assertTrue(os.path.exists(csv_path))
            self.assertTrue(os.path.exists(png_path))
            self.assertTrue(os.path.exists(info["pdf"]))
            self.assertTrue(os.path.exists(info["svg"]))
            with open(csv_path, "r", encoding="utf-8") as handle:
                self.assertEqual(handle.readline().rstrip(), "class_label,precision,recall,f1,support")

    def test_per_class_metric_plot_uses_logit_scale_lines_for_all_metrics(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        metrics = {
            "per_class": [
                {"class_label": "copepod", "precision": 0.8, "recall": 0.6, "f1": 0.7, "support": 3},
                {"class_label": "other", "precision": 0.25, "recall": 0.5, "f1": 1 / 3, "support": 2},
            ]
        }
        history = [
            {"epoch": 1, "class_label": "copepod", "precision": 0.4, "recall": 0.2, "f1": 0.3, "support": 3},
            {"epoch": 1, "class_label": "other", "precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 2},
            {"epoch": 2, "class_label": "copepod", "precision": 1.0, "recall": 0.4, "f1": 0.6, "support": 3},
            {"epoch": 2, "class_label": "other", "precision": 0.25, "recall": 0.5, "f1": 1 / 3, "support": 2},
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            figures = []
            original_subplots = plt.subplots

            def capture_figure(*args, **kwargs):
                figure, axes = original_subplots(*args, **kwargs)
                figures.append(axes)
                return figure, axes

            with mock.patch.object(plt, "subplots", side_effect=capture_figure):
                save_per_class_metrics_artifacts(
                    metrics,
                    "",
                    os.path.join(tmpdir, "per_class_metrics.png"),
                    history=history,
                    best_epoch=2,
                )

        axes = figures[0]
        self.assertEqual(len(axes), 3)
        self.assertEqual([axis.get_yscale() for axis in axes], ["logit", "logit", "logit"])
        self.assertEqual([axis.get_title() for axis in axes], ["Precision", "Recall", "F1 score"])
        self.assertEqual(axes[0].get_ylabel(), "Per-class metric (logit scale)")
        self.assertEqual(axes[0].yaxis.get_major_formatter()(0.5, None), "50%")
        for axis in axes:
            self.assertEqual(axis.get_ylim(), (0.001, 0.999))
        for axis, class_label, expected in (
            (axes[0], "copepod", [0.4, 0.999]),
            (axes[1], "copepod", [0.2, 0.4]),
            (axes[2], "copepod", [0.3, 0.6]),
            (axes[2], "other", [0.001, 1 / 3]),
        ):
            line = next(line for line in axis.lines if line.get_label() == class_label)
            self.assertEqual(list(line.get_ydata()), expected)

    def test_per_class_metrics_history_is_saved_by_epoch(self):
        history = [
            {"epoch": 1, "class_label": "copepod", "precision": 0.5, "recall": 1.0, "f1": 2 / 3, "support": 2},
            {"epoch": 2, "class_label": "copepod", "precision": 1.0, "recall": 0.5, "f1": 2 / 3, "support": 2},
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "per_class_metrics_history.csv")
            self.assertEqual(save_per_class_metrics_history_csv(history, csv_path), csv_path)
            with open(csv_path, "r", encoding="utf-8") as handle:
                lines = handle.read().splitlines()
            self.assertEqual(lines[0], "epoch,class_label,precision,recall,f1,support")
            self.assertEqual(len(lines), 3)
            self.assertTrue(lines[1].startswith("1,copepod,"))
            self.assertTrue(lines[2].startswith("2,copepod,"))

    def test_early_stopping_defaults_monitor_validation_macro_f1_for_three_epochs(self):
        cfg = parse_train_config({})
        self.assertTrue(cfg.early_stopping_enabled)
        self.assertEqual(cfg.early_stopping_monitor, "val_macro_f1")
        self.assertEqual(cfg.early_stopping_mode, "max")
        self.assertEqual(cfg.early_stopping_patience, 3)

    def test_quarter_epoch_checkpoints_cover_full_epoch(self):
        self.assertEqual(quarter_epoch_checkpoint_steps(100), [25, 50, 75, 100])
        self.assertEqual(quarter_epoch_checkpoint_steps(3), [1, 2, 3])
        self.assertEqual(quarter_epoch_checkpoint_steps(0), [])

    def test_external_validation_uses_disjoint_library_and_requires_known_classes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            training_items = [
                (_write_sized_file(os.path.join(tmpdir, "training"), "train_a.tif", 10), 0),
                (_write_sized_file(os.path.join(tmpdir, "training"), "train_b.tif", 11), 1),
            ]
            validation_items = [
                (_write_sized_file(os.path.join(tmpdir, "validation"), "val_a.tif", 30), 0),
                (_write_sized_file(os.path.join(tmpdir, "validation"), "val_b.tif", 31), 1),
            ]
            items_by_root = {"training": training_items, "validation": validation_items}

            train, validation = split_training_validation_items(
                training_items + validation_items,
                items_by_root,
                ["training"],
                "validation",
                0.2,
                1337,
            )
            self.assertEqual(train, training_items)
            self.assertEqual(validation, validation_items)

            mixed_train, mixed_validation = split_training_validation_items(
                training_items + validation_items,
                items_by_root,
                ["training", "validation"],
                None,
                0.5,
                1337,
            )
            self.assertEqual(len(mixed_train), 2)
            self.assertEqual(len(mixed_validation), 2)
            self.assertTrue(set(mixed_train).isdisjoint(mixed_validation))

            with self.assertRaisesRegex(ValueError, "also selected for training"):
                split_training_validation_items(
                    training_items + validation_items,
                    items_by_root,
                    ["training", "validation"],
                    "validation",
                    0.2,
                    1337,
                )
            unknown_item = (
                _write_sized_file(os.path.join(tmpdir, "validation"), "val_c.tif", 40),
                2,
            )
            with self.assertRaisesRegex(ValueError, "no training examples"):
                split_training_validation_items(
                    training_items + [unknown_item],
                    {"training": training_items, "validation": validation_items + [unknown_item]},
                    ["training"],
                    "validation",
                    0.2,
                    1337,
                )

    def test_external_validation_filters_matching_source_filenames(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            training_items = [
                (_write_sized_file(os.path.join(tmpdir, "training"), "hash_train_a.tif", 10), 0),
                (_write_sized_file(os.path.join(tmpdir, "training"), "hash_train_b.tif", 11), 1),
            ]
            validation_items = [
                (_write_sized_file(os.path.join(tmpdir, "validation"), "hash_val_a.tif", 30), 0),
                (_write_sized_file(os.path.join(tmpdir, "validation"), "hash_val_c.tif", 31), 1),
            ]
            train, validation = split_training_validation_items(
                training_items + validation_items,
                {"training": training_items, "validation": validation_items},
                ["training"],
                "validation",
                0.2,
                1337,
                source_filenames_by_root={
                    "training": ["a.tif", "b.tif"],
                    "validation": ["a.tif", "c.tif"],
                },
            )

            self.assertEqual(train, training_items)
            self.assertEqual(validation, [validation_items[1]])

    def test_external_validation_size_overlap_must_not_exceed_five_percent(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            training_items = [
                (_write_sized_file(os.path.join(tmpdir, "training"), "train_a.tif", 10), 0),
                (_write_sized_file(os.path.join(tmpdir, "training"), "train_b.tif", 11), 1),
            ]
            validation_items = [
                (
                    _write_sized_file(
                        os.path.join(tmpdir, "validation"),
                        f"val_{index}.tif",
                        10 if index == 0 else 100 + index,
                    ),
                    0,
                )
                for index in range(20)
            ]
            items_by_root = {"training": training_items, "validation": validation_items}

            split_training_validation_items(
                training_items + validation_items,
                items_by_root,
                ["training"],
                "validation",
                0.2,
                1337,
            )

            validation_items[1] = (
                _write_sized_file(
                    os.path.join(tmpdir, "validation"),
                    "val_1.tif",
                    10,
                ),
                0,
            )
            with self.assertRaisesRegex(AssertionError, "More than 5%"):
                split_training_validation_items(
                    training_items + validation_items,
                    items_by_root,
                    ["training"],
                    "validation",
                    0.2,
                    1337,
                )

if __name__ == "__main__":
    unittest.main()
