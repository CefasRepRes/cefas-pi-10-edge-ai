"""Training-only augmentation settings, sampling, and image transforms."""

from __future__ import annotations

import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_ROOT = REPO_ROOT / "utilityscripts" / "augmentationdata"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MAX_EXTRA_PERCENT = 1000
MIN_SCALE_PERCENT = 10
MAX_SCALE_PERCENT = 300
MAX_ROTATION_DEGREES = 180

Effect = Literal["turbidity", "barcoding"]
TrainingItem = tuple[str, int]


@dataclass(frozen=True)
class AugmentationConfig:
    turbidity_extra_percent: float = 0
    barcoding_extra_percent: float = 0
    max_rotation_degrees: float = 0
    scale_percent_range: tuple[float, float] | None = None
    horizontal_flip: bool = False
    vertical_flip: bool = False

    def __post_init__(self):
        for name, maximum in (
            ("turbidity_extra_percent", MAX_EXTRA_PERCENT),
            ("barcoding_extra_percent", MAX_EXTRA_PERCENT),
            ("max_rotation_degrees", MAX_ROTATION_DEGREES),
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 <= value <= maximum:
                raise ValueError(f"{name} must be a number from 0 to {maximum}.")
        for name in ("horizontal_flip", "vertical_flip"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean.")
        if self.scale_percent_range is not None:
            bounds = self.scale_percent_range
            if (
                not isinstance(bounds, (tuple, list))
                or len(bounds) != 2
                or any(type(value) not in (int, float) for value in bounds)
                or not MIN_SCALE_PERCENT <= bounds[0] <= bounds[1] <= MAX_SCALE_PERCENT
            ):
                raise ValueError(
                    f"Scale must be a minimum and maximum in order, within "
                    f"{MIN_SCALE_PERCENT}% to {MAX_SCALE_PERCENT}%."
                )
            object.__setattr__(self, "scale_percent_range", tuple(bounds))

    @property
    def enabled(self) -> bool:
        return bool(
            self.turbidity_extra_percent or self.barcoding_extra_percent
            or self.max_rotation_degrees or self.scale_percent_range
            or self.horizontal_flip or self.vertical_flip
        )

    def extra_percentages(self) -> dict[Effect, float]:
        return {
            "turbidity": self.turbidity_extra_percent,
            "barcoding": self.barcoding_extra_percent,
        }


@dataclass(frozen=True)
class ExtraImages:
    """Whole-library passes are indexed without storing duplicate entries."""

    originals: list[TrainingItem]
    full_passes: int
    remainder: list[TrainingItem]

    def __len__(self) -> int:
        return self.full_passes * len(self.originals) + len(self.remainder)

    def __getitem__(self, index: int) -> TrainingItem:
        if index < 0:
            index += len(self)
            if index < 0:
                raise IndexError(index)
        full_size = self.full_passes * len(self.originals)
        if index < full_size:
            return self.originals[index % len(self.originals)]
        return self.remainder[index - full_size]


def plan_extra_images(
    items: list[TrainingItem], percent: float, seed: int,
) -> ExtraImages:
    """Allocate the rounded total by class, then sample from originals."""
    full_passes, fraction = divmod(Fraction(str(percent)) / 100, 1)
    if not fraction:
        return ExtraImages(items, full_passes, [])
    by_class: dict[int, list[TrainingItem]] = defaultdict(list)
    for item in items:
        by_class[item[1]].append(item)

    quotas = {label: len(group) * fraction for label, group in by_class.items()}
    counts = {label: int(quota) for label, quota in quotas.items()}
    remaining = int(len(items) * fraction + Fraction(1, 2)) - sum(counts.values())

    rng = random.Random(seed)
    labels = sorted(by_class)
    rng.shuffle(labels)
    # Largest remainders preserve the total without systematically dropping small classes.
    labels.sort(key=lambda label: quotas[label] - counts[label], reverse=True)
    for label in labels[:remaining]:
        counts[label] += 1

    remainder = [item for label in labels for item in rng.sample(by_class[label], counts[label])]
    return ExtraImages(items, full_passes, remainder)


class TrainingAugmenter:
    """Apply geometry before rendering optional imaging artifacts at model resolution."""

    def __init__(
        self, config: AugmentationConfig, image_size: tuple[int, int], effects: set[Effect],
    ):
        self.config = config
        self.image_size = image_size
        self.background_model = None
        self.hsv_profile = None
        if effects:
            from utilityscripts import augment_cleanimages

            if "turbidity" in effects:
                directory = REFERENCE_ROOT / "turbidity"
                paths = augment_cleanimages.find_images(directory)
                if not paths:
                    raise ValueError(f"No turbidity reference images found in {directory}.")
                self.background_model = augment_cleanimages.load_background_model(paths, image_size)
            if "barcoding" in effects:
                directory = REFERENCE_ROOT / "barcoding"
                paths = augment_cleanimages.find_images(directory)
                if not paths:
                    raise ValueError(f"No barcoding reference images found in {directory}.")
                self.hsv_profile = augment_cleanimages.build_hsv_profile(paths)
                if image_size[1] > len(self.hsv_profile):
                    raise ValueError(
                        f"Model image width {image_size[1]} exceeds the barcoding "
                        f"profile length {len(self.hsv_profile)}."
                    )

    def _apply_geometry(self, image: Image.Image) -> Image.Image:
        from PIL import Image, ImageOps

        config = self.config
        if config.horizontal_flip and random.random() < 0.5:
            image = ImageOps.mirror(image)
        if config.vertical_flip and random.random() < 0.5:
            image = ImageOps.flip(image)
        degrees = config.max_rotation_degrees
        angle = random.uniform(-degrees, degrees) if degrees else 0
        scale = random.uniform(*config.scale_percent_range) / 100 if config.scale_percent_range else 1
        if not angle and scale == 1:
            return image

        import cv2
        import numpy as np

        rgb = np.asarray(image)
        width, height = image.size
        matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), angle, scale)
        fill = tuple(np.median(rgb[[0, -1, 0, -1], [0, 0, -1, -1]], axis=0).tolist())
        return Image.fromarray(cv2.warpAffine(rgb, matrix, image.size, borderValue=fill))

    def __call__(self, image: Image.Image, effect: Effect | None = None) -> Image.Image:
        image = self._apply_geometry(image)
        if effect is None:
            return image

        import numpy as np
        from PIL import Image
        from utilityscripts import augment_cleanimages

        height, width = self.image_size
        rgb = np.asarray(image.resize((width, height), Image.Resampling.BILINEAR))
        # PyTorch seeds Python's random module separately in each loader worker.
        rng = np.random.default_rng(random.getrandbits(64))
        if effect == "turbidity" and self.background_model is not None:
            background = augment_cleanimages.generate_turbidity_background(
                self.background_model, rng, augment_colour=True,
            )
            result = augment_cleanimages.apply_multiplicative_turbidity(rgb, background)
        elif effect == "barcoding" and self.hsv_profile is not None:
            segment = augment_cleanimages.choose_profile_segment(self.hsv_profile, width, rng)
            result = augment_cleanimages.apply_hsv_profile(rgb, segment)
        else:
            raise ValueError(f"No reference data loaded for augmentation {effect!r}.")
        return Image.fromarray(result)
