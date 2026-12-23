"""Apply minimum-pixel turbidity and barcoding augmentations to clean images.

The turbidity augmentation performs a per-channel minimum operation between
the complete clean image and a sampled real turbidity image:

    output = minimum(clean_image, turbidity_image)

For every RGB channel at every pixel, the lower value is retained. This is
equivalent to a darken blend mode. The turbidity source can darken the clean
image but cannot brighten it.

No foreground mask, foreground extraction, inpainting, feathering, opacity
map or alpha blending is used.

The turbidity image is centre-cropped to the target aspect ratio and resized
without stretching. Mild optional colour variation is applied to increase
augmentation diversity.

The barcoding output applies a vertical hue/saturation profile learned from
augmentationdata/barcoding. The original HSV value channel is restored, so
barcoding does not intentionally alter brightness.

A summary figure is written to:

    <output-dir>/augmentation_summary.png

Each row shows:

    1. Original clean image
    2. Sampled turbidity image
    3. Per-channel minimum result
    4. Barcoding result

Run from any directory with:

    python augment_cleanimages.py
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parent
SUPPORTED_SUFFIXES = {".png", ".tif", ".tiff"}


@dataclass(frozen=True)
class BackgroundModel:
    """Collection of normalized turbidity source images."""

    images: np.ndarray


def find_images(directory: Path) -> list[Path]:
    """Find supported images recursively in deterministic order."""

    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_SUFFIXES
    )


def read_image(
    path: Path,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Read an 8- or 16-bit image as RGB and return optional alpha."""

    image = cv2.imread(
        str(path),
        cv2.IMREAD_UNCHANGED,
    )

    if image is None:
        raise OSError(f"Could not read image: {path}")

    if image.dtype not in (np.uint8, np.uint16):
        raise ValueError(
            f"Unsupported image data type in {path}: {image.dtype}"
        )

    alpha = None

    if image.ndim == 2:
        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_GRAY2RGB,
        )

    elif image.ndim == 3 and image.shape[2] == 3:
        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB,
        )

    elif image.ndim == 3 and image.shape[2] == 4:
        alpha = image[:, :, 3]

        rgb = cv2.cvtColor(
            image[:, :, :3],
            cv2.COLOR_BGR2RGB,
        )

    else:
        raise ValueError(
            f"Unsupported image shape in {path}: {image.shape}"
        )

    return rgb, alpha


def _resize_rgb(
    image: np.ndarray,
    size: tuple[int, int],
) -> np.ndarray:
    """Resize an RGB image to (height, width)."""

    target_height, target_width = size

    if image.shape[:2] == size:
        return image

    source_height, source_width = image.shape[:2]

    shrinking = (
        source_height >= target_height
        and source_width >= target_width
    )

    interpolation = (
        cv2.INTER_AREA
        if shrinking
        else cv2.INTER_LINEAR
    )

    return cv2.resize(
        image,
        (target_width, target_height),
        interpolation=interpolation,
    )


def _crop_to_size(
    image: np.ndarray,
    size: tuple[int, int],
) -> np.ndarray:
    """Centre-crop to the target aspect ratio, then resize.

    This avoids geometrically stretching the turbidity source.
    """

    target_height, target_width = size
    source_height, source_width = image.shape[:2]

    target_aspect = target_width / target_height
    source_aspect = source_width / source_height

    if source_aspect > target_aspect:
        new_width = max(
            1,
            int(round(source_height * target_aspect)),
        )

        x_start = (source_width - new_width) // 2

        image = image[
            :,
            x_start:x_start + new_width,
        ]

    elif source_aspect < target_aspect:
        new_height = max(
            1,
            int(round(source_width / target_aspect)),
        )

        y_start = (source_height - new_height) // 2

        image = image[
            y_start:y_start + new_height,
            :,
        ]

    return _resize_rgb(image, size)


def load_turbidity_background(
    path: Path,
    size: tuple[int, int],
) -> np.ndarray:
    """Load a complete turbidity source as normalized RGB."""

    rgb, alpha = read_image(path)

    value_range = float(np.iinfo(rgb.dtype).max)

    turbidity = (
        rgb.astype(np.float32)
        / value_range
    )

    if alpha is not None:
        alpha_range = float(np.iinfo(alpha.dtype).max)

        alpha_float = (
            alpha.astype(np.float32)
            / alpha_range
        )

        # A transparent pixel should have no darkening effect.
        #
        # White is neutral under a minimum operation because:
        #
        #     minimum(clean, 1.0) = clean
        turbidity = (
            turbidity * alpha_float[:, :, None]
            + 1.0 * (1.0 - alpha_float[:, :, None])
        )

    turbidity = _crop_to_size(
        turbidity,
        size,
    )

    return np.clip(
        turbidity,
        0,
        1,
    ).astype(np.float32)


def load_background_model(
    paths: list[Path],
    size: tuple[int, int],
) -> BackgroundModel:
    """Load turbidity sources at a common initial size."""

    images: list[np.ndarray] = []
    rejected = 0

    for path in paths:
        try:
            image = load_turbidity_background(
                path,
                size,
            )

            images.append(image)

        except (OSError, ValueError) as error:
            rejected += 1

            print(
                f"Rejected turbidity source {path}: {error}"
            )

    if not images:
        raise ValueError(
            "No usable turbidity backgrounds were found."
        )

    print(
        f"Turbidity sources: {len(images)} accepted, "
        f"{rejected} rejected."
    )

    return BackgroundModel(
        images=np.stack(images).astype(np.float32)
    )


def _rgb_to_lab(
    image: np.ndarray,
) -> np.ndarray:
    """Convert normalized RGB to OpenCV float LAB."""

    return cv2.cvtColor(
        np.clip(
            image,
            0,
            1,
        ).astype(np.float32),
        cv2.COLOR_RGB2LAB,
    )


def _lab_to_rgb(
    image: np.ndarray,
) -> np.ndarray:
    """Convert OpenCV float LAB to normalized RGB."""

    return np.clip(
        cv2.cvtColor(
            image.astype(np.float32),
            cv2.COLOR_LAB2RGB,
        ),
        0,
        1,
    )


def _augment_turbidity_colour(
    image: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply mild source-centred luminance and chroma variation."""

    lab = _rgb_to_lab(image)

    mean = lab.mean(
        axis=(0, 1),
        keepdims=True,
    )

    lab[:, :, 0] = (
        (lab[:, :, 0] - mean[0, 0, 0])
        * rng.uniform(0.92, 1.08)
        + mean[0, 0, 0]
        + rng.normal(0, 3)
    )

    for channel in (1, 2):
        lab[:, :, channel] = (
            (
                lab[:, :, channel]
                - mean[0, 0, channel]
            )
            * rng.uniform(0.975, 1.025)
            + mean[0, 0, channel]
            + np.clip(
                rng.normal(0, 1),
                -2,
                2,
            )
        )

    lab[:, :, 0] = np.clip(
        lab[:, :, 0],
        0,
        100,
    )

    lab[:, :, 1:] = np.clip(
        lab[:, :, 1:],
        -127,
        127,
    )

    return _lab_to_rgb(lab)


def generate_turbidity_background(
    model: BackgroundModel,
    rng: np.random.Generator,
    augment_colour: bool,
) -> np.ndarray:
    """Sample one complete turbidity source."""

    index = int(
        rng.integers(len(model.images))
    )

    sampled = model.images[index].copy()

    if augment_colour:
        sampled = _augment_turbidity_colour(
            sampled,
            rng,
        )

    return np.clip(
        sampled,
        0,
        1,
    ).astype(np.float32)

def apply_multiplicative_turbidity(
    image: np.ndarray,
    turbidity: np.ndarray,
    strength: float = 1,
) -> np.ndarray:
    """Apply turbidity multiplicatively across the complete clean image.

    The turbidity image acts as a spatially varying transmission map:

        effective_turbidity = 1 - strength * (1 - turbidity)
        output = clean * effective_turbidity

    White turbidity pixels have no effect. Darker turbidity pixels reduce the
    clean-image intensity proportionally. This preserves the relative contrast
    of dark organisms better than a per-pixel minimum operation.

    No foreground mask is used.
    """

    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be between 0 and 1")

    if image.shape[:2] != turbidity.shape[:2]:
        turbidity = _crop_to_size(
            turbidity,
            image.shape[:2],
        )

    value_range = float(np.iinfo(image.dtype).max)

    clean_float = (
        image.astype(np.float32)
        / value_range
    )

    turbidity_float = np.clip(
        turbidity.astype(np.float32),
        0.0,
        1.0,
    )

    effective_turbidity = (
        1.0
        - strength * (1.0 - turbidity_float)
    )

    result = clean_float * effective_turbidity

    return np.rint(
        np.clip(result, 0.0, 1.0)
        * value_range
    ).astype(image.dtype)
    
def apply_minimum_turbidity(
    image: np.ndarray,
    turbidity: np.ndarray,
) -> np.ndarray:
    """Take the per-channel minimum of clean and turbidity images.

    Both complete images participate in the operation. No mask is used.

    For each pixel and RGB channel:

        output[y, x, c] = min(clean[y, x, c], turbidity[y, x, c])
    """

    if image.shape[:2] != turbidity.shape[:2]:
        turbidity = _crop_to_size(
            turbidity,
            image.shape[:2],
        )

    value_range = float(
        np.iinfo(image.dtype).max
    )

    clean_float = (
        image.astype(np.float32)
        / value_range
    )

    turbidity_float = np.clip(
        turbidity.astype(np.float32),
        0,
        1,
    )

    result = np.minimum(
        clean_float,
        turbidity_float,
    )

    return np.rint(
        np.clip(result, 0, 1)
        * value_range
    ).astype(image.dtype)


def _rgb_to_hsv_float(
    image: np.ndarray,
) -> np.ndarray:
    """Convert normalized RGB to OpenCV float HSV."""

    return cv2.cvtColor(
        np.clip(
            image,
            0,
            1,
        ).astype(np.float32),
        cv2.COLOR_RGB2HSV,
    )


def _hsv_to_rgb_float(
    image: np.ndarray,
) -> np.ndarray:
    """Convert OpenCV float HSV to normalized RGB."""

    hsv = image.astype(np.float32).copy()

    hsv[:, :, 0] %= 360.0

    hsv[:, :, 1:] = np.clip(
        hsv[:, :, 1:],
        0,
        1,
    )

    return np.clip(
        cv2.cvtColor(
            hsv,
            cv2.COLOR_HSV2RGB,
        ),
        0,
        1,
    )


def _weighted_circular_hue_mean(
    hue: np.ndarray,
    saturation: np.ndarray,
    axis: int,
) -> np.ndarray:
    """Calculate saturation-weighted circular mean hue."""

    radians = np.deg2rad(hue)

    weights = (
        np.clip(
            saturation,
            0,
            1,
        )
        ** 2
    )

    sine = np.sum(
        np.sin(radians) * weights,
        axis=axis,
    )

    cosine = np.sum(
        np.cos(radians) * weights,
        axis=axis,
    )

    total = np.sum(
        weights,
        axis=axis,
    )

    mean = (
        np.rad2deg(
            np.arctan2(
                sine,
                cosine,
          )
        % 360.0
    ))

    return np.where(
        total > 1e-8,
        mean,
        0.0,
    )


def _circular_hue_difference(
    target: np.ndarray,
    source: np.ndarray,
) -> np.ndarray:
    """Return the shortest signed circular hue difference."""

    return (
        target
        - source
        + 180.0
    ) % 360.0 - 180.0


def build_hsv_profile(
    source_paths: list[Path],
) -> np.ndarray:
    """Concatenate vertical hue/saturation profiles from references."""

    if not source_paths:
        raise ValueError(
            "No barcoding images were found."
        )

    profiles: list[np.ndarray] = []

    for path in source_paths:
        image, alpha = read_image(path)

        value_range = float(
            np.iinfo(image.dtype).max
        )

        normalized = (
            image.astype(np.float32)
            / value_range
        )

        hsv = _rgb_to_hsv_float(
            normalized
        )

        if alpha is None:
            valid = np.ones(
                image.shape[:2],
                dtype=np.float32,
            )

        else:
            alpha_range = float(
                np.iinfo(alpha.dtype).max
            )

            valid = (
                alpha.astype(np.float32)
                / alpha_range
            )

        hue = _weighted_circular_hue_mean(
            hsv[:, :, 0],
            hsv[:, :, 1] * valid,
            axis=0,
        )

        valid_count = valid.sum(axis=0)

        saturation_sum = (
            hsv[:, :, 1] * valid
        ).sum(axis=0)

        saturation = np.divide(
            saturation_sum,
            valid_count,
            out=np.zeros_like(
                saturation_sum,
                dtype=np.float32,
            ),
            where=valid_count > 0,
        )

        profiles.append(
            np.stack(
                (hue, saturation),
                axis=1,
            )
        )

    return np.concatenate(
        profiles
    ).astype(np.float32)


def choose_profile_segment(
    profile: np.ndarray,
    width: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Choose one contiguous profile segment matching the target width."""

    if width > len(profile):
        raise ValueError(
            f"Target width {width} exceeds barcoding "
            f"profile length {len(profile)}."
        )

    start = int(
        rng.integers(
            0,
            len(profile) - width + 1,
        )
    )

    return profile[
        start:start + width
    ]


def apply_hsv_profile(
    image: np.ndarray,
    profile: np.ndarray,
) -> np.ndarray:
    """Match column hue/saturation while preserving HSV value."""

    expected = (
        image.shape[1],
        2,
    )

    if profile.shape != expected:
        raise ValueError(
            f"HSV profile shape {profile.shape}; "
            f"expected {expected}."
        )

    value_range = float(
        np.iinfo(image.dtype).max
    )

    normalized = (
        image.astype(np.float32)
        / value_range
    )

    hsv = _rgb_to_hsv_float(
        normalized
    )

    original_value = hsv[:, :, 2].copy()

    target_hue = (
        profile[:, 0]
        % 360.0
    )

    target_saturation = np.clip(
        profile[:, 1],
        0,
        1,
    )

    source_hue = _weighted_circular_hue_mean(
        hsv[:, :, 0],
        hsv[:, :, 1],
        axis=0,
    )

    hue_shift = _circular_hue_difference(
        target_hue,
        source_hue,
    )

    source_saturation_mean = (
        hsv[:, :, 1].mean(axis=0)
    )

    apply_hue = (
        (source_saturation_mean > 1e-6)
        & (target_saturation > 1e-6)
    )

    hsv[:, :, 0] = np.where(
        apply_hue[None, :],
        (
            hsv[:, :, 0]
            + hue_shift[None, :]
        ) % 360.0,
        hsv[:, :, 0],
    )

    deviation = (
        hsv[:, :, 1]
        - source_saturation_mean[None, :]
    )

    positive = deviation.max(axis=0)
    negative = -deviation.min(axis=0)

    positive_scale = np.ones_like(
        target_saturation
    )

    negative_scale = np.ones_like(
        target_saturation
    )

    np.divide(
        1.0 - target_saturation,
        positive,
        out=positive_scale,
        where=positive > 0,
    )

    np.divide(
        target_saturation,
        negative,
        out=negative_scale,
        where=negative > 0,
    )

    scale = np.clip(
        np.minimum(
            positive_scale,
            negative_scale,
        ),
        0,
        1,
    )

    hsv[:, :, 1] = np.clip(
        target_saturation[None, :]
        + deviation * scale[None, :],
        0,
        1,
    )

    hsv[:, :, 2] = original_value

    adjusted = _hsv_to_rgb_float(
        hsv
    )

    return np.rint(
        adjusted * value_range
    ).astype(image.dtype)


def write_rgb_image(
    path: Path,
    image: np.ndarray,
) -> None:
    """Write an RGB image while preserving integer depth."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    bgr = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR,
    )

    if not cv2.imwrite(
        str(path),
        bgr,
    ):
        raise OSError(
            f"Could not write augmented image: {path}"
        )


def _display_rgb(
    image: np.ndarray,
) -> np.ndarray:
    """Normalize an integer RGB image for Matplotlib."""

    return (
        image.astype(np.float32)
        / float(np.iinfo(image.dtype).max)
    )


def save_augmentation_figure(
    examples: list[
        tuple[
            str,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ]
    ],
    output_path: Path,
) -> None:
    """Save a contact sheet illustrating the transformations."""

    if not examples:
        return

    import matplotlib.pyplot as plt

    columns = (
        "Original",
        "Turbidity source",
        "Minimum blend",
        "Barcoding",
    )

    fig, axes = plt.subplots(
        len(examples),
        4,
        figsize=(
            12,
            max(
                3.1,
                2.8 * len(examples),
            ),
        ),
        squeeze=False,
        constrained_layout=True,
    )

    for row, (
        name,
        original,
        turbidity_source,
        turbidity_result,
        barcoding_result,
    ) in enumerate(examples):

        panels = (
            _display_rgb(original),
            np.clip(
                turbidity_source,
                0,
                1,
            ),
            _display_rgb(turbidity_result),
            _display_rgb(barcoding_result),
        )

        for column, panel in enumerate(panels):
            axes[row, column].imshow(
                panel,
                vmin=0,
                vmax=1,
            )

            axes[row, column].set_axis_off()

            if row == 0:
                axes[row, column].set_title(
                    columns[column],
                    fontsize=11,
                    fontweight="bold",
                )

        axes[row, 0].set_ylabel(
            name,
            fontsize=9,
        )

    fig.suptitle(
        "Clean-image augmentation summary\n"
        "Turbidity uses the per-channel minimum; "
        "barcoding changes H/S while preserving V",
        fontsize=13,
        fontweight="bold",
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--cleanimages-dir",
        type=Path,
        default=(
            REPOSITORY_ROOT
            / "augmentationdata"
            / "cleanimages"
        ),
    )

    parser.add_argument(
        "--turbidity-data-dir",
        type=Path,
        default=(
            REPOSITORY_ROOT
            / "augmentationdata"
            / "turbidity"
        ),
    )

    parser.add_argument(
        "--barcoding-data-dir",
        type=Path,
        default=(
            REPOSITORY_ROOT
            / "augmentationdata"
            / "barcoding"
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            REPOSITORY_ROOT
            / "augmented_cleanimages"
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--no-turbidity-colour-augmentation",
        action="store_true",
        help=(
            "Use each turbidity source exactly as loaded, "
            "without random LAB colour variation."
        ),
    )

    parser.add_argument(
        "--figure-examples",
        type=int,
        default=6,
        help=(
            "Maximum number of rows in the summary figure. "
            "Use 0 to disable the figure."
        ),
    )

    parser.add_argument(
        "--figure-name",
        default="augmentation_summary.png",
        help=(
            "Filename for the augmentation summary figure."
        ),
    )

    return parser


def validate_directories(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> None:
    """Validate input directories and arguments."""

    source_directories = (
        args.cleanimages_dir,
        args.turbidity_data_dir,
        args.barcoding_data_dir,
    )

    for directory in source_directories:
        if not directory.is_dir():
            parser.error(
                f"Input directory does not exist: {directory}"
            )

    if args.figure_examples < 0:
        parser.error(
            "--figure-examples must be zero or greater"
        )

    if Path(args.figure_name).name != args.figure_name:
        parser.error(
            "--figure-name must be a filename, not a path"
        )

    output = args.output_dir.resolve()

    for source in source_directories:
        resolved = source.resolve()

        if (
            output == resolved
            or output in resolved.parents
            or resolved in output.parents
        ):
            parser.error(
                "Output directory must not overlap an input "
                f"directory: {resolved}"
            )


def main() -> None:
    """Run the augmentation workflow."""

    parser = build_parser()
    args = parser.parse_args()

    validate_directories(
        parser,
        args,
    )

    clean_paths = find_images(
        args.cleanimages_dir
    )

    turbidity_paths = find_images(
        args.turbidity_data_dir
    )

    barcoding_paths = find_images(
        args.barcoding_data_dir
    )

    if not clean_paths:
        parser.error(
            f"No images found in {args.cleanimages_dir}"
        )

    if not turbidity_paths:
        parser.error(
            f"No images found in {args.turbidity_data_dir}"
        )

    if not barcoding_paths:
        parser.error(
            f"No images found in {args.barcoding_data_dir}"
        )

    try:
        first_image, _ = read_image(
            clean_paths[0]
        )

        background_model = load_background_model(
            turbidity_paths,
            first_image.shape[:2],
        )

        hsv_profile = build_hsv_profile(
            barcoding_paths
        )

    except (OSError, ValueError) as error:
        parser.error(str(error))

    rng = np.random.default_rng(
        args.seed
    )

    examples: list[
        tuple[
            str,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ]
    ] = []

    for source_path in clean_paths:
        try:
            image, _ = read_image(
                source_path
            )

            turbidity_source = (
                generate_turbidity_background(
                    model=background_model,
                    rng=rng,
                    augment_colour=(
                        not args.no_turbidity_colour_augmentation
                    ),
                )
            )

            turbidity_source = _crop_to_size(
                turbidity_source,
                image.shape[:2],
            )

            turbidity_result = apply_multiplicative_turbidity(
                image=image,
                turbidity=turbidity_source,
                strength=1,
            )

            relative_path = source_path.relative_to(
                args.cleanimages_dir
            )

            turbidity_output_path = (
                args.output_dir
                / "turbidity"
                / relative_path
            )

            write_rgb_image(
                turbidity_output_path,
                turbidity_result,
            )

            target_profile = choose_profile_segment(
                profile=hsv_profile,
                width=image.shape[1],
                rng=rng,
            )

            barcoding_result = apply_hsv_profile(
                image=image,
                profile=target_profile,
            )

            barcoding_output_path = (
                args.output_dir
                / "barcoding"
                / relative_path
            )

            write_rgb_image(
                barcoding_output_path,
                barcoding_result,
            )

            if len(examples) < args.figure_examples:
                examples.append(
                    (
                        str(relative_path),
                        image.copy(),
                        turbidity_source.copy(),
                        turbidity_result.copy(),
                        barcoding_result.copy(),
                    )
                )

        except (OSError, ValueError) as error:
            parser.error(
                f"{source_path}: {error}"
            )

    if examples:
        figure_path = (
            args.output_dir
            / args.figure_name
        )

        save_augmentation_figure(
            examples=examples,
            output_path=figure_path,
        )

        print(
            f"Wrote augmentation figure: {figure_path}"
        )

    print(
        "Generated minimum-pixel turbidity and HSV barcoding "
        f"augmentations for {len(clean_paths)} clean images in "
        f"{args.output_dir}"
    )


if __name__ == "__main__":
    main()