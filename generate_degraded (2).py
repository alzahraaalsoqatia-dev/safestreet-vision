"""
SafeStreet Vision — Synthetic Degradation Generator
====================================================
Generates degraded versions of clean crossing frames for Part 1 (filtering)
and Part 2 (edge detection) of the SafeStreet Vision project.

Usage:
    python generate_degraded.py --input_dir data/clean --output_dir data/degraded

Requirements:
    pip install opencv-python numpy tqdm

Output structure:
    data/degraded/
        gaussian_low/       # sigma=10
        gaussian_mid/       # sigma=25
        gaussian_high/      # sigma=50
        salt_pepper_low/    # density=0.02
        salt_pepper_high/   # density=0.05
        motion_blur/        # horizontal kernel k=15
        brightness_up/      # +40 pixel shift
        brightness_down/    # -40 pixel shift
        clean_copy/         # clean reference copy (for student comparison)
"""

import cv2
import numpy as np
import argparse
import os
from pathlib import Path
from tqdm import tqdm


# ── Degradation functions ─────────────────────────────────────────────────────

def add_gaussian_noise(image: np.ndarray, sigma: float) -> np.ndarray:
    """Add zero-mean Gaussian noise with the given standard deviation."""
    noise = np.random.normal(0, sigma, image.shape).astype(np.float32)
    noisy = image.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_salt_pepper_noise(image: np.ndarray, density: float) -> np.ndarray:
    """
    Add salt-and-pepper noise.
    density = fraction of pixels corrupted (split evenly between salt and pepper).
    """
    noisy = image.copy()
    n_pixels = image.size // image.shape[2] if image.ndim == 3 else image.size
    n_corrupted = int(density * n_pixels)

    # Salt (white)
    coords = [np.random.randint(0, dim, n_corrupted // 2) for dim in image.shape[:2]]
    noisy[coords[0], coords[1]] = 255

    # Pepper (black)
    coords = [np.random.randint(0, dim, n_corrupted // 2) for dim in image.shape[:2]]
    noisy[coords[0], coords[1]] = 0

    return noisy


def add_motion_blur(image: np.ndarray, kernel_size: int = 15) -> np.ndarray:
    """Apply horizontal motion blur using a uniform kernel."""
    kernel = np.zeros((kernel_size, kernel_size))
    kernel[kernel_size // 2, :] = 1.0 / kernel_size
    return cv2.filter2D(image, -1, kernel)


def shift_brightness(image: np.ndarray, delta: int) -> np.ndarray:
    """
    Shift all pixel values by delta (positive = brighter, negative = darker).
    Clamps result to [0, 255].
    """
    shifted = image.astype(np.int16) + delta
    return np.clip(shifted, 0, 255).astype(np.uint8)


# ── Pipeline ──────────────────────────────────────────────────────────────────

DEGRADATIONS = {
    "gaussian_low":      lambda img: add_gaussian_noise(img, sigma=10),
    "gaussian_mid":      lambda img: add_gaussian_noise(img, sigma=25),
    "gaussian_high":     lambda img: add_gaussian_noise(img, sigma=50),
    "salt_pepper_low":   lambda img: add_salt_pepper_noise(img, density=0.02),
    "salt_pepper_high":  lambda img: add_salt_pepper_noise(img, density=0.05),
    "motion_blur":       lambda img: add_motion_blur(img, kernel_size=15),
    "brightness_up":     lambda img: shift_brightness(img, delta=40),
    "brightness_down":   lambda img: shift_brightness(img, delta=-40),
    "clean_copy":        lambda img: img.copy(),
}

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}


def process_dataset(input_dir: str, output_dir: str, seed: int = 42) -> None:
    np.random.seed(seed)

    input_path = Path(input_dir)
    output_path = Path(output_dir)

    image_files = sorted([
        f for f in input_path.iterdir()
        if f.suffix.lower() in SUPPORTED_EXTENSIONS
    ])

    if not image_files:
        print(f"No images found in {input_dir}")
        return

    print(f"Found {len(image_files)} images. Generating {len(DEGRADATIONS)} variants each.")

    # Create output subdirectories
    for variant_name in DEGRADATIONS:
        (output_path / variant_name).mkdir(parents=True, exist_ok=True)

    for img_path in tqdm(image_files, desc="Processing"):
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"  Warning: could not read {img_path.name}, skipping.")
            continue

        for variant_name, fn in DEGRADATIONS.items():
            degraded = fn(image)
            out_file = output_path / variant_name / img_path.name
            cv2.imwrite(str(out_file), degraded)

    print(f"\nDone. Degraded images saved to: {output_path.resolve()}")
    _print_summary(output_path, image_files)


def _print_summary(output_path: Path, image_files: list) -> None:
    print("\n── Output summary ───────────────────────────────────")
    for variant_name in DEGRADATIONS:
        count = len(list((output_path / variant_name).glob("*")))
        print(f"  {variant_name:<22} {count} images")
    print(f"\n  Total images written: {len(image_files) * len(DEGRADATIONS)}")
    print("─────────────────────────────────────────────────────")


# ── Frame extraction helper ───────────────────────────────────────────────────

def extract_frames(video_path: str, output_dir: str, every_n: int = 12) -> None:
    """
    Extract one frame every `every_n` frames from a video.
    Useful for building the base clean dataset from recorded clips.

    Usage (from Python):
        extract_frames("clips/clip_01.mp4", "data/clean", every_n=12)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Could not open video: {video_path}")
        return

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    video_stem = Path(video_path).stem
    frame_idx = 0
    saved = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % every_n == 0:
            filename = out_path / f"{video_stem}_f{frame_idx:05d}.jpg"
            cv2.imwrite(str(filename), frame)
            saved += 1
        frame_idx += 1

    cap.release()
    print(f"Extracted {saved} frames from {video_path} → {output_dir}")


# ── CLI entry point ───────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate synthetic degradations for SafeStreet Vision dataset."
    )
    parser.add_argument(
        "--input_dir", type=str, default="data/clean",
        help="Directory containing clean input images."
    )
    parser.add_argument(
        "--output_dir", type=str, default="data/degraded",
        help="Root directory for degraded output variants."
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility."
    )
    parser.add_argument(
        "--extract_video", type=str, default=None,
        help="Optional: path to a video file. Extracts frames to --input_dir first."
    )
    parser.add_argument(
        "--every_n", type=int, default=12,
        help="Extract one frame every N frames (used with --extract_video)."
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.extract_video:
        print(f"Extracting frames from {args.extract_video}...")
        extract_frames(args.extract_video, args.input_dir, every_n=args.every_n)

    process_dataset(args.input_dir, args.output_dir, seed=args.seed)
