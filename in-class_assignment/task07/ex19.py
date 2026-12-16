import argparse
import sys
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np


# Kernels
box = np.ones((3, 3), dtype=np.float64) / 9.0

sharpen = np.array([
    [0, -1, 0],
    [-1, 5, -1],
    [0, -1, 0]
], dtype=np.float64)

sobel_x = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
], dtype=np.float64)

sobel_y = np.array([
    [-1, -2, -1],
    [0, 0, 0],
    [1, 2, 1]
], dtype=np.float64)


def validate_input(img, kernel):
    """Check that the image and kernel are valid 2D arrays."""
    img = np.asarray(img)
    kernel = np.asarray(kernel, dtype=np.float64)

    if img.ndim != 2 or kernel.ndim != 2:
        raise ValueError("Image and kernel must be 2D arrays.")

    h, w = img.shape
    kh, kw = kernel.shape

    if kh == 0 or kw == 0:
        raise ValueError("Kernel cannot be empty.")

    if h < kh or w < kw:
        raise ValueError("Kernel cannot be larger than the image.")

    return img, kernel


# Part 1 - Convolution using loops
def filter_loop(img, kernel):
    """Apply a kernel using two loops over image pixels."""
    img, kernel = validate_input(img, kernel)

    h, w = img.shape
    kh, kw = kernel.shape

    out = np.zeros((h - kh + 1, w - kw + 1), dtype=np.float64)

    for r in range(out.shape[0]):
        for c in range(out.shape[1]):
            window = img[r:r + kh, c:c + kw]
            out[r, c] = np.sum(window * kernel)

    return out


def part1():
    print("\nPART 1 - FILTER LOOP")
    A = np.array([
        [10, 10, 10, 40, 40],
        [10, 10, 10, 40, 40],
        [10, 10, 10, 40, 40],
        [10, 100, 10, 40, 40],
        [10, 10, 10, 40, 40]
    ], dtype=np.uint8)

    for name, kernel in [("box", box), ("sharpen", sharpen)]:
        out = filter_loop(A, kernel)
        print(f"\n{name}:")
        print(out)
        print("Shape:", out.shape)
        print("Data type:", out.dtype)


# Part 2 - Padding and blurring
def part2_sample():
    print("\nPART 2 - PADDING")
    A = np.array([
        [10, 10, 10, 40, 40],
        [10, 10, 10, 40, 40],
        [10, 10, 10, 40, 40],
        [10, 100, 10, 40, 40],
        [10, 10, 10, 40, 40]
    ], dtype=np.uint8)

    for mode in ["constant", "edge", "reflect"]:
        padded = np.pad(A, 1, mode=mode)
        out = filter_loop(padded, box)
        print(f"\nPadding mode: {mode}")
        print("Padded image:")
        print(padded)
        print("Filtered image:")
        print(out)
        print("Shape:", out.shape)


def part2_image(gray):
    print("\nPART 2 - IMAGE BLURRING")
    kernel_size = 15
    pad_width = (kernel_size - 1) // 2

    kernel = np.ones(
        (kernel_size, kernel_size), dtype=np.float64
    ) / (kernel_size * kernel_size)

    padded_constant = np.pad(gray, pad_width, mode="constant")
    padded_reflect = np.pad(gray, pad_width, mode="reflect")

    blurred_constant = filter_loop(padded_constant, kernel)
    blurred_reflect = filter_loop(padded_reflect, kernel)

    print("Original shape:", gray.shape)
    print("Constant result shape:", blurred_constant.shape)
    print("Reflect result shape:", blurred_reflect.shape)

    images = [
        (gray, "Original"),
        (blurred_constant, "Constant Padding"),
        (blurred_reflect, "Reflect Padding")
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (img, title) in zip(axes, images):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.show()


# Part 3 - Comparison with OpenCV
def part3(gray):
    print("\nPART 3 - OPENCV COMPARISON")

    start = time.perf_counter()
    custom_result = filter_loop(gray, box)
    custom_time = time.perf_counter() - start

    opencv_times = []
    for _ in range(5):
        start = time.perf_counter()
        opencv_result = cv2.filter2D(gray, cv2.CV_64F, box)
        opencv_times.append(time.perf_counter() - start)

    opencv_time = min(opencv_times)
    opencv_valid = opencv_result[1:-1, 1:-1]

    print("Custom result shape:", custom_result.shape)
    print("OpenCV result shape:", opencv_result.shape)
    print("OpenCV valid region shape:", opencv_valid.shape)
    print("Results are equal:", np.allclose(custom_result, opencv_valid))

    print(f"Custom filter_loop time: {custom_time:.6f} seconds")
    print(f"OpenCV best time: {opencv_time:.6f} seconds")
    if opencv_time > 0:
        print(f"OpenCV speedup: {custom_time / opencv_time:.2f}x")


# Part 4 - Different filters
def part4(gray):
    print("\nPART 4 - DIFFERENT FILTERS")
    kernels = [
        ("box", box),
        ("sharpen", sharpen),
        ("sobel_x", sobel_x),
        ("sobel_y", sobel_y)
    ]

    results = {}
    for name, kernel in kernels:
        out = cv2.filter2D(gray, cv2.CV_64F, kernel)
        results[name] = out
        print(f"\n{name}:")
        print("Kernel sum:", np.sum(kernel))
        print("Minimum:", np.min(out))
        print("Maximum:", np.max(out))

    box_display = np.clip(results["box"], 0, 255)
    sharpen_display = np.clip(results["sharpen"], 0, 255)
    sobel_x_display = np.clip(np.abs(results["sobel_x"]), 0, 255)
    sobel_y_display = np.clip(np.abs(results["sobel_y"]), 0, 255)

    images = [
        (gray, "Original"),
        (box_display, "Box - Blur"),
        (sharpen_display, "Sharpen"),
        (sobel_x_display, "Sobel X"),
        (sobel_y_display, "Sobel Y")
    ]

    fig, axes = plt.subplots(1, 5, figsize=(20, 5))
    for ax, (img, title) in zip(axes, images):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.show()

    # Test Sobel X on a bright square
    square = np.zeros((100, 100), dtype=np.uint8)
    square[30:70, 30:70] = 200

    direct = cv2.filter2D(square, -1, sobel_x)
    as_float = cv2.filter2D(square, cv2.CV_64F, sobel_x)
    abs_display = np.clip(np.abs(as_float), 0, 255)

    print("\nSobel X - Square test")
    print("Unique values in direct:")
    print(np.unique(direct))
    print("Unique values in as_float:")
    print(np.unique(as_float))

    square_images = [
        (square, "Original Square"),
        (direct, "Direct - uint8"),
        (abs_display, "Float + Absolute Value")
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (img, title) in zip(axes, square_images):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.show()


# Part 5 - NumPy implementation without pixel loops
def filter_numpy(img, kernel):
    """Apply a kernel using NumPy slicing and broadcasting."""
    img, kernel = validate_input(img, kernel)

    h, w = img.shape
    kh, kw = kernel.shape
    out_h = h - kh + 1
    out_w = w - kw + 1

    out = np.zeros((out_h, out_w), dtype=np.float64)

    for r in range(kh):
        for c in range(kw):
            out += (
                img[r:r + out_h, c:c + out_w]
                * kernel[r, c]
            )

    return out


def part5(gray):
    print("\nPART 5 - NUMPY IMPLEMENTATION")
    loop_result = filter_loop(gray, box)
    numpy_result = filter_numpy(gray, box)

    print("Loop result shape:", loop_result.shape)
    print("NumPy result shape:", numpy_result.shape)
    print("Results are equal:", np.allclose(loop_result, numpy_result))

    start = time.perf_counter()
    numpy_result = filter_numpy(gray, box)
    numpy_time = time.perf_counter() - start

    start = time.perf_counter()
    loop_result = filter_loop(gray, box)
    loop_time = time.perf_counter() - start

    print(f"filter_loop time: {loop_time:.6f} seconds")
    print(f"filter_numpy time: {numpy_time:.6f} seconds")
    if numpy_time > 0:
        print(f"NumPy speedup: {loop_time / numpy_time:.2f}x")


# Main
def main():
    parser = argparse.ArgumentParser(
        description="Exercise 19 - Image Filters"
    )
    parser.add_argument(
        "image",
        nargs="?",
        help="Path to an input image"
    )
    args = parser.parse_args()

    part1()
    part2_sample()

    if args.image is None:
        print("\nNo image was provided.")
        print("Run again with an image path to execute Parts 2-5.")
        return

    image = cv2.imread(args.image)
    if image is None:
        print(f"Error: Could not read image: {args.image}")
        sys.exit(1)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    print("\nLoaded image:", args.image)
    print("Image shape:", gray.shape)

    part2_image(gray)
    part3(gray)
    part4(gray)
    part5(gray)


if __name__ == "__main__":
    main()
