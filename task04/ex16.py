
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt


# Part 1 - Forward mapping without loops
def forward_mapping(img, scale=1.5):
    h, w = img.shape[:2]

    new_h = round(h * scale)
    new_w = round(w * scale)

    out_shape = (new_h, new_w) + img.shape[2:]
    out = np.zeros(out_shape, dtype=img.dtype)
    written = np.zeros((new_h, new_w), dtype=bool)

    ys, xs = np.indices((h, w))

    dx = np.round(scale * xs).astype(int)
    dy = np.round(scale * ys).astype(int)

    # Keep destination coordinates inside the output boundaries
    dx = np.clip(dx, 0, new_w - 1)
    dy = np.clip(dy, 0, new_h - 1)

    out[dy, dx] = img
    written[dy, dx] = True

    missing = int(np.count_nonzero(~written))
    total = new_h * new_w
    written_count = int(np.count_nonzero(written))

    print("Forward mapping:")
    print(f"Pixels without values: {missing} out of {total}")
    print(f"Pixels that received values: {written_count}")

    return out


# Part 3 - Backward mapping with nearest-neighbor sampling
def backward_mapping(img, scale=1.5):
    h, w = img.shape[:2]

    new_h = round(h * scale)
    new_w = round(w * scale)

    ys, xs = np.indices((new_h, new_w))

    sx = np.round(xs / scale).astype(int)
    sy = np.round(ys / scale).astype(int)

    # Keep source coordinates inside the original image boundaries
    sx = np.clip(sx, 0, w - 1)
    sy = np.clip(sy, 0, h - 1)

    out = img[sy, sx]

    missing = 0
    total = new_h * new_w

    print("\nBackward mapping:")
    print(f"Pixels without values: {missing} out of {total}")

    return out


# Part 4 - Bonus: Chessboard downscaling comparison
def chessboard_bonus():
    board = (
        np.indices((400, 400)).sum(axis=0) % 2 * 255
    ).astype(np.uint8)

    nearest = cv2.resize(
        board,
        None,
        fx=0.25,
        fy=0.25,
        interpolation=cv2.INTER_NEAREST
    )

    area = cv2.resize(
        board,
        None,
        fx=0.25,
        fy=0.25,
        interpolation=cv2.INTER_AREA
    )

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    images = [
        (board, "Original"),
        (nearest, "Nearest Neighbor"),
        (area, "Area Interpolation")
    ]

    for ax, (image, title) in zip(axes, images):
        ax.imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=255,
            interpolation="nearest"
        )
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.show()

    print("\nChessboard unique values:")
    print("Original:", np.unique(board))
    print("Nearest:", np.unique(nearest))
    print("Area:", np.unique(area))


def main():
    if len(sys.argv) != 2:
        print("Usage: python ex16.py <image_file>")
        return

    image_path = sys.argv[1]
    img = cv2.imread(image_path)

    if img is None:
        print(f"Error: Could not read image: {image_path}")
        return

    # Run forward and backward mapping
    forward = forward_mapping(img, scale=1.5)
    backward = backward_mapping(img, scale=1.5)

    # Convert images from BGR to RGB for Matplotlib
    original_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    forward_rgb = cv2.cvtColor(forward, cv2.COLOR_BGR2RGB)
    backward_rgb = cv2.cvtColor(backward, cv2.COLOR_BGR2RGB)

    # Display original image and both results
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    comparison = [
        (original_rgb, "Original"),
        (forward_rgb, "Forward Mapping"),
        (backward_rgb, "Backward Mapping")
    ]

    for ax, (image, title) in zip(axes, comparison):
        ax.imshow(image)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.show()

    # Run the chessboard bonus
    chessboard_bonus()


if __name__ == "__main__":
    main()
