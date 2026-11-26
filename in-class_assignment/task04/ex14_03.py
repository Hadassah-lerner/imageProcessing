import sys
import cv2
import matplotlib.pyplot as plt
import numpy as np

def main():

    if len(sys.argv) != 2:
        print("Usage: python ex14_03.py <image_path>")
        return

    img = cv2.imread(sys.argv[1])

    if img is None:
        print("Could not read the image.")
        return

    # Convert the image from BGR to HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Split HSV channels
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Select the turquoise color of the bicycle
    # OpenCV Hue values are in the range 0-179.
    mask = (h >= 80) & (h <= 95) & (s >= 100) & (v >= 80)

    # Convert the image to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Convert grayscale image back to 3 channels
    out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # Keep the original color only in the selected mask
    out[mask] = img[mask]

    # Convert BGR to RGB for displaying with matplotlib
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    out_rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)

    # Display original and result side by side
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor="white")

    axes[0].imshow(img_rgb)
    axes[0].set_title("Original", fontsize=14)
    axes[0].axis("off")

    axes[1].imshow(out_rgb)
    axes[1].set_title("Result", fontsize=14)
    axes[1].axis("off")

    plt.tight_layout()

    # Save the comparison result
    plt.savefig(
        "ex14_03.jpg",
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
        edgecolor="none",
    )

    plt.show()

if __name__ == "__main__":
    main()