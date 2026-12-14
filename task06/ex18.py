
import numpy as np

# Validation
def validate_image(img):
    """Validate the input image."""
    if img is None:
        raise ValueError("Input image cannot be None")

    if not isinstance(img, np.ndarray):
        raise TypeError("Input image must be a NumPy array")

    if img.size == 0:
        raise ValueError("Input image cannot be empty")

    if img.ndim not in (2, 3):
        raise ValueError("Input image must be grayscale or color")

    if img.dtype != np.uint8:
        raise TypeError("Input image must have dtype uint8")


def validate_parameters(scale_x, scale_y, interpolation):
    """Validate transformation and interpolation parameters."""
    if not np.isfinite(scale_x) or not np.isfinite(scale_y):
        raise ValueError("Scale values must be finite")

    if scale_x == 0 or scale_y == 0:
        raise ValueError("Scale values cannot be zero")

    if interpolation not in ("nearest", "bilinear"):
        raise ValueError("Interpolation must be 'nearest' or 'bilinear'")

# Transformation matrix
def build_transformation_matrix(
        h, w, angle_deg, scale_x, scale_y, shift_x, shift_y):
    """
    Build a homogeneous transformation matrix.

    The transformation order is:
    1. Move the image center to the origin.
    2. Apply scaling.
    3. Apply rotation.
    4. Move the image back and apply translation.
    """

    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0

    theta = np.deg2rad(angle_deg)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    to_origin = np.array([
        [1.0, 0.0, -cx],
        [0.0, 1.0, -cy],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)

    scale = np.array([
        [scale_x, 0.0, 0.0],
        [0.0, scale_y, 0.0],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)

    rotate = np.array([
        [cos_t, -sin_t, 0.0],
        [sin_t, cos_t, 0.0],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)

    back = np.array([
        [1.0, 0.0, cx + shift_x],
        [0.0, 1.0, cy + shift_y],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)

    # Keep the original transformation order.
    return back @ rotate @ scale @ to_origin

# Bilinear interpolation helper
def bilinear_sample(img, sx, sy):
    """Sample one source pixel using bilinear interpolation."""

    h, w = img.shape[:2]

    x0 = int(np.floor(sx))
    y0 = int(np.floor(sy))

    x1 = min(x0 + 1, w - 1)
    y1 = min(y0 + 1, h - 1)

    dx = sx - x0
    dy = sy - y0

    p00 = img[y0, x0].astype(np.float64)
    p10 = img[y0, x1].astype(np.float64)
    p01 = img[y1, x0].astype(np.float64)
    p11 = img[y1, x1].astype(np.float64)

    value = (
        p00 * (1.0 - dx) * (1.0 - dy) +
        p10 * dx * (1.0 - dy) +
        p01 * (1.0 - dx) * dy +
        p11 * dx * dy
    )

    return np.clip(np.round(value), 0, 255).astype(np.uint8)

# Part 1 - Backward mapping with Python loops
def warp_image_loop(
        img, angle_deg, scale_x, scale_y,
        shift_x, shift_y, interpolation):

    """
    Apply backward mapping using nested Python loops.

    Supports nearest-neighbor and bilinear interpolation.
    Pixels outside the source image remain black.
    """

    validate_image(img)
    validate_parameters(scale_x, scale_y, interpolation)

    h, w = img.shape[:2]

    matrix = build_transformation_matrix(
        h, w, angle_deg, scale_x, scale_y, shift_x, shift_y
    )

    inverse_matrix = np.linalg.inv(matrix)

    out = np.zeros_like(img)

    for y in range(h):
        for x in range(w):

            # Map the destination pixel back to source coordinates.
            destination = np.array([x, y, 1.0], dtype=np.float64)
            source = inverse_matrix @ destination

            sx = source[0]
            sy = source[1]

            # Check whether the source coordinates are inside the image.
            if 0.0 <= sx <= w - 1 and 0.0 <= sy <= h - 1:

                if interpolation == "nearest":
                    c = int(np.clip(np.round(sx), 0, w - 1))
                    r = int(np.clip(np.round(sy), 0, h - 1))

                    out[y, x] = img[r, c]

                elif interpolation == "bilinear":
                    out[y, x] = bilinear_sample(img, sx, sy)

    return out

# Part 2 and Part 6 - Vectorized backward mapping
def warp_image(
        img, angle_deg, scale_x, scale_y,
        shift_x, shift_y, interpolation):

    """
    Apply backward mapping using NumPy vectorized operations.

    Supports nearest-neighbor and bilinear interpolation.
    No explicit Python loops are used for pixel mapping.
    Pixels outside the source image remain black.
    """

    validate_image(img)
    validate_parameters(scale_x, scale_y, interpolation)

    h, w = img.shape[:2]

    matrix = build_transformation_matrix(
        h, w, angle_deg, scale_x, scale_y, shift_x, shift_y
    )

    inverse_matrix = np.linalg.inv(matrix)

    # Create destination coordinate grids.
    ys, xs = np.indices((h, w))

    # Convert all destination coordinates to homogeneous coordinates.
    coords = np.vstack([
        xs.ravel().astype(np.float64),
        ys.ravel().astype(np.float64),
        np.ones(h * w, dtype=np.float64)
    ])

    # Map all destination coordinates to source coordinates.
    source_coords = inverse_matrix @ coords

    sx = source_coords[0].reshape(h, w)
    sy = source_coords[1].reshape(h, w)

    # Identify coordinates that are inside the source image.
    inside = (
        (sx >= 0.0) & (sx <= w - 1) &
        (sy >= 0.0) & (sy <= h - 1)
    )

    # Calculate nearest-neighbor indices.
    c = np.clip(np.round(sx).astype(int), 0, w - 1)
    r = np.clip(np.round(sy).astype(int), 0, h - 1)

    # Required shape and dtype information.
    print(f"ys: shape: {ys.shape}, dtype: {ys.dtype}")
    print(f"coords: shape: {coords.shape}, dtype: {coords.dtype}")
    print(f"sx: shape: {sx.shape}, dtype: {sx.dtype}")
    print(f"c: shape: {c.shape}, dtype: {c.dtype}")
    print(f"inside: shape: {inside.shape}, dtype: {inside.dtype}")

    sampled_pixels = img[r[inside], c[inside]]

    print(
        "img[r[inside], c[inside]]: "
        f"shape: {sampled_pixels.shape}, "
        f"dtype: {sampled_pixels.dtype}"
    )

    # Initialize the output image with black pixels.
    out = np.zeros_like(img)

    if interpolation == "nearest":

        # Copy the nearest source pixels to valid destination locations.
        out[inside] = sampled_pixels

    elif interpolation == "bilinear":

        # Extract valid source coordinates.
        sx_inside = sx[inside]
        sy_inside = sy[inside]

        # Calculate the four neighboring source pixel indices.
        x0 = np.floor(sx_inside).astype(int)
        y0 = np.floor(sy_inside).astype(int)

        x1 = np.clip(x0 + 1, 0, w - 1)
        y1 = np.clip(y0 + 1, 0, h - 1)

        # Calculate interpolation weights.
        dx = (sx_inside - x0).astype(np.float32)
        dy = (sy_inside - y0).astype(np.float32)

        # Add a channel dimension for color images.
        if img.ndim == 3:
            dx = dx[:, None]
            dy = dy[:, None]

        # Read the four neighboring pixels.
        p00 = img[y0, x0].astype(np.float32)
        p10 = img[y0, x1].astype(np.float32)
        p01 = img[y1, x0].astype(np.float32)
        p11 = img[y1, x1].astype(np.float32)

        # Calculate the weighted average of the four pixels.
        blended = (
            p00 * (1.0 - dx) * (1.0 - dy) +
            p10 * dx * (1.0 - dy) +
            p01 * (1.0 - dx) * dy +
            p11 * dx * dy
        )

        # Convert the result back to uint8.
        out[inside] = np.clip(
            np.round(blended), 0, 255
        ).astype(np.uint8)

    return out
