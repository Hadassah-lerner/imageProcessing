import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

np.set_printoptions(precision=3, suppress=True)

# Visual palette
ORIGINAL_CORNER_COLOR = "#E09F3E"
TRANSFORMED_CORNER_COLOR = "#D95F02"
ORIGIN_COLOR = "#222222"
CENTER_COLOR = "#C3B1E1"


def rotation(deg: float) -> np.ndarray:
    """Return a 2x2 rotation matrix for the given angle in degrees."""
    t = np.deg2rad(deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s],
                     [s, c]], dtype=float)


def translation_3x3(tx: float, ty: float) -> np.ndarray:
    """Return a 3x3 homogeneous translation matrix."""
    return np.array([[1.0, 0.0, tx], 
                     [0.0, 1.0, ty], 
                     [0.0, 0.0, 1.0]], dtype=float)


def to_homogeneous(points: np.ndarray) -> np.ndarray:
    """Convert a (2, N) point array into homogeneous coordinates (3, N)."""
    return np.vstack([points, np.ones(points.shape[1], dtype=float)])


def style_axes(ax, title: str, xlabel: str = "x", ylabel: str = "y") -> None:
    """Apply consistent image-coordinate styling to an axis."""
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=10.5, labelpad=6)
    ax.set_ylabel(ylabel, fontsize=10.5, labelpad=6)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)
    ax.axhline(0, color="#666666", linewidth=0.8, alpha=0.55)
    ax.axvline(0, color="#666666", linewidth=0.8, alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.invert_yaxis()
    ax.set_aspect("equal", adjustable="box")


def plot_rectangle(
    ax,
    points: np.ndarray,
    title: str,
    fill_color: str,
    edge_color: str,
    original: np.ndarray | None = None,
) -> None:
    """Draw a transformed rectangle with optional original reference and corner markers."""
    if original is not None:
        orig_x = np.append(original[0], original[0, 0])
        orig_y = np.append(original[1], original[1, 0])
        ax.plot(orig_x, orig_y, linestyle="--", color="#1F2937", linewidth=1.8)

        # Marked corner index 1 corresponds to (3, 1) in P
        ax.plot(
            original[0, 1],
            original[1, 1],
            marker="o",
            linestyle="None",
            markerfacecolor=ORIGINAL_CORNER_COLOR,
            markeredgecolor="white",
            markeredgewidth=1.4,
            markersize=8,
        )

    closed_x = np.append(points[0], points[0, 0])
    closed_y = np.append(points[1], points[1, 0])
    ax.fill(closed_x, closed_y, alpha=0.65, facecolor=fill_color, edgecolor=edge_color, linewidth=1.8)

    ax.plot(
        points[0, 1],
        points[1, 1],
        marker="o",
        linestyle="None",
        markerfacecolor=TRANSFORMED_CORNER_COLOR,
        markeredgecolor="white",
        markeredgewidth=1.4,
        markersize=8,
    )

    ax.plot(
        0,
        0,
        marker="o",
        linestyle="None",
        markerfacecolor=ORIGIN_COLOR,
        markeredgecolor="white",
        markeredgewidth=1.2,
        markersize=7.5,
    )

    style_axes(ax, title)


# Part 1
def run_part_1_and_2(P: np.ndarray, R: np.ndarray) -> None:
    """Run Part 1 (four transformations plot & combined matrices) and Part 2 (uniform scale check)."""
    S = np.array([[1.0, 0.0],
                  [0.0, 2.0]], dtype=float)

    P_S = S @ P
    P_R = R @ P
    P_RS = R @ S @ P
    P_SR = S @ R @ P

    print("=== Part 1: Combined Matrices ===")
    print("R @ S:\n", R @ S)
    print("\nS @ R:\n", S @ R)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10.5), constrained_layout=True)
    fig.suptitle("Geometric Transformations on Rectangle P", fontsize=16, fontweight="bold")

    configs = [
        ("S @ P (Scale y by 2)", "#A7D7C5", "#3B7A67", P_S),
        ("R @ P (Rotate 30°)", "#A9CCE3", "#2E6B9E", P_R),
        ("R @ S @ P (Scale y then Rotate)", "#C3B1E1", "#684EA3", P_RS),
        ("S @ R @ P (Rotate then Scale y)", "#F2B5D4", "#A64D79", P_SR),
    ]

    for ax, (title, fill_c, edge_c, pts) in zip(axes.flat, configs):
        plot_rectangle(ax, pts, title, fill_c, edge_c, original=P)

    legend_handles = [
        Line2D([0], [0], color="#1F2937", linestyle="--", linewidth=1.8, label="Original rectangle"),
        Patch(facecolor="#DCE7F3", edgecolor="#5B7083", alpha=0.65, label="Transformed rectangle"),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor=ORIGINAL_CORNER_COLOR,
            markeredgecolor="white",
            markeredgewidth=1.2,
            markersize=8,
            label="Original corner (3, 1)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor=TRANSFORMED_CORNER_COLOR,
            markeredgecolor="white",
            markeredgewidth=1.2,
            markersize=8,
            label="Transformed corner",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor=ORIGIN_COLOR,
            markeredgecolor="white",
            markeredgewidth=1.0,
            markersize=7.5,
            label="Origin (0, 0)",
        ),
    ]

    fig.legend(
        handles=legend_handles,
        loc="outside lower center",
        ncol=3,
        frameon=True,
        facecolor="#FAFAFA",
        edgecolor="#CCCCCC",
        fontsize=10,
    )
    plt.show()

# Part 2
    # Uniform scaling commutation check
    S_uniform = np.array([[2.0, 0.0], 
                          [0.0, 2.0]], dtype=float)
    print("\n=== Part 2: Uniform Scaling Check ===")
    print("R @ S_uniform:\n", R @ S_uniform)
    print("\nS_uniform @ R:\n", S_uniform @ R)
    print("\nnp.allclose(R @ S_uniform, S_uniform @ R):", np.allclose(R @ S_uniform, S_uniform @ R))


# Part 3
def run_part_3(P: np.ndarray, R: np.ndarray) -> None:
    """Run Part 3: Rotate rectangle around its own center using 3x3 homogeneous coordinates."""
    cx, cy = P.mean(axis=1)
    center = np.array([cx, cy])

    to_origin = translation_3x3(-cx, -cy)
    rotate_3x3 = np.eye(3, dtype=float)
    rotate_3x3[:2, :2] = R
    back = translation_3x3(cx, cy)

    M_rect = back @ rotate_3x3 @ to_origin
    P3 = to_homogeneous(P)
    P_rot_center = (M_rect @ P3)[:2]
    center_after = P_rot_center.mean(axis=1)

    print("\n=== Part 3: Rotation Around Rectangle Center ===")
    print("M_rect:\n", M_rect)
    print("Original center:", center)
    print("Center after rotation:", center_after)

    fig, ax = plt.subplots(figsize=(8.5, 6.5), constrained_layout=True)

    orig_x = np.append(P[0], P[0, 0])
    orig_y = np.append(P[1], P[1, 0])
    rot_x = np.append(P_rot_center[0], P_rot_center[0, 0])
    rot_y = np.append(P_rot_center[1], P_rot_center[1, 0])

    ax.plot(orig_x, orig_y, linestyle="--", color="#1F2937", linewidth=1.8, label="Original rectangle")
    ax.fill(
        rot_x,
        rot_y,
        alpha=0.55,
        facecolor="#A9CCE3",
        edgecolor="#2E6B9E",
        linewidth=1.8,
        label="Rotated around center (30°)",
    )
    ax.plot(
        cx,
        cy,
        marker="o",
        linestyle="None",
        markerfacecolor=CENTER_COLOR,
        markeredgecolor="white",
        markeredgewidth=1.4,
        markersize=8.5,
        label=f"Center ({cx:.1f}, {cy:.1f})",
    )
    ax.plot(
        0,
        0,
        marker="o",
        linestyle="None",
        markerfacecolor=ORIGIN_COLOR,
        markeredgecolor="white",
        markeredgewidth=1.2,
        markersize=7.5,
        label="Origin (0, 0)",
    )

    style_axes(ax, "Rotation Around Rectangle Center")
    ax.legend(loc="best", frameon=True, facecolor="#FAFAFA", edgecolor="#CCCCCC", fontsize=9.5)
    plt.show()

    # Reversed translation order experiment
    M_reversed = to_origin @ rotate_3x3 @ back
    P_reversed = (M_reversed @ P3)[:2]
    print("\nReversed translation order (to_origin @ rotate_3x3 @ back):")
    print("Center after reversed translations:", P_reversed.mean(axis=1))


# Part 4
def run_part_4(R: np.ndarray) -> None:
    """Run Part 4: Rotate a 400x300 image around its center and compare with OpenCV."""
    w, h = 400, 300
    cx_img = (w - 1) / 2.0
    cy_img = (h - 1) / 2.0

    rotate_3x3 = np.eye(3, dtype=float)
    rotate_3x3[:2, :2] = R
    M = translation_3x3(cx_img, cy_img) @ rotate_3x3 @ translation_3x3(-cx_img, -cy_img)

    cv_matrix = cv2.getRotationMatrix2D((cx_img, cy_img), -30.0, 1.0)

    print("\n=== Part 4: Image Rotation Around Center (400x300) ===")
    print("M:\n", M)
    print("\ncv2.getRotationMatrix2D((cx, cy), -30, 1.0):\n", cv_matrix)
    print("np.allclose(M[:2], cv_matrix):", np.allclose(M[:2], cv_matrix))

    img_center = np.array([cx_img, cy_img, 1.0])
    top_left = np.array([0.0, 0.0, 1.0])
    print("\nImage center after M:", M @ img_center)
    print("Top-left corner (0, 0) after M:", M @ top_left)


# Part 5
def run_part_5() -> None:
    """Run Part 5: Check how candidate matrices transform corner (3, 1)."""
    matrices = {
        "M1": np.array([[2.0, 0.0],
                        [0.0, 0.5]]),
        "M2": np.array([[0.0, -1.0], 
                        [1.0, 0.0]]),
        "M3": np.array([[0.0, 1.0], 
                        [-1.0, 0.0]]),
        "M4": np.array([[-1.0, 0.0], 
                        [0.0, 1.0]]),
        "M5": np.array([[1.0, 0.0], 
                        [0.0, -1.0]]),
    }
    corner = np.array([3.0, 1.0])

    print("\n=== Part 5: Transforming Corner (3, 1) ===")
    for name, mat in matrices.items():
        print(f"{name}: {mat @ corner}")


# Part 6 - Bonus
def run_part_6_bonus() -> None:
    """Run Part 6 (Bonus): Verify rotation matrix group and orthogonality properties."""
    r30 = rotation(30)
    r60 = rotation(60)
    r90 = rotation(90)
    r_m30 = rotation(-30)

    print("\n=== Part 6 (Bonus): Rotation Matrix Properties ===")
    print("rotation(30) @ rotation(60) == rotation(90):", np.allclose(r30 @ r60, r90))
    print("inv(rotation(30)) == rotation(-30):", np.allclose(np.linalg.inv(r30), r_m30))
    print("inv(rotation(30)) == rotation(30).T:", np.allclose(np.linalg.inv(r30), r30.T))


def main() -> None:
    P = np.array([[1.0, 3.0, 3.0, 1.0],
                  [1.0, 1.0, 2.0, 2.0]], dtype=float)
    R = rotation(30)

    run_part_1_and_2(P, R)
    run_part_3(P, R)
    run_part_4(R)
    run_part_5()
    run_part_6_bonus()


if __name__ == "__main__":
    main()
