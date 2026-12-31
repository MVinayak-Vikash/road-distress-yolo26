import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

INPUT_DIR = "sample_images"
OUTPUT_DIR = os.path.join("outputs", "module1_normalized")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def shadow_invariant_normalize(bgr_img):
    """
    Removes uneven road shadows using YCbCr luminance division + CLAHE.
    """
    # 1. Convert BGR to YCrCb (separates brightness Y from color Cr, Cb)
    ycrcb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)

    # 2. Estimate smooth illumination/shadow field using a large Gaussian blur
    illumination = cv2.GaussianBlur(y, (0, 0), sigmaX=35)
    illumination = np.clip(illumination, 1, 255)  # avoid divide-by-zero

    # 3. Divide out shadows to flatten lighting across the road
    y_shadow_free = cv2.divide(y, illumination, scale=128)

    # 4. Apply CLAHE to boost local contrast of potholes and cracks
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    y_enhanced = clahe.apply(y_shadow_free)

    # 5. Merge back with original color channels and convert to BGR
    merged = cv2.merge((y_enhanced, cr, cb))
    normalized_bgr = cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)
    return normalized_bgr, y, y_enhanced


def main():
    images = sorted([
        f for f in os.listdir(INPUT_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    if not images:
        print("No images found in sample_images/!")
        return

    print(f"Processing {len(images)} Indian road images...")
    preview_pairs = []

    for idx, filename in enumerate(images):
        img_path = os.path.join(INPUT_DIR, filename)
        bgr = cv2.imread(img_path)
        if bgr is None:
            continue

        norm_bgr, _, _ = shadow_invariant_normalize(bgr)

        # Save normalized image
        cv2.imwrite(os.path.join(OUTPUT_DIR, filename), norm_bgr)

        # Keep first 4 images for a report comparison grid
        if idx < 4:
            preview_pairs.append((
                filename,
                cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2RGB),
            ))

    # Save side-by-side comparison figure for your report
    fig, axes = plt.subplots(len(preview_pairs), 2, figsize=(10, 3 * len(preview_pairs)))
    if len(preview_pairs) == 1:
        axes = [axes]

    for row, (name, raw_rgb, norm_rgb) in enumerate(preview_pairs):
        axes[row][0].imshow(raw_rgb)
        axes[row][0].set_title(f"Original: {name}")
        axes[row][0].axis("off")

        axes[row][1].imshow(norm_rgb)
        axes[row][1].set_title("Shadow-Invariant Normalized (YCbCr + CLAHE)")
        axes[row][1].axis("off")

    plt.tight_layout()
    comparison_path = os.path.join("outputs", "module1_comparison.png")
    plt.savefig(comparison_path, dpi=150)
    plt.close()

    print(f"Done! Normalized images saved to: {OUTPUT_DIR}")
    print(f"Comparison figure saved to: {comparison_path}")


if __name__ == "__main__":
    main()