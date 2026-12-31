import os
import csv
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

NORM_DIR = os.path.join("outputs", "module1_normalized")
MASK_DIR = os.path.join("outputs", "module2_3_morphology")
CSV_PATH = os.path.join("outputs", "module4_features.csv")
SUMMARY_PATH = os.path.join("outputs", "module4_summary.png")


def extract_glcm_features(gray_img):
    # Quantize to 32 gray levels for fast, stable GLCM computation
    quantized = (gray_img // 8).astype(np.uint8)
    glcm = graycomatrix(
        quantized,
        distances=[1, 2],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=32,
        symmetric=True,
        normed=True,
    )
    return {
        "glcm_contrast": float(np.mean(graycoprops(glcm, "contrast"))),
        "glcm_homogeneity": float(np.mean(graycoprops(glcm, "homogeneity"))),
        "glcm_energy": float(np.mean(graycoprops(glcm, "energy"))),
        "glcm_correlation": float(np.mean(graycoprops(glcm, "correlation"))),
    }


def extract_lbp_features(gray_img):
    lbp = local_binary_pattern(gray_img, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11), density=True)
    return lbp, float(np.mean(lbp)), float(np.std(lbp)), hist


def grade_severity(damage_ratio_pct):
    if damage_ratio_pct < 5.0:
        return "Minor"
    elif damage_ratio_pct < 15.0:
        return "Moderate"
    return "Severe"


def main():
    images = sorted([
        f for f in os.listdir(NORM_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    if not images:
        print("No images found in outputs/module1_normalized/!")
        return

    print(f"Extracting Module 4 features (Canny, GLCM, LBP, Severity) for {len(images)} images...")
    rows = []

    for idx, filename in enumerate(images):
        img_path = os.path.join(NORM_DIR, filename)
        mask_path = os.path.join(MASK_DIR, f"mask_{filename}")

        bgr = cv2.imread(img_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if bgr is None or mask is None:
            continue

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        # Focus on the bottom 65% road ROI for texture & severity calculations
        h, w = gray.shape
        road_roi = gray[int(h * 0.35):, :]
        mask_roi = mask[int(h * 0.35):, :]

        # 1. Canny Edge Detection
        canny = cv2.Canny(road_roi, 60, 150)

        # 2. GLCM & LBP Texture Descriptors
        glcm_feats = extract_glcm_features(road_roi)
        lbp_map, lbp_mean, lbp_std, _ = extract_lbp_features(road_roi)

        # 3. Region Descriptor & Severity Grading
        damaged_pixels = int(np.count_nonzero(mask_roi))
        total_road_pixels = int(mask_roi.size)
        damage_pct = (damaged_pixels / total_road_pixels) * 100.0
        severity = grade_severity(damage_pct)

        rows.append({
            "image": filename,
            "glcm_contrast": round(glcm_feats["glcm_contrast"], 4),
            "glcm_homogeneity": round(glcm_feats["glcm_homogeneity"], 4),
            "glcm_energy": round(glcm_feats["glcm_energy"], 4),
            "glcm_correlation": round(glcm_feats["glcm_correlation"], 4),
            "lbp_mean": round(lbp_mean, 4),
            "lbp_std": round(lbp_std, 4),
            "damage_area_pct": round(damage_pct, 2),
            "severity": severity,
        })

        # Save visual summary for the first image
        if idx == 0:
            fig, axes = plt.subplots(1, 3, figsize=(15, 4))
            axes[0].imshow(road_roi, cmap="gray")
            axes[0].set_title(f"Road ROI ({severity}: {damage_pct:.1f}%)")
            axes[0].axis("off")

            axes[1].imshow(canny, cmap="gray")
            axes[1].set_title("Canny Edge Map")
            axes[1].axis("off")

            axes[2].imshow(lbp_map, cmap="viridis")
            axes[2].set_title("LBP Texture Map")
            axes[2].axis("off")

            plt.tight_layout()
            plt.savefig(SUMMARY_PATH, dpi=150)
            plt.close()

    # Save all extracted features to CSV
    if rows:
        with open(CSV_PATH, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    print(f"Done! Feature table saved to: {CSV_PATH}")
    print(f"Visual summary saved to: {SUMMARY_PATH}")
    print("\nSample output (first 3 images):")
    for r in rows[:3]:
        print(f"  {r['image']} -> Contrast: {r['glcm_contrast']}, Homogeneity: {r['glcm_homogeneity']}, Area: {r['damage_area_pct']}% ({r['severity']})")


if __name__ == "__main__":
    main()