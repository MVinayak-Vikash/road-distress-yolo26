import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import wiener

INPUT_DIR = os.path.join("outputs", "module1_normalized")
OUTPUT_DIR = os.path.join("outputs", "module2_3_morphology")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def add_gaussian_noise(gray_img, sigma=20):
    noise = np.random.normal(0, sigma, gray_img.shape)
    noisy = np.clip(gray_img.astype(np.float32) + noise, 0, 255)
    return noisy.astype(np.uint8)


def compute_2d_dft_spectrum(gray_img):
    f = np.fft.fft2(gray_img)
    fshift = np.fft.fftshift(f)
    magnitude = 20 * np.log(np.abs(fshift) + 1)
    return cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def process_image(bgr_img):
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)

    # 1. Module 2: Median filter (removes asphalt gravel grain) + 2D DFT
    denoised = cv2.medianBlur(gray, 5)
    dft_spectrum = compute_2d_dft_spectrum(denoised)

    # 2. Module 3: Noise restoration demo (Gaussian noise -> Wiener filter)
    noisy = add_gaussian_noise(gray, sigma=20)
    restored = np.clip(wiener(noisy.astype(np.float64), (5, 5)), 0, 255).astype(np.uint8)

    # 3. Module 3 & 4: Focus on bottom 65% (road area, ignoring sky/trees)
    h, w = denoised.shape
    roi_mask = np.zeros_like(denoised)
    roi_mask[int(h * 0.35):, :] = 255

    # Otsu thresholding (inverted so dark potholes become white)
    _, thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    thresh = cv2.bitwise_and(thresh, roi_mask)

    # Morphological Opening (remove tiny specks) + Closing (fill pothole holes)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    opened = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

    # Boundary Extraction: A - erode(A)
    eroded = cv2.erode(closed, kernel, iterations=1)
    boundary = cv2.subtract(closed, eroded)

    return {
        "gray": gray,
        "dft": dft_spectrum,
        "noisy": noisy,
        "restored": restored,
        "morph_mask": closed,
        "boundary": boundary,
    }


def main():
    images = sorted([
        f for f in os.listdir(INPUT_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    if not images:
        print("No images found in outputs/module1_normalized/!")
        return

    print(f"Running Module 2 & 3 on {len(images)} normalized images...")

    for idx, filename in enumerate(images):
        img = cv2.imread(os.path.join(INPUT_DIR, filename))
        if img is None:
            continue

        res = process_image(img)
        cv2.imwrite(os.path.join(OUTPUT_DIR, f"mask_{filename}"), res["morph_mask"])

        # Save a full 6-panel report figure for the first image
        if idx == 0:
            fig, axes = plt.subplots(2, 3, figsize=(14, 8))
            panels = [
                (res["gray"], "1. Normalized Grayscale"),
                (res["dft"], "2. 2D DFT Magnitude Spectrum"),
                (res["noisy"], "3. Synthetic Gaussian Noise"),
                (res["restored"], "4. Wiener Restored"),
                (res["morph_mask"], "5. Otsu + Morphological Closing"),
                (res["boundary"], "6. Boundary Extraction (A - erode(A))"),
            ]
            for ax, (im, title) in zip(axes.flat, panels):
                ax.imshow(im, cmap="gray")
                ax.set_title(title)
                ax.axis("off")

            plt.tight_layout()
            summary_path = os.path.join("outputs", "module2_3_summary.png")
            plt.savefig(summary_path, dpi=150)
            plt.close()

    print(f"Done! Masks saved to: {OUTPUT_DIR}")
    print("Report figure saved to: outputs/module2_3_summary.png")


if __name__ == "__main__":
    main()