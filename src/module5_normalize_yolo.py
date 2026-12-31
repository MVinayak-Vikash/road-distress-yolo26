import os
import shutil
import cv2
import numpy as np

SRC_DIR = os.path.join("data", "yolo_dataset")
DST_DIR = os.path.join("data", "yolo_normalized")


def shadow_invariant_normalize(bgr_img):
    ycrcb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    illumination = np.clip(cv2.GaussianBlur(y, (0, 0), sigmaX=35), 1, 255)
    y_shadow_free = cv2.divide(y, illumination, scale=128)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    y_enhanced = clahe.apply(y_shadow_free)
    return cv2.cvtColor(cv2.merge((y_enhanced, cr, cb)), cv2.COLOR_YCrCb2BGR)


def main():
    for split in ["train", "val"]:
        os.makedirs(os.path.join(DST_DIR, "images", split), exist_ok=True)
        shutil.copytree(
            os.path.join(SRC_DIR, "labels", split),
            os.path.join(DST_DIR, "labels", split),
            dirs_exist_ok=True,
        )

        img_src = os.path.join(SRC_DIR, "images", split)
        img_dst = os.path.join(DST_DIR, "images", split)
        files = [f for f in os.listdir(img_src) if f.lower().endswith((".jpg", ".jpeg", ".png"))]

        print(f"Normalizing {len(files)} {split} images...")
        for f in files:
            img = cv2.imread(os.path.join(img_src, f))
            if img is not None:
                cv2.imwrite(os.path.join(img_dst, f), shadow_invariant_normalize(img))

    abs_dst = os.path.abspath(DST_DIR).replace("\\", "/")
    yaml_path = os.path.join(DST_DIR, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"path: {abs_dst}\ntrain: images/train\nval: images/val\nnames:\n  0: Pothole\n")

    print(f"Done! Shadow-normalized YOLO dataset ready at: {DST_DIR}")


if __name__ == "__main__":
    main()