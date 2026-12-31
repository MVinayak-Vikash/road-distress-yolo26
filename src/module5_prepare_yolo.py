import os
import random
import shutil
import xml.etree.ElementTree as ET
import cv2

RAW_DATA_DIR = "data"
YOLO_DIR = os.path.join("data", "yolo_dataset")
CLASS_MAP = {"D40": 0}  # D40 = Pothole


def find_image_and_xml_dirs(base_dir):
    img_dir, xml_dir = None, None
    for root, dirs, files in os.walk(base_dir):
        if "yolo_dataset" in root:
            continue
        if any(f.lower().endswith((".jpg", ".jpeg", ".png")) for f in files) and img_dir is None:
            img_dir = root
        if any(f.lower().endswith(".xml") for f in files) and xml_dir is None:
            xml_dir = root
    return img_dir, xml_dir


def convert_xml_to_yolo(xml_path, img_w, img_h):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    lines = []

    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        if name not in CLASS_MAP:
            continue
        cls_id = CLASS_MAP[name]
        bbox = obj.find("bndbox")
        xmin = float(bbox.find("xmin").text)
        ymin = float(bbox.find("ymin").text)
        xmax = float(bbox.find("xmax").text)
        ymax = float(bbox.find("ymax").text)

        # Convert to normalized YOLO format: class x_center y_center width height
        x_center = ((xmin + xmax) / 2.0) / img_w
        y_center = ((ymin + ymax) / 2.0) / img_h
        w = (xmax - xmin) / img_w
        h = (ymax - ymin) / img_h

        # Clamp to [0, 1]
        x_center = max(0.0, min(1.0, x_center))
        y_center = max(0.0, min(1.0, y_center))
        w = max(0.0, min(1.0, w))
        h = max(0.0, min(1.0, h))

        lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}")

    return lines


def main():
    img_dir, xml_dir = find_image_and_xml_dirs(RAW_DATA_DIR)
    if not img_dir or not xml_dir:
        print("Could not find images/ or xmls/ inside data/. Check your extracted Kaggle folder.")
        return

    print(f"Found images in: {img_dir}")
    print(f"Found XMLs in:   {xml_dir}")

    # Create YOLO folder structure
    for split in ["train", "val"]:
        os.makedirs(os.path.join(YOLO_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(YOLO_DIR, "labels", split), exist_ok=True)

    all_images = [
        f for f in os.listdir(img_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    random.seed(42)
    random.shuffle(all_images)

    split_idx = int(len(all_images) * 0.8)
    splits = {
        "train": all_images[:split_idx],
        "val": all_images[split_idx:],
    }

    converted_count = 0
    for split_name, files in splits.items():
        for filename in files:
            stem = os.path.splitext(filename)[0]
            src_img = os.path.join(img_dir, filename)
            src_xml = os.path.join(xml_dir, f"{stem}.xml")

            if not os.path.exists(src_xml):
                continue

            img = cv2.imread(src_img)
            if img is None:
                continue
            h, w = img.shape[:2]

            yolo_lines = convert_xml_to_yolo(src_xml, w, h)
            if not yolo_lines:
                continue

            # Copy image & write YOLO label
            shutil.copy2(src_img, os.path.join(YOLO_DIR, "images", split_name, filename))
            dst_txt = os.path.join(YOLO_DIR, "labels", split_name, f"{stem}.txt")
            with open(dst_txt, "w") as f:
                f.write("\n".join(yolo_lines))

            converted_count += 1

    # Write data.yaml
    yaml_path = os.path.join(YOLO_DIR, "data.yaml")
    abs_yolo_dir = os.path.abspath(YOLO_DIR).replace("\\", "/")
    yaml_content = (
        f"path: {abs_yolo_dir}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: Pothole\n"
    )
    with open(yaml_path, "w") as f:
        f.write(yaml_content)

    print(f"\nDone! Converted {converted_count} labeled Indian road images.")
    print(f"YOLO dataset ready at: {YOLO_DIR}")
    print(f"Config saved to:       {yaml_path}")


if __name__ == "__main__":
    main()