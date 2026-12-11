"""
Build data/visual_bmi_annotations.csv from the VisualBMI images.

The VisualBMI images are not redistributed here: download the dataset from Kaggle
(abidur14004/visual-bmi, MIT license) and unpack it so that the images sit under
data/visual_bmi/. Each file name carries the person, the image, the weight in pounds,
the height in inches and the sex, e.g. 2a42h0_h6VenpC_225_71_false_30_1.0.jpg is
person 2a42h0, image h6VenpC, 225 lb, 71 in, not female. BMI is 703 * lb / in^2.

Then run body_shape_tratament.py, which writes data/new_visual_bmi.csv (image_name, bmi)
and trains the classifier from it.

Usage (from this folder): python build_visual_bmi_annotations.py [--images data/visual_bmi]
"""
import argparse
import csv
import os

FIELDS = ["image_name", "person_id", "image_id", "weight_lb", "height_in", "is_female", "bmi"]


def parse_name(file_name: str) -> dict:
    """Fields encoded in a VisualBMI file name."""
    parts = os.path.splitext(os.path.basename(file_name))[0].split("_")
    weight, height = float(parts[2]), float(parts[3])
    return {"person_id": parts[0], "image_id": parts[1], "weight_lb": weight, "height_in": height,
            "is_female": parts[4].lower() == "true", "bmi": round(703 * weight / height ** 2, 2)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--images", default=os.path.join("data", "visual_bmi"))
    parser.add_argument("--out", default=os.path.join("data", "visual_bmi_annotations.csv"))
    args = parser.parse_args()
    rows = []
    for root, _, files in os.walk(args.images):
        for name in sorted(files):
            if name.lower().endswith((".jpg", ".jpeg", ".png")):
                path = "./" + os.path.join(root, name).replace(os.sep, "/").lstrip("./")
                rows.append({"image_name": path, **parse_name(name)})
    if not rows:
        print(f"no images under {args.images}; download VisualBMI from Kaggle first")
        return 1
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} images -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
