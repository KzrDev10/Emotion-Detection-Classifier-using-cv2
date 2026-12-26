import argparse
from pathlib import Path

import cv2
import numpy as np

from inference import EmotionPredictor, expand_box


def detect_largest_face(bgr: np.ndarray, pad_ratio: float = 0.15):
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.15,
        minNeighbors=4,
        minSize=(40, 40),
    )
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    fh, fw = bgr.shape[:2]
    return expand_box(x, y, w, h, fw, fh, pad_ratio)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_path", help="Path to a test image")
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Skip face detection (use for already-cropped FER-2013 images)",
    )
    parser.add_argument(
        "--save-crop",
        default="debug_crop.png",
        help="Save the exact crop fed to the model",
    )
    args = parser.parse_args()

    img_path = Path(args.image_path)
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")

    predictor = EmotionPredictor(
        checkpoint_path="best_mobilenetv3_fer.pt",
        metadata_path="metadata.json",
    )
    predictor.reset_smoothing()

    if args.raw:
        crop = bgr
        box_info = "raw full image"
    else:
        box = detect_largest_face(bgr, predictor.pad_ratio)
        if box is None:
            print("No face detected; falling back to full image (results may be noisy).")
            crop = bgr
            box_info = "fallback full image"
        else:
            x1, y1, x2, y2 = box
            crop = bgr[y1:y2, x1:x2]
            box_info = f"face box ({x1}, {y1}, {x2}, {y2})"

    cv2.imwrite(args.save_crop, crop)
    result = predictor.predict_crop(crop)

    print(f"Image: {img_path} | Input: {box_info} | Saved crop: {args.save_crop}")
    print(f"Decision: {result['label']} (top={result['top_class']} {result['top_conf']:.2%})")

    ranked = np.argsort(result["probs"])[::-1]
    for idx in ranked:
        cls = predictor.classes[int(idx)]
        prob = float(result["probs"][int(idx)])
        print(f"  {cls:<10} {prob:.4f}")


if __name__ == "__main__":
    main()