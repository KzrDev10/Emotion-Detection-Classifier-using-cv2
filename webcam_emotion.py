import time
import cv2

from inference import EmotionPredictor, expand_box


def main():
    predictor = EmotionPredictor(
        checkpoint_path="best_mobilenetv3_fer.pt",
        metadata_path="metadata.json",
    )

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        raise RuntimeError(f"Failed to load Haar cascade from {cascade_path}")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Webcam index 0 could not be opened.")

    prev_time = time.perf_counter()
    fps = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            now = time.perf_counter()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else 1.0 / dt

            frame_h, frame_w = frame.shape[:2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.2,
                minNeighbors=5,
                minSize=(60, 60),
            )

            if len(faces) > 0:
                x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
                x1, y1, x2, y2 = expand_box(x, y, w, h, frame_w, frame_h, predictor.pad_ratio)
                face_crop = frame[y1:y2, x1:x2]

                result = predictor.predict_crop(face_crop)
                color = (0, 200, 0) if result["label"] != "uncertain" else (0, 180, 255)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                caption = (
                    f"{result['label']} ({result['top_conf']:.0%}) | "
                    f"2nd: {result['second_class']} ({result['second_conf']:.0%})"
                )
                cv2.putText(
                    frame,
                    caption,
                    (x1, max(26, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )
            else:
                predictor.reset_smoothing()

            cv2.putText(
                frame,
                f"CPU FPS: {fps:.1f}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            cv2.imshow("Emotion Recognition system (Press Q to quit)", frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()