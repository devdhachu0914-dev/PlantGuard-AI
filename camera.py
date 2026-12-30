import cv2
import numpy as np
from predict import predict_frame
from collections import Counter, deque

camera = cv2.VideoCapture(0)

def draw_focus_box(img, bbox, color, thickness=2, corner_len=20):
    """Draws stylish corner brackets for the center leaf target area."""
    xmin, ymin, xmax, ymax = bbox
    
    # Corner brackets
    # Top-Left
    cv2.line(img, (xmin, ymin), (xmin + corner_len, ymin), color, thickness)
    cv2.line(img, (xmin, ymin), (xmin, ymin + corner_len), color, thickness)
    # Top-Right
    cv2.line(img, (xmax, ymin), (xmax - corner_len, ymin), color, thickness)
    cv2.line(img, (xmax, ymin), (xmax, ymin + corner_len), color, thickness)
    # Bottom-Left
    cv2.line(img, (xmin, ymax), (xmin + corner_len, ymax), color, thickness)
    cv2.line(img, (xmin, ymax), (xmin, ymax - corner_len), color, thickness)
    # Bottom-Right
    cv2.line(img, (xmax, ymax), (xmax - corner_len, ymax), color, thickness)
    cv2.line(img, (xmax, ymax), (xmax, ymax - corner_len), color, thickness)
    
    # Thin connecting outline
    cv2.rectangle(img, (xmin, ymin), (xmax, ymax), color, 1)


def generate_frames():
    disease_history = deque(maxlen=8)
    confidence_history = deque(maxlen=8)

    while True:
        success, frame = camera.read()
        if not success:
            break

        h, w, _ = frame.shape
        disease, confidence, bbox = predict_frame(frame)
        xmin, ymin, xmax, ymax = bbox

        disease_history.append(disease)
        confidence_history.append(confidence)

        most_common = Counter(disease_history).most_common(1)[0]
        stable_disease = most_common[0]
        count = most_common[1]

        if count >= 5 and stable_disease not in ["No leaf detected", "Please show leaf clearly"]:
            display_disease = stable_disease
            valid_conf = [c for d, c in zip(disease_history, confidence_history) if d == stable_disease and c > 0]
            display_confidence = sum(valid_conf) / len(valid_conf) if valid_conf else 0.0
            status_color = (0, 255, 0)  # Green
        else:
            display_disease = stable_disease
            display_confidence = 0.0
            status_color = (0, 0, 255)  # Red

        # 1. Draw Top Semi-Transparent Status Bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 75), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # 2. Draw Status & Disease Name
        cv2.putText(
            frame,
            f"Result: {display_disease}",
            (15, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            status_color,
            2,
            cv2.LINE_AA
        )

        # 3. Draw Confidence or Guidance line
        if display_confidence > 0:
            cv2.putText(
                frame,
                f"Confidence: {display_confidence:.2f}%",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )
        else:
            cv2.putText(
                frame,
                "Hold leaf steadily inside target box",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (200, 200, 200),
                1,
                cv2.LINE_AA
            )

        # 4. Draw Center Target Box
        draw_focus_box(frame, bbox, status_color, thickness=3, corner_len=25)

        # 5. Draw "PLACE LEAF HERE" badge cleanly BELOW the target box
        box_label = "PLACE LEAF HERE"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        (text_w, text_h), _ = cv2.getTextSize(box_label, font, font_scale, thickness)
        
        label_x = (xmin + xmax) // 2 - text_w // 2
        label_y = ymax + text_h + 12

        if label_y < h - 10:
            # Badge Background Pill
            cv2.rectangle(
                frame,
                (label_x - 8, label_y - text_h - 4),
                (label_x + text_w + 8, label_y + 4),
                (0, 0, 0),
                -1
            )
            cv2.rectangle(
                frame,
                (label_x - 8, label_y - text_h - 4),
                (label_x + text_w + 8, label_y + 4),
                status_color,
                1
            )
            cv2.putText(
                frame,
                box_label,
                (label_x, label_y),
                font,
                font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA
            )

        ret, buffer = cv2.imencode(".jpg", frame)
        frame_bytes = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame_bytes +
            b"\r\n"
        )