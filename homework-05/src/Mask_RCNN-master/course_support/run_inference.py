"""Course helper: run the original project on three bundled COCO-style images."""
import json
import sys
from pathlib import Path

# This folder is <workspace>/course-evidence/MaskRCNN. Configure the original
# repository before importing mrcnn, so the helper has no machine-specific path.
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1] / "Mask_RCNN-master"
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from mrcnn.config import Config
from mrcnn import model as modellib


CLASS_NAMES = [
    "BG", "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut",
    "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
]


def imread_unicode(path):
    """Read sample images from Windows paths containing non-ASCII characters."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


class CocoInferenceConfig(Config):
    NAME = "coco_inference_cpu"
    GPU_COUNT = 1
    IMAGES_PER_GPU = 1
    NUM_CLASSES = 81


def draw_label(canvas, label_rects, label, color, x1, y1):
    (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    label_x = max(0, min(x1, canvas.shape[1] - text_w - 4))
    candidate_y = max(text_h + 4, min(y1 - 4, canvas.shape[0] - baseline - 4))
    for offset in range(0, canvas.shape[0], text_h + 6):
        test_y = min(canvas.shape[0] - baseline - 4, candidate_y + offset)
        rect = (label_x, test_y - text_h - 3, label_x + text_w + 4, test_y + baseline + 3)
        if not any(rect[0] < old[2] and rect[2] > old[0] and rect[1] < old[3] and rect[3] > old[1]
                   for old in label_rects):
            candidate_y = test_y
            break
    rect = (label_x, candidate_y - text_h - 3, label_x + text_w + 4, candidate_y + baseline + 3)
    label_rects.append(rect)
    cv2.rectangle(canvas, (rect[0], rect[1]), (rect[2], rect[3]), (0, 0, 0), -1)
    cv2.putText(canvas, label, (label_x + 2, candidate_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)


def run_one(model, image_path):
    image_bgr = imread_unicode(image_path)
    if image_bgr is None:
        raise FileNotFoundError(image_path)
    result = model.detect([cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)], verbose=0)[0]
    canvas, records, label_rects = image_bgr.copy(), [], []
    colors = [(0, 255, 0), (0, 165, 255), (255, 0, 0), (255, 0, 255)]
    for index, (box, class_id, score) in enumerate(zip(result["rois"], result["class_ids"], result["scores"])):
        color, mask = colors[index % len(colors)], result["masks"][:, :, index]
        canvas[mask] = (canvas[mask].astype(np.float32) * 0.65 + np.asarray(color, dtype=np.float32) * 0.35).astype(np.uint8)
        y1, x1, y2, x2 = [int(value) for value in box]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        name = CLASS_NAMES[int(class_id)]
        draw_label(canvas, label_rects, f"{name} {float(score):.3f}", color, x1, y1)
        records.append({"class_id": int(class_id), "class_name": name, "score": round(float(score), 6),
                        "box_yxyx": [y1, x1, y2, x2], "mask_pixels": int(mask.sum())})
    image_out = OUT / f"mask_rcnn_{image_path.stem}_prediction.jpg"
    ok, encoded = cv2.imencode(".jpg", canvas)
    if not ok:
        raise RuntimeError("Could not encode prediction image")
    encoded.tofile(str(image_out))
    json_out = OUT / f"mask_rcnn_{image_path.stem}_prediction.json"
    json_out.write_text(json.dumps({"image": str(image_path), "count": len(records), "detections": records}, indent=2), encoding="utf-8")
    print("image", image_path.name, "detections", len(records))
    print("image_output", image_out)
    print("json_output", json_out)


def main():
    model = modellib.MaskRCNN("inference", CocoInferenceConfig(), str(OUT / "logs"))
    model.load_weights(str(ROOT / "mask_rcnn_coco.h5"), by_name=True)
    for name in ["12283150_12d37e6389_z.jpg", "2383514521_1fc8d7b0de_z.jpg", "3862500489_6fd195d183_z.jpg"]:
        run_one(model, ROOT / "images" / name)


if __name__ == "__main__":
    main()
