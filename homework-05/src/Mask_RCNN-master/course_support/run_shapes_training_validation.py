"""One-batch training evidence for the repository's synthetic Shapes sample.

This is a course verification helper, not a replacement Mask R-CNN model.
It imports the project's ShapesDataset and mrcnn.model implementation.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from keras.callbacks import Callback


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1] / "Mask_RCNN-master"
sys.path.insert(0, str(ROOT))

from mrcnn import model as modellib  # noqa: E402
from mrcnn import utils  # noqa: E402
from samples.shapes.shapes import ShapesConfig, ShapesDataset  # noqa: E402


class TinyShapesConfig(ShapesConfig):
    """Keep the original Shapes architecture but limit this verification run."""

    NAME = "shapes_one_batch"
    GPU_COUNT = 1
    IMAGES_PER_GPU = 1
    STEPS_PER_EPOCH = 1
    VALIDATION_STEPS = 1


def describe_array(value):
    value = np.asarray(value)
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "min": float(value.min()),
        "max": float(value.max()),
        "nonzero": int(np.count_nonzero(value)),
    }


class WeightUpdateEvidence(Callback):
    def __init__(self, layer_name):
        super().__init__()
        self.layer_name = layer_name
        self.before = None
        self.after_first_batch = None
        self.batch_logs = None

    def on_train_begin(self, logs=None):
        self.before = self.model.get_layer(self.layer_name).get_weights()[0].copy()

    def on_train_batch_end(self, batch, logs=None):
        if batch == 0:
            self.after_first_batch = self.model.get_layer(self.layer_name).get_weights()[0].copy()
            self.batch_logs = {key: float(value) for key, value in (logs or {}).items()}


def make_dataset(count, config):
    dataset = ShapesDataset()
    dataset.load_shapes(count, config.IMAGE_MIN_DIM, config.IMAGE_MAX_DIM)
    dataset.prepare()
    return dataset


def main():
    np.random.seed(7)
    random.seed(7)
    tf.random.set_seed(7)
    config = TinyShapesConfig()
    train_dataset = make_dataset(2, config)
    val_dataset = make_dataset(1, config)

    # Validate that visible mask pixels and masks converted to boxes agree.
    image = train_dataset.load_image(0)
    masks, class_ids = train_dataset.load_mask(0)
    boxes = utils.extract_bboxes(masks)
    mask_box_checks = []
    for index, box in enumerate(boxes):
        y1, x1, y2, x2 = [int(x) for x in box]
        inside = int(masks[y1:y2, x1:x2, index].sum())
        mask_box_checks.append({
            "instance": index,
            "class_id": int(class_ids[index]),
            "box_yxyx": [y1, x1, y2, x2],
            "mask_pixels_inside_box": inside,
            "mask_pixels_total": int(masks[:, :, index].sum()),
            "matches": inside == int(masks[:, :, index].sum()),
        })

    generator = modellib.DataGenerator(train_dataset, config, shuffle=False)
    batch_inputs, batch_outputs = generator[0]
    batch_summary = [describe_array(item) for item in batch_inputs]

    model = modellib.MaskRCNN("training", config, str(OUT / "shapes_logs"))
    layer_name = "mrcnn_class_logits"
    evidence = WeightUpdateEvidence(layer_name)
    model.train(
        train_dataset,
        val_dataset,
        learning_rate=config.LEARNING_RATE,
        epochs=1,
        layers="heads",
        custom_callbacks=[evidence],
    )

    checkpoints = sorted(Path(model.log_dir).glob("mask_rcnn_shapes_one_batch_*.h5"))
    if not checkpoints:
        raise RuntimeError("Keras fit ended without creating a Shapes checkpoint")
    checkpoint = checkpoints[-1]
    trained_kernel = model.keras_model.get_layer(layer_name).get_weights()[0].copy()
    first_batch_change = float(np.max(np.abs(evidence.after_first_batch - evidence.before)))

    # Rebuild and reload the checkpoint to verify that this artifact is usable.
    reloaded = modellib.MaskRCNN("training", config, str(OUT / "shapes_reload_logs"))
    reloaded.load_weights(str(checkpoint), by_name=True)
    reloaded_kernel = reloaded.keras_model.get_layer(layer_name).get_weights()[0]
    reload_difference = float(np.max(np.abs(reloaded_kernel - trained_kernel)))

    report = {
        "dataset": {
            "train_images": len(train_dataset.image_ids),
            "validation_images": len(val_dataset.image_ids),
            "sample_image": describe_array(image),
            "sample_masks": describe_array(masks),
            "mask_box_checks": mask_box_checks,
        },
        "data_generator": {
            "batch_input_count": len(batch_inputs),
            "batch_output_count": len(batch_outputs),
            "inputs": batch_summary,
        },
        "training": {
            "model_mode": model.mode,
            "steps_per_epoch": config.STEPS_PER_EPOCH,
            "validation_steps": config.VALIDATION_STEPS,
            "first_batch_logs": evidence.batch_logs,
            "tracked_layer": layer_name,
            "max_abs_weight_change_after_first_batch": first_batch_change,
            "checkpoint": str(checkpoint),
        },
        "reload": {
            "max_abs_difference_from_trained_kernel": reload_difference,
            "success": reload_difference == 0.0,
        },
    }
    report_path = OUT / "shapes_training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("report_path", report_path)


if __name__ == "__main__":
    main()
