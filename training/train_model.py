import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf

from edge_health.domain import HealthState
from edge_health.features import FEATURE_NAMES, WindowFeatureExtractor
from edge_health.filters import FILTER_SPEC, EwmaSensorFilter
from edge_health.simulator import EquipmentSimulator

SEED = 2026
WINDOW_SIZE = 32
SAMPLES_PER_CLASS = 500


def build_dataset() -> tuple[np.ndarray, np.ndarray]:
    features: list[np.ndarray] = []
    labels: list[int] = []
    for class_id, state in enumerate(HealthState):
        simulator = EquipmentSimulator("training-motor", seed=SEED + class_id * 1_000)
        for _ in range(SAMPLES_PER_CLASS):
            sensor_filter = EwmaSensorFilter()
            extractor = WindowFeatureExtractor(WINDOW_SIZE)
            for reading in simulator.window(state, WINDOW_SIZE):
                extractor.add(sensor_filter.apply(reading))
            features.append(extractor.extract())
            labels.append(class_id)
    return np.stack(features), np.array(labels, dtype=np.int32)


def confusion_matrix(expected: np.ndarray, predicted: np.ndarray, size: int) -> list[list[int]]:
    matrix = np.zeros((size, size), dtype=np.int32)
    for actual, guess in zip(expected, predicted, strict=True):
        matrix[actual, guess] += 1
    return matrix.tolist()


def main() -> None:
    tf.keras.utils.set_random_seed(SEED)
    features, labels = build_dataset()
    rng = np.random.default_rng(SEED)
    train_indexes: list[int] = []
    test_indexes: list[int] = []
    for class_id in range(len(HealthState)):
        indexes = np.flatnonzero(labels == class_id)
        rng.shuffle(indexes)
        split = int(len(indexes) * 0.8)
        train_indexes.extend(indexes[:split])
        test_indexes.extend(indexes[split:])
    train_x, train_y = features[train_indexes], labels[train_indexes]
    test_x, test_y = features[test_indexes], labels[test_indexes]
    mean = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    normalized_train = (train_x - mean) / scale
    normalized_test = (test_x - mean) / scale

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(len(FEATURE_NAMES),)),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(8, activation="relu"),
            tf.keras.layers.Dense(len(HealthState), activation="softmax"),
        ]
    )
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(normalized_train, train_y, epochs=25, batch_size=32, verbose=0)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    output_dir = Path("models")
    output_dir.mkdir(exist_ok=True)
    model_path = output_dir / "machine_health.tflite"
    model_path.write_bytes(tflite_model)
    digest = hashlib.sha256(tflite_model).hexdigest()

    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    predictions: list[int] = []
    for row in normalized_test.astype(np.float32):
        interpreter.set_tensor(input_detail["index"], row[None, :])
        interpreter.invoke()
        predictions.append(int(np.argmax(interpreter.get_tensor(output_detail["index"])[0])))
    predicted = np.array(predictions)
    matrix = confusion_matrix(test_y, predicted, len(HealthState))
    classes = [state.value for state in HealthState]
    recalls = {
        name: round(matrix[index][index] / sum(matrix[index]), 6)
        for index, name in enumerate(classes)
    }
    metadata = {
        "model_version": "synthetic-health-v1",
        "model_sha256": digest,
        "feature_names": FEATURE_NAMES,
        "normalization": {"mean": mean.tolist(), "scale": scale.tolist()},
        "preprocessing": FILTER_SPEC,
        "classes": classes,
        "window_size": WINDOW_SIZE,
        "training_seed": SEED,
        "training_source": "deterministic synthetic motor telemetry",
    }
    evaluation = {
        "model_version": metadata["model_version"],
        "model_sha256": digest,
        "test_samples": int(len(test_y)),
        "accuracy": round(float(np.mean(predicted == test_y)), 6),
        "per_class_recall": recalls,
        "confusion_matrix": matrix,
        "classes": classes,
        "scope": "synthetic pipeline validation only",
    }
    (output_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (output_dir / "evaluation.json").write_text(json.dumps(evaluation, indent=2) + "\n")
    print(json.dumps(evaluation, indent=2))


if __name__ == "__main__":
    main()
