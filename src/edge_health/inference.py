import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from edge_health.domain import HealthState, InferenceResult
from edge_health.features import FEATURE_NAMES
from edge_health.filters import FILTER_SPEC


class ModelContractError(RuntimeError):
    pass


def _interpreter_class() -> type[Any]:
    try:
        from ai_edge_litert.interpreter import Interpreter

        return Interpreter
    except ImportError:
        try:
            import tensorflow as tf
        except ImportError as error:
            raise ModelContractError("install the edge runtime or TensorFlow") from error
        return tf.lite.Interpreter


class TFLiteHealthScorer:
    def __init__(
        self,
        model_path: str | Path,
        metadata_path: str | Path,
        expected_window_size: int,
    ) -> None:
        model_path = Path(model_path)
        metadata_path = Path(metadata_path)
        if not model_path.is_file() or not metadata_path.is_file():
            raise ModelContractError("model and metadata files are required")
        self.metadata = json.loads(metadata_path.read_text())
        if self.metadata["feature_names"] != FEATURE_NAMES:
            raise ModelContractError("runtime feature order does not match model metadata")
        if self.metadata.get("preprocessing") != FILTER_SPEC:
            raise ModelContractError("runtime filtering does not match model metadata")
        if self.metadata.get("window_size") != expected_window_size:
            raise ModelContractError("runtime window size does not match model metadata")
        expected_classes = [state.value for state in HealthState]
        if self.metadata.get("classes") != expected_classes:
            raise ModelContractError("runtime class order does not match model metadata")
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if digest != self.metadata["model_sha256"]:
            raise ModelContractError("model SHA-256 does not match metadata")
        self._mean = np.array(self.metadata["normalization"]["mean"], dtype=np.float32)
        self._scale = np.array(self.metadata["normalization"]["scale"], dtype=np.float32)
        self._classes = [HealthState(value) for value in expected_classes]
        self._interpreter = _interpreter_class()(model_path=str(model_path), num_threads=2)
        self._interpreter.allocate_tensors()
        self._input = self._interpreter.get_input_details()[0]
        self._output = self._interpreter.get_output_details()[0]

    def predict(self, features: np.ndarray) -> InferenceResult:
        if features.shape != (len(FEATURE_NAMES),):
            raise ModelContractError(f"expected {len(FEATURE_NAMES)} features")
        normalized = ((features - self._mean) / self._scale).astype(np.float32)[None, :]
        started = perf_counter()
        self._interpreter.set_tensor(self._input["index"], normalized)
        self._interpreter.invoke()
        probabilities = self._interpreter.get_tensor(self._output["index"])[0].astype(float)
        elapsed_ms = (perf_counter() - started) * 1_000
        selected = int(np.argmax(probabilities))
        probability_map = {
            state.value: round(float(probability), 6)
            for state, probability in zip(self._classes, probabilities, strict=True)
        }
        anomaly_score = 1.0 - probability_map[HealthState.HEALTHY]
        return InferenceResult(
            state=self._classes[selected],
            anomaly_score=round(anomaly_score, 6),
            probabilities=probability_map,
            inference_time_ms=round(elapsed_ms, 4),
            model_version=self.metadata["model_version"],
            model_sha256=self.metadata["model_sha256"],
        )
