"""Original trained MNIST asset admission for RL heldout tasks.

Reuse the compiler research asset contract; do not train, download, change
weights, call Vitis, or infer native classification accuracy. The selected
inputs are a deterministic prefix of the original private evaluation set.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from fpgai_research.experiments.mnist_assets import _validate, _sha
from fpgai_research.validation.samples import normalize_samples


def load_asset(directory, *, sample_count, expected_kind=None):
    root = Path(directory).expanduser().absolute()
    if type(sample_count) is not int or not 1 <= sample_count <= 256:
        raise ValueError("Selected MNIST sample count must be 1..256")
    metadata_path = root / "metadata.json"
    if root.is_symlink() or metadata_path.is_symlink() or not metadata_path.is_file():
        raise ValueError("Missing or linked trained MNIST asset metadata")
    raw = metadata_path.read_bytes()
    metadata = json.loads(raw)
    kind = metadata.get("kind")
    if kind not in ("mlp", "cnn") or (expected_kind is not None and kind != expected_kind):
        raise ValueError("Expected original trained MNIST MLP or CNN asset")
    checked = _validate(root, kind, check_onnx=True)
    if sample_count > checked["sample_count"]:
        raise ValueError("Requested prefix exceeds original evaluation sample count")
    inputs = np.load(root / "inputs.npy", allow_pickle=False)
    samples = np.ascontiguousarray(normalize_samples(inputs, (1, 1, 28, 28))[:sample_count])
    labels = np.load(root / "labels.npy", allow_pickle=False)[:sample_count].copy()
    if samples.dtype != np.float32 or len(samples) != sample_count or len(labels) != sample_count:
        raise ValueError("Original selected MNIST inputs or labels disagree")
    if metadata_path.read_bytes() != raw or any(
        _sha(root / name) != digest for name, digest in checked["files_sha256"].items()
    ):
        raise ValueError("Trained MNIST asset changed while validating")
    provenance = {
        "kind": kind, "metadata_sha256": sha256(raw).hexdigest(),
        "original_files_sha256": checked["files_sha256"],
        "selected_prefix_samples": sample_count,
        "original_sample_count": checked["sample_count"],
        "training_onnx_conformance_recorded": True,
        "native_classification_accuracy_measured": False,
    }
    digest = sha256(json.dumps(provenance, sort_keys=True, separators=(",", ":"),
                               allow_nan=False).encode()).hexdigest()
    return root, samples, labels, kind, digest, provenance


def verify_asset_task(directory, onnx_path, sample_path):
    actual = np.load(sample_path, allow_pickle=False)
    if (actual.dtype != np.float32 or actual.ndim != 5
            or tuple(actual.shape[1:]) != (1, 1, 28, 28) or not actual.flags.c_contiguous):
        raise ValueError("Trained MNIST RL samples require canonical N x 1 x 1 x 28 x 28 layout")
    root, samples, _, kind, digest, _ = load_asset(directory, sample_count=len(actual))
    if _sha(Path(onnx_path)) != _sha(root / "model.onnx") or not np.array_equal(actual, samples):
        raise ValueError("RL task does not reproduce original trained model and exact sample prefix")
    return kind, digest
