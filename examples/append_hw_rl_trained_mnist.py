"""Append original trained MNIST MLP/CNN as two private heldout RL tasks.

No synthesis, download, training or copying model weights into the repo.
New manifest uses absolute original asset paths and a create-only local
directory for canonical selected input arrays. The existing base catalog
is unchanged. Choose the root under an ignored private build directory.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from rl_environment.experiments.hardware_campaign import TASK_SCHEMA, read_tasks
from rl_environment.experiments.hardware_regimes import onnx_structure_sha256
from rl_environment.experiments.hardware_trained_assets import load_asset


def append_mnist(base_manifest, mlp_directory, cnn_directory, destination, *, samples_per_task=8):
    base = read_tasks(base_manifest)
    if any(t.trained_mnist_directory is not None for t in base):
        raise ValueError("Base catalog already contains trained MNIST assets")
    if len(base) > 510 or any(t.id in ("test_trained_mnist_mlp", "test_trained_mnist_cnn") for t in base):
        raise ValueError("Base catalog cannot accept two unique application tasks")
    cohorts = {(t.part, t.resource_caps, t.max_absolute_error, t.initial_clock_ns,
                t.max_parallel_units) for t in base}
    if len(cohorts) != 1:
        raise ValueError("Trained-model supplement requires one matched fixed hardware cohort")
    part, caps, error, clock, parallel = next(iter(cohorts))
    checked = [load_asset(directory, sample_count=samples_per_task, expected_kind=kind)
               for directory, kind in ((mlp_directory, "mlp"), (cnn_directory, "cnn"))]
    graphs = {onnx_structure_sha256(t.onnx) for t in base}
    for root, _, _, _, _, _ in checked:
        digest = onnx_structure_sha256(root / "model.onnx")
        if digest in graphs:
            raise ValueError("Trained application graph overlaps base or other application graph")
        graphs.add(digest)
    dest = Path(destination).expanduser().absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Trained benchmark output is create-only")
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Copy task references, never weights or original label arrays.
    rows = [{"id": t.id, "split": t.split, "onnx": str(t.onnx), "samples": str(t.samples),
             "part": t.part, "resource_caps": list(t.resource_caps),
             "max_absolute_error": t.max_absolute_error, "initial_clock_ns": t.initial_clock_ns,
             "max_parallel_units": t.max_parallel_units} for t in base]
    with TemporaryDirectory(dir=dest.parent, prefix=".trained-rl-") as tmp:
        stage = Path(tmp)
        provenance = {}
        for root, samples, _, kind, digest, receipt in checked:
            name = f"test_trained_mnist_{kind}"
            sample_name = name + ".npy"
            with (stage / sample_name).open("xb") as f:
                np.save(f, samples, allow_pickle=False)
            rows.append({"id": name, "split": "test", "onnx": str(root / "model.onnx"),
                         "samples": sample_name, "part": part, "resource_caps": list(caps),
                         "max_absolute_error": error, "initial_clock_ns": clock,
                         "max_parallel_units": parallel, "trained_mnist_directory": str(root)})
            provenance[name] = {**receipt, "asset_digest": digest}
        path = stage / "tasks.json"
        path.write_text(json.dumps({"schema": TASK_SCHEMA, "tasks": rows}, indent=2, sort_keys=True)+"\n")
        verified = read_tasks(path)
        if [t.trained_mnist_asset_sha256 for t in verified[-2:]] != [v[4] for v in checked]:
            raise ValueError("Original trained asset provenance changed during manifest preparation")
        (stage / "application_provenance.json").write_text(json.dumps({
            "schema": "fpgai-research/rl-trained-application-supplement/v1",
            "assets": provenance, "original_model_weights_preserved": True,
            "native_calls": 0, "native_classification_accuracy_measured": False,
            "private_model_payloads_copied": False}, indent=2, sort_keys=True)+"\n")
        if dest.exists() or dest.is_symlink():
            raise FileExistsError("Trained benchmark output appeared during preparation")
        stage.rename(dest)
    return dest / "tasks.json"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-manifest", required=True)
    parser.add_argument("--mlp-directory", required=True)
    parser.add_argument("--cnn-directory", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--samples-per-task", type=int, default=8)
    args = parser.parse_args(argv)
    path = append_mnist(args.base_manifest, args.mlp_directory, args.cnn_directory,
                        args.output, samples_per_task=args.samples_per_task)
    print(json.dumps({"manifest": str(path), "native_calls": 0,
                      "native_classification_accuracy_measured": False}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
