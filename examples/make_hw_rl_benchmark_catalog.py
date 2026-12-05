"""Create disjoint parameterized synthetic ONNX optimization benchmark tasks.

No vendor execution or task qualification; source preflight is separate.
"""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import json
import numpy as np
from rl_environment.experiments.hardware_campaign import TASK_SCHEMA, read_tasks
from rl_environment.experiments.hardware_regimes import onnx_structure_sha256, onnx_topology_sha256
from examples.make_hw_rl_scenario_demo import CAPS


def _model(family, spec, seed):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    rng = np.random.default_rng(seed)
    nodes, initializers = [], []

    def weight(name, shape):
        arr = rng.integers(-4, 5, size=shape).astype(np.float32) / np.float32(128.)
        initializers.append(numpy_helper.from_array(arr, name=name))
        return name

    def node(op, inputs, out, **attrs):
        nodes.append(helper.make_node(op, inputs, [out], name=out, **attrs))

    if family == "dense":
        width, hidden, out, gemm = spec
        input_shape, output_shape = [1, width], [1, out]
        if gemm:
            node("Gemm", ["x", weight("w0", (width, hidden)),
                          weight("b0", (hidden,))], "h")
        else:
            node("MatMul", ["x", weight("w0", (width, hidden))], "h")
        node("Relu", ["h"], "r")
        node("MatMul", ["r", weight("w1", (hidden, out))], "y")
    else:
        height, width, channels, filters, kernel, stride = spec
        input_shape, output_shape = [1, channels, height, width], [1, 3]
        pad = kernel // 2
        node("Conv", ["x", weight("w0", (filters, channels, kernel, kernel)),
                      weight("b0", (filters,))], "c",
             pads=[pad]*4, strides=[stride]*2)
        node("Relu", ["c"], "r")
        node("Flatten", ["r"], "f", axis=1)
        features = filters * ((height + stride - 1)//stride) * ((width + stride - 1)//stride)
        node("MatMul", ["f", weight("w1", (features, 3))], "y")
    graph = helper.make_graph(
        nodes, family,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, input_shape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, output_shape)],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)],
                              producer_name="fpgai-rl-benchmark-synthetic")
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    return model, input_shape


DIVERSE_TEMPLATES = {
    "dense": ("chain", "deep", "residual", "parallel_heldout"),
    "conv": ("chain", "two_conv", "pool", "residual_heldout"),
}


def _diverse_model(family, template, spec, seed):
    """Static supported operator compositions; no pretrained weights."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    rng = np.random.default_rng(seed)
    nodes, initializers = [], []

    def weight(name, shape, *, bias=False):
        fanin = int(np.prod(shape[1:])) if len(shape) == 4 else int(shape[0])
        scale = .05 if bias else min(.25, 1. / np.sqrt(fanin))
        values = rng.uniform(-scale, scale, size=shape).astype(np.float32)
        initializers.append(numpy_helper.from_array(values, name=name))
        return name

    def node(op, inputs, out, **attrs):
        nodes.append(helper.make_node(op, inputs, [out], name=out, **attrs))
        return out

    def mm(source, out, n, k):
        return node("MatMul", [source, weight(out+"_w", (n, k))], out)

    def gemm(source, out, n, k):
        return node("Gemm", [source, weight(out+"_w", (n, k)),
                             weight(out+"_b", (k,), bias=True)], out)

    def conv(source, out, cin, cout, k, stride):
        return node("Conv", [source, weight(out+"_w", (cout, cin, k, k)),
                             weight(out+"_b", (cout,), bias=True)], out,
                    pads=[k//2]*4, strides=[stride]*2)

    if family == "dense":
        width, hidden, out = spec
        input_shape, output_shape = [1, width], [1, out]
        if template == "chain":
            h = node("Relu", [gemm("x", "h", width, hidden)], "r")
        elif template == "deep":
            h = node("Relu", [mm("x", "h", width, hidden)], "r")
            h = node("Relu", [mm(h, "h2", hidden, hidden)], "r2")
        elif template == "residual":
            h = node("Relu", [mm("x", "h", width, hidden)], "r")
            transformed = mm(h, "h2", hidden, hidden)
            h = node("Add", [h, transformed], "skip")
        elif template == "parallel_heldout":
            left = mm("x", "left", width, hidden)
            right = gemm("x", "right", width, hidden)
            h = node("Relu", [node("Add", [left, right], "merge")], "r")
        else:
            raise ValueError("Unknown dense topology template")
        mm(h, "y", hidden, out)
    elif family == "conv":
        height, width, channels, filters, kernel, stride = spec
        input_shape, output_shape = [1, channels, height, width], [1, 3]
        h = node("Relu", [conv("x", "c0", channels, filters, kernel, stride)], "r0")
        oh, ow = (height+stride-1)//stride, (width+stride-1)//stride
        if template == "two_conv":
            h = node("Relu", [conv(h, "c1", filters, filters, 1, 1)], "r1")
        elif template == "pool":
            h = node("MaxPool", [h], "p", kernel_shape=[2,2], strides=[2,2])
            oh, ow = oh//2, ow//2
        elif template == "residual_heldout":
            transformed = conv(h, "c1", filters, filters, 1, 1)
            h = node("Relu", [node("Add", [h, transformed], "skip")], "r1")
        elif template != "chain":
            raise ValueError("Unknown convolutional topology template")
        h = node("Flatten", [h], "f", axis=1)
        mm(h, "y", filters*oh*ow, 3)
    else:
        raise ValueError("Unknown synthetic benchmark family")
    graph = helper.make_graph(nodes, family+"_"+template,
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, input_shape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, output_shape)],
        initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)],
                              producer_name="fpgai-rl-topology-diverse-synthetic")
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    return model, input_shape


def _diverse_schedule(family, pool, counts, rng):
    templates = DIVERSE_TEMPLATES[family]
    pools = {t: list(rng.permutation(len(pool))) for t in templates}
    used = {t: 0 for t in templates}
    for split, count in zip(("train", "validation", "test"), counts):
        for j in range(count):
            if split == "test" and j % 2 == 0:
                template = templates[-1]
            else:
                index = j//2 if split == "test" else j
                template = templates[index % (len(templates)-1)]
            cursor = used[template]
            if cursor >= len(pool):
                raise ValueError("Topology-specific parameter space exhausted")
            spec = pool[int(pools[template][cursor])]
            used[template] += 1
            yield split, j, template, spec


def _input_samples(shape, count, seed, *, stress):
    if not stress:
        return np.random.default_rng(seed).uniform(-.25, .25, size=(count, *shape)).astype(np.float32)
    values = np.random.default_rng(seed).uniform(-.75, .75, size=(count, *shape)).astype(np.float32)
    values[0].fill(0.)
    values[1].fill(.75)
    if count > 2:
        values[2].fill(-.75)
    if count > 3:
        values[3] = np.where(np.arange(int(np.prod(shape))) % 2 == 0, -.75, .75).reshape(shape)
    return values


def make_catalog(root, *, seed=111, train_per_family=50, validation_per_family=10,
                 test_per_family=10, part="xc7z020clg400-1", clock_ns=32.,
                 resource_caps=CAPS, max_absolute_error=.1, max_parallel_units=8,
                 topology_diverse=False, samples_per_task=None):
    counts = (train_per_family, validation_per_family, test_per_family)
    if type(topology_diverse) is not bool:
        raise ValueError("Explicit Boolean topology-diverse mode required")
    if samples_per_task is None:
        samples_per_task = 8 if topology_diverse else 2
    if type(samples_per_task) is not int or not 2 <= samples_per_task <= 64:
        raise ValueError("Samples per task must be an integer in [2,64]")
    if any(type(n) is not int or n < 1 for n in counts) or 2*sum(counts) > 512:
        raise ValueError("Positive family counts; maximum 512 total tasks")
    if type(seed) is not int or not 0 <= seed <= 2**31:
        raise ValueError("Bounded catalog seed required")
    if not 2. <= clock_ns <= 32. or clock_ns != round(clock_ns, 2):
        raise ValueError("Canonical clock in [2,32] ns required")
    if len(resource_caps) != 5 or any(type(n) is not int or n < 0 for n in resource_caps):
        raise ValueError("Five nonnegative resource caps required")
    if not np.isfinite(max_absolute_error) or max_absolute_error <= 0:
        raise ValueError("Positive numerical tolerance required")
    if type(max_parallel_units) is not int or not 1 <= max_parallel_units <= 128:
        raise ValueError("Bounded parallel units required")
    root = Path(root).expanduser()
    if root.exists() or root.is_symlink():
        raise FileExistsError("Benchmark catalog is create-only")
    specs = {
        "dense": list(product(range(3, 10), range(3, 9), range(2, 6), (0, 1))),
        "conv": list(product(range(4, 9), range(4, 9), (1, 2), (1, 2, 3), (1, 3), (1, 2))),
    }
    if any(sum(counts) > len(s) for s in specs.values()):
        raise ValueError("Requested catalog exceeds distinct structural parameter space")
    root.mkdir(parents=True, exist_ok=False)
    (root / "models").mkdir()
    (root / "samples").mkdir()
    rng = np.random.default_rng(seed)
    records, fingerprints, descriptors = [], set(), []
    if topology_diverse:
        specs["dense"] = list(product(range(3,10), range(3,9), range(2,6)))
    for family, pool in specs.items():
        if topology_diverse:
            entries = list(_diverse_schedule(family, pool, counts, rng))
        else:
            order = iter(rng.permutation(len(pool))[:sum(counts)])
            entries = [(split, j, "legacy_chain", pool[int(next(order))])
                       for split, count in zip(("train", "validation", "test"), counts)
                       for j in range(count)]
        for split, j, template, spec in entries:
                task_id = f"{split}_{family}_{j:03d}"
                if topology_diverse:
                    model, shape = _diverse_model(family, template, spec, seed+len(records))
                else:
                    model, shape = _model(family, spec, seed+len(records))
                model_path = root / "models" / f"{task_id}.onnx"
                sample_path = root / "samples" / f"{task_id}.npy"
                with model_path.open("xb") as f:
                    f.write(model.SerializeToString())
                fingerprint = onnx_structure_sha256(model_path)
                if fingerprint in fingerprints:
                    raise ValueError("Duplicate structural graph generated")
                fingerprints.add(fingerprint)
                samples = _input_samples(shape, samples_per_task, seed+len(records)+1,
                                         stress=topology_diverse)
                with sample_path.open("xb") as f:
                    np.save(f, samples, allow_pickle=False)
                descriptors.append({"id": task_id, "split": split, "family": family,
                                    "template": template, "spec": list(spec),
                                    "structure_sha256": fingerprint,
                                    "topology_sha256": onnx_topology_sha256(model_path),
                                    "samples": samples_per_task})
                records.append({
                    "id": task_id, "split": split,
                    "onnx": str(model_path.relative_to(root)),
                    "samples": str(sample_path.relative_to(root)),
                    "part": part, "resource_caps": list(resource_caps),
                    "max_absolute_error": float(max_absolute_error),
                    "initial_clock_ns": float(clock_ns),
                    "max_parallel_units": max_parallel_units,
                })
    manifest = root / "tasks.json"
    with manifest.open("x") as f:
        json.dump({"schema": TASK_SCHEMA, "tasks": records}, f, indent=2, sort_keys=True)
    read_tasks(manifest)
    with (root / "catalog_description.json").open("x") as f:
        json.dump({"synthetic_not_trained": True, "topology_diverse": topology_diverse,
                   "samples_per_task": samples_per_task, "seed": seed,
                   "tasks": descriptors}, f, indent=2, sort_keys=True)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--train-per-family", type=int, default=50)
    parser.add_argument("--validation-per-family", type=int, default=10)
    parser.add_argument("--test-per-family", type=int, default=10)
    parser.add_argument("--part", default="xc7z020clg400-1")
    parser.add_argument("--clock-ns", type=float, default=32.)
    parser.add_argument("--resource-caps", nargs=5, type=int, default=CAPS)
    parser.add_argument("--max-absolute-error", type=float, default=.1)
    parser.add_argument("--max-parallel-units", type=int, default=8)
    parser.add_argument("--topology-diverse", action="store_true")
    parser.add_argument("--samples-per-task", type=int)
    args = parser.parse_args(argv)
    path = make_catalog(args.root, seed=args.seed, train_per_family=args.train_per_family,
                        validation_per_family=args.validation_per_family,
                        test_per_family=args.test_per_family, part=args.part,
                        clock_ns=args.clock_ns, resource_caps=tuple(args.resource_caps),
                        max_absolute_error=args.max_absolute_error,
                        max_parallel_units=args.max_parallel_units,
                        topology_diverse=args.topology_diverse, samples_per_task=args.samples_per_task)
    print(json.dumps({"manifest": str(path), "native_vitis_calls": 0,
                      "native_qualified": False,
                      "distinct_graphs_by_split": {
                          "train": 2*args.train_per_family,
                          "validation": 2*args.validation_per_family,
                          "test": 2*args.test_per_family}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
