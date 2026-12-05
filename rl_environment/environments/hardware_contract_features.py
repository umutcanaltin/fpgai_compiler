"""Source-derived logical lifetime and lowered geometry, never physical QoR."""
from math import log1p, prod

TENSOR_CONTRACT_COLUMNS = slice(13, 20)
OPERATOR_CONTRACT_COLUMNS = slice(36, 40)
CONTRACT_SCHEMA = "fpgai-research/rl-logical-contract-features/v1"


def _log(x):
    return log1p(x) / 16.


def contract_features(model, lowered):
    ops = tuple(model.operators)
    lowered_ops = tuple(lowered.operators)
    if not ops or [o.name for o in ops] != [o.name for o in lowered_ops]:
        raise ValueError("Lowered compiler operator order disagrees with model")
    widths = {o.architecture.precision_bits for o in lowered_ops}
    if len(widths) != 1:
        raise ValueError("Contract features require the actual synchronized data type")
    bits = next(iter(widths))
    n = len(ops)
    producers = {}
    consumers = {t.name: [] for t in model.tensors}
    for ordinal, op in enumerate(ops, 1):
        for name in op.inputs:
            consumers[name].append(ordinal)
        for name in op.outputs:
            if name in producers:
                raise ValueError("Duplicate tensor producer")
            producers[name] = ordinal
    tensor_rows = []
    for t in model.tensors:
        birth = producers.get(t.name, 0)
        reads = consumers[t.name]
        end = max([birth, *reads, *([n+1] if t.name in model.outputs else [])])
        if any(read <= birth for read in reads):
            raise ValueError("Tensor consumed before producer in ordered source graph")
        tensor_rows.append((birth/(n+1), end/(n+1), (end-birth)/(n+1),
                            _log(len(reads)), _log(prod(t.shape)*bits),
                            float(t.name in model.inputs), float(t.name in model.outputs)))
    operator_rows = []
    for op in lowered_ops:
        shape, tile = tuple(op.iteration_shape), tuple(op.tile_shape)
        if len(shape) != len(tile) or not shape or any(
                type(x) is not int or x < 1 for x in (*shape, *tile)):
            raise ValueError("Invalid lowered iteration/tile geometry")
        grid = prod((d+t-1)//t for d,t in zip(shape,tile))
        tails = sum(d % t != 0 for d,t in zip(shape,tile))/len(shape)
        operator_rows.append((_log(grid), _log(prod(tile)), tails,
                              _log(op.replica_count*op.pe_count*op.simd_lanes)))
    return tensor_rows, operator_rows
