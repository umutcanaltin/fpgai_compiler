"""Informed, within-task coordinate heuristic, not AutoDSE or a QoR predictor."""
from math import isfinite

import numpy as np


def bottleneck_scores(observation, pool, audit):
    """Rank source-legal proposals by previous audited whole-design pressure.

    Features use the original Gym encoding. Directions are heuristic, not
    asserted changes in measured resource use or latency. No vendor calls.
    """
    used = audit["original_hls_resource_consumed"]
    caps = audit["resource_caps"]
    if set(used) != set(caps) or any(type(v) is not int or v < 0 for v in (*used.values(), *caps.values())):
        raise ValueError("Invalid audited resource pressure")
    resource_pressure = any(v > caps[k] or (caps[k] > 0 and v / caps[k] >= .9)
                            for k, v in used.items())
    timing = audit["hls_timing"]
    if type(timing.get("hls_timing_feasible")) is not bool:
        raise ValueError("Missing audited scheduling feasibility")
    timing_pressure = not timing["hls_timing_feasible"]
    numeric_pressure = "REFERENCE_NUMERICAL_ERROR_MISSING_OR_EXCEEDED" in audit["gate_failures"]
    features = observation["action_features"]
    nodes = observation["nodes"]
    current_clock = float(observation["global"][0]) * 32.
    if not isfinite(current_clock):
        raise ValueError("Nonfinite source clock")
    out = []
    for index, clock in pool:
        row = features[index]
        target = int(observation["action_target_node"][index])
        score = 0.
        if timing_pressure:
            score += 2. * np.sign(clock-current_clock) if abs(clock-current_clock) > .005 else 0.
        elif not resource_pressure and not numeric_pressure:
            score -= .25 * np.sign(clock-current_clock) if abs(clock-current_clock) > .005 else 0.
        field = np.flatnonzero(row[5:13])
        if len(field) == 1 and not row[13] and not row[14]:
            k = int(field[0])
            # Numeric edits are global: read the first real operator node.
            if k < 2:
                operators = np.flatnonzero(nodes[:, 1])
                target = int(operators[0]) if len(operators) else -1
            if target >= 0 and k < 6:
                delta = float(row[23] - nodes[target, 26+k])
                direction = np.sign(delta) if abs(delta) > 1e-7 else 0.
                if k < 2:
                    if numeric_pressure:
                        score += 2. * direction
                    elif resource_pressure and k == 0:
                        score -= direction
                elif 2 <= k <= 4:
                    score += (-1. if resource_pressure or timing_pressure else 1.) * direction
                elif k == 5:
                    score += (1. if resource_pressure or timing_pressure else -1.) * direction
        out.append(float(score))
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite heuristic scores")
    return np.asarray(out)
