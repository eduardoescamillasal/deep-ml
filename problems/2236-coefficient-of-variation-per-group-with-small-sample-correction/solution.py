from collections import defaultdict
import numpy as np


def grouped_cv(values, groups):
    """Return {group: bias-corrected coefficient of variation or None}."""
    if not values or not groups:
        return {}

    grouped_data = defaultdict(list)
    for val, grp in zip(values, groups):
        grouped_data[grp].append(val)

    result = {}
    for grp, vals in grouped_data.items():
        n = len(vals)
        if n < 2:
            result[grp] = None
            continue

        arr = np.array(vals, dtype=float)
        mean = np.mean(arr)
        if mean == 0:
            result[grp] = None
            continue

        std = np.std(arr, ddof=1)
        correction = 1.0 + 1.0 / (4.0 * n)
        result[grp] = float(correction * (std / abs(mean)))

    return result
