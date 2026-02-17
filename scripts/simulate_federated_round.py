"""Simple local simulation for FedAvg aggregation."""

from __future__ import annotations

import numpy as np

from vision_assistant.federated import fedavg


def main() -> None:
    params_a = [np.array([[1.0, 2.0], [0.5, 1.0]], dtype=np.float32), np.array([0.1, 0.2])]
    params_b = [np.array([[2.0, 4.0], [1.5, 3.0]], dtype=np.float32), np.array([0.3, 0.5])]

    aggregated = fedavg([(params_a, 10), (params_b, 30)])
    print("Aggregated weights:")
    print(aggregated[0])
    print("Aggregated bias:")
    print(aggregated[1])


if __name__ == "__main__":
    main()
