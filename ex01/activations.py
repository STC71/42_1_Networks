#!/usr/bin/env python3
"""Aplica tres funciones de activación a un tensor."""

import torch


def activate(x: "torch.Tensor") -> dict:
    """Devuelve ``x`` transformado por ReLU, sigmoid y tanh."""
    return {
        "relu": torch.relu(x),
        "sigmoid": torch.sigmoid(x),
        "tanh": torch.tanh(x),
    }


def main() -> None:
    """Muestra las activaciones del tensor de ejemplo."""
    torch.manual_seed(42)
    values = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0])
    results = activate(values)

    print(f"Input : {values}")
    print(f"ReLU  : {results['relu']}")
    print(f"Sigmoid: {results['sigmoid']}")
    print(f"Tanh  : {results['tanh']}")


if __name__ == "__main__":
    main()
