#!/usr/bin/env python3
"""Construye un perceptrón multicapa con una capa oculta."""

import torch


class MLP(torch.nn.Module):
    """Red neuronal con una capa oculta y activación ReLU."""

    def __init__(
        self, in_features: int, hidden: int, out_features: int
    ) -> None:
        """Crea las capas lineales y la activación del MLP."""
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_features, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, out_features),
        )

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """Calcula la salida de la red para uno o varios ejemplos."""
        return self.net(x)


def main() -> None:
    """Construye el MLP del ejemplo e imprime la forma de su salida."""
    torch.manual_seed(42)
    model = MLP(4, 8, 3)
    output = model(torch.randn(5, 4))

    print(model)
    print(f"Output shape: {output.shape}")


if __name__ == "__main__":
    main()
