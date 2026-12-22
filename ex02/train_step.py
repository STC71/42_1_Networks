#!/usr/bin/env python3
"""Realiza y compara pasos individuales de optimización."""

import torch


def one_step(
    model: "torch.nn.Module",
    x: "torch.Tensor",
    y: "torch.Tensor",
    loss_fn: "torch.nn.Module",
    optimizer: "torch.optim.Optimizer",
) -> float:
    """Realiza un paso y devuelve la loss previa a la actualización."""
    predictions = model(x)
    loss = loss_fn(predictions, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


def main() -> None:
    """Ejecuta dos pasos sobre el mismo batch y muestra las losses."""
    torch.manual_seed(42)
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 8),
        torch.nn.ReLU(),
        torch.nn.Linear(8, 3),
    )
    inputs = torch.randn(16, 4)
    targets = torch.randint(0, 3, (16,))
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    first_loss = one_step(model, inputs, targets, loss_fn, optimizer)
    second_loss = one_step(model, inputs, targets, loss_fn, optimizer)
    print(f"Loss before step 1: {first_loss:.4f}")
    print(f"Loss before step 2: {second_loss:.4f}")
    print(f"Loss decreased: {second_loss < first_loss}")


if __name__ == "__main__":
    main()
