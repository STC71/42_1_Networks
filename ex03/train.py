#!/usr/bin/env python3
"""Entrena un MLP para separar dos grupos de datos sintéticos."""

import torch


def accuracy(
    model: "torch.nn.Module",
    inputs: "torch.Tensor",
    targets: "torch.Tensor",
) -> float:
    """Calcula la fracción de predicciones correctas."""
    model.eval()
    with torch.no_grad():
        predictions = model(inputs).argmax(dim=1)
        return (predictions == targets).float().mean().item()


def main() -> None:
    """Genera los datos, entrena la red y evalúa el conjunto reservado."""
    torch.manual_seed(42)
    samples_per_class = 500
    class_zero = torch.randn(samples_per_class, 2) + torch.tensor([-2.0, -2.0])
    class_one = torch.randn(samples_per_class, 2) + torch.tensor([2.0, 2.0])
    inputs = torch.cat((class_zero, class_one))
    targets = torch.cat(
        (
            torch.zeros(samples_per_class, dtype=torch.long),
            torch.ones(samples_per_class, dtype=torch.long),
        )
    )

    permutation = torch.randperm(inputs.shape[0])
    inputs = inputs[permutation]
    targets = targets[permutation]
    split = int(inputs.shape[0] * 0.8)
    train_inputs, validation_inputs = inputs[:split], inputs[split:]
    train_targets, validation_targets = targets[:split], targets[split:]

    model = torch.nn.Sequential(
        torch.nn.Linear(2, 16),
        torch.nn.ReLU(),
        torch.nn.Linear(16, 2),
    )
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    for epoch in range(80):
        model.train()
        predictions = model(train_inputs)
        loss = loss_fn(predictions, train_targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch % 20 == 0:
            print(f"Epoch {epoch} | loss: {loss.item():.4f}")

    print(
        "Validation accuracy: "
        f"{accuracy(model, validation_inputs, validation_targets):.2f}"
    )


if __name__ == "__main__":
    main()
