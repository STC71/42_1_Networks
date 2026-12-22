#!/usr/bin/env python3
"""Entrena un MLP con mini-batches y regularización."""

import torch


def accuracy(
    model: "torch.nn.Module",
    inputs: "torch.Tensor",
    targets: "torch.Tensor",
) -> float:
    """Calcula la fracción de aciertos con Dropout desactivado."""
    model.eval()
    with torch.no_grad():
        predictions = model(inputs).argmax(dim=1)
        return (predictions == targets).float().mean().item()


def main() -> None:
    """Entrena por mini-batches y muestra las accuracies finales."""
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
    dataset = torch.utils.data.TensorDataset(train_inputs, train_targets)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=100, shuffle=True
    )

    model = torch.nn.Sequential(
        torch.nn.Linear(2, 16),
        torch.nn.ReLU(),
        torch.nn.Dropout(p=0.2),
        torch.nn.Linear(16, 2),
    )
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.01, weight_decay=1e-4
    )

    print(f"Batches per epoch: {len(loader)}")
    for _ in range(50):
        model.train()
        for batch_inputs, batch_targets in loader:
            predictions = model(batch_inputs)
            loss = loss_fn(predictions, batch_targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    train_accuracy = accuracy(model, train_inputs, train_targets)
    print(f"Final train accuracy: {train_accuracy:.2f}")
    print(
        "Final validation accuracy: "
        f"{accuracy(model, validation_inputs, validation_targets):.2f}"
    )


if __name__ == "__main__":
    main()
