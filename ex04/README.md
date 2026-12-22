# 🔍 Exercise 04 · Dataset, batching and regularization

[🏠 Networks](../README.md#exercise-04--dataset-batching-and-regularization) ·
[🐍 Python](../Python.md#iteración-y-desempaquetado) ·
[🔥 PyTorch](../PyTorch.md#mini-batches-y-regularización)

## Objetivo

Repetir el entrenamiento anterior con mini-batches, regularización y modos de
entrenamiento y evaluación explícitos.

## Recorrido

[`dataloader.py`](dataloader.py) agrupa ejemplos y etiquetas en un
`TensorDataset`, y crea un `DataLoader` con batches de 100 y `shuffle=True`.
Así se obtienen ocho batches por epoch para los 800 ejemplos de entrenamiento.

El modelo incorpora `Dropout`; Adam usa `weight_decay`. Cada epoch empieza con
`model.train()` y cada cálculo de accuracy usa `model.eval()` más
`torch.no_grad()`. Se informa la accuracy tanto en entrenamiento como en
validación para poder comparar ambos conjuntos.

```bash
python3 ex04/dataloader.py
```

## Comprueba que lo entiendes

- ¿Por qué no se evalúa con Dropout activo?
- ¿Qué hace `shuffle=True` al comenzar una epoch?
- ¿En qué se diferencian Dropout y `weight_decay`?

[⬆️ Volver a Networks](../README.md#arriba)
