# 🔍 Exercise 00 · Build an MLP

[🏠 Networks](../README.md#exercise-00--build-an-mlp) ·
[🐍 Python](../Python.md#clases-y-métodos) ·
[🔥 PyTorch](../PyTorch.md#capas-y-modelos)

## Objetivo

Implementar un perceptrón multicapa con una capa oculta. La primera capa
proyecta `in_features` entradas a `hidden` activaciones, ReLU introduce
no-linealidad y la última capa produce `out_features` puntuaciones.

## Recorrido

En [`mlp.py`](mlp.py), `MLP` hereda de `torch.nn.Module`; sus capas viven en
`self.net`, un `torch.nn.Sequential`. `forward` aplica esa secuencia. Para un
input con forma `(batch, in_features)`, la salida tiene forma
`(batch, out_features)`.

```bash
python3 ex00/mlp.py
```

El ejemplo construye `MLP(4, 8, 3)` y entrega cinco entradas, por lo que la
forma final debe ser `torch.Size([5, 3])`.

## Comprueba que lo entiendes

- ¿Por qué la salida tiene tres valores por ejemplo?
- ¿Qué cambiaría en la forma si el batch tuviese solo un ejemplo?
- ¿Qué capacidad se perdería si quitáramos ReLU?

[⬆️ Volver a Networks](../README.md#arriba)
