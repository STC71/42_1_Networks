# 🔥 PyTorch · Redes, gradientes y entrenamiento

[🏠 1_Networks](README.md) · [🐍 Python](Python.md)

## Capas y modelos

En [`mlp.py`](ex00/mlp.py), `torch.nn.Linear(a, b)` transforma cada entrada
de `a` características en `b` valores. El modelo encadena dos capas lineales
con una ReLU intermedia:

```text
entrada → Linear(in_features, hidden) → ReLU → Linear(hidden, out_features)
```

La activación es esencial: sin ella, la composición de capas lineales seguiría
siendo una transformación lineal. `torch.nn.Sequential` registra y ejecuta las
capas en el orden indicado.

## Funciones de activación

[`activations.py`](ex01/activations.py) compara:

- **ReLU:** `max(0, x)`, conserva positivos y sustituye negativos por cero.
- **Sigmoid:** `1 / (1 + exp(-x))`, produce valores entre 0 y 1.
- **Tanh:** produce valores entre -1 y 1.

Son operaciones tensoriales: la forma de cada salida coincide con la forma de
la entrada.

## El ciclo de optimización

[`train_step.py`](ex02/train_step.py) muestra las cinco operaciones:

1. `model(x)` calcula logits (puntuaciones por clase).
2. `loss_fn(predictions, y)` mide el error.
3. `optimizer.zero_grad()` limpia gradientes de pasos anteriores.
4. `loss.backward()` calcula gradientes mediante autograd.
5. `optimizer.step()` actualiza los parámetros.

Los gradientes se acumulan por defecto; por eso los limpiamos antes del nuevo
`backward()`. `CrossEntropyLoss` recibe logits y etiquetas enteras de clase:
no aplicamos softmax antes, porque la función de pérdida ya lo incorpora.

## Datos y validación

En [`train.py`](ex03/train.py), `torch.randn` crea dos nubes de puntos con
ruido gaussiano. Las etiquetas son `0` y `1`, y se mezclan las filas antes de
reservar el conjunto de validación. `argmax(dim=1)` elige la clase con la
puntuación más alta. El contexto `torch.no_grad()` evita construir un grafo de
gradientes durante la evaluación.

La accuracy es la proporción de ejemplos cuya clase predicha coincide con su
etiqueta. Validar con datos no usados para actualizar los pesos permite medir
si el modelo aprendió un patrón general y no solo memorizó el entrenamiento.

## Mini-batches y regularización

[`dataloader.py`](ex04/dataloader.py) combina `TensorDataset` y `DataLoader`.
El primero empareja entradas y etiquetas; el segundo entrega batches y
`shuffle=True` cambia su orden en cada epoch.

`Dropout` apaga aleatoriamente algunas activaciones durante el entrenamiento.
`weight_decay` penaliza pesos grandes en el optimizador. Ambos son formas de
regularización, pero actúan de maneras distintas.

`model.train()` activa el comportamiento de entrenamiento de Dropout y
`model.eval()` lo desactiva para medir el modelo. El método `eval()` no impide
por sí solo el cálculo de gradientes; por eso la evaluación se combina con
`torch.no_grad()`.

---

[⬆️ Networks](README.md#arriba) ·
[🔍 Ejercicios](README.md#-ejercicios) ·
[🐍 Guía de Python](Python.md)
