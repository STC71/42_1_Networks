# 🐍 Python · Herramientas que usamos en Networks

[🏠 1_Networks](README.md) · [🔥 PyTorch](PyTorch.md)

Esta guía reúne la sintaxis de Python que aparece en los cinco ejercicios.
Los enlaces llevan al ejercicio donde se aplica cada idea.

## Clases y métodos

En [`MLP`](ex00/mlp.py) definimos una clase que agrupa estado y comportamiento:

```python
class MLP(torch.nn.Module):
    def __init__(self, in_features, hidden, out_features):
        super().__init__()
```

`class` crea un tipo nuevo; los paréntesis indican la clase base. `self`
representa la instancia actual. `super().__init__()` inicializa la parte
heredada de `torch.nn.Module`, que necesita registrar capas y parámetros.

Un método llamado `forward` describe qué ocurre al pasar una entrada al modelo.
PyTorch permite usar `model(x)`: el módulo organiza esa llamada y ejecuta el
flujo definido por `forward`.

## Diccionarios y funciones

En [`activate`](ex01/activations.py) devolvemos tres resultados con nombres:

```python
return {"relu": torch.relu(x), "sigmoid": torch.sigmoid(x), "tanh": torch.tanh(x)}
```

Un diccionario relaciona claves con valores. Por ejemplo,
`results["relu"]` obtiene el resultado asociado a `"relu"`. Una función puede
recibir un objeto, calcular varias expresiones y devolver una estructura que
las agrupe.

## Parámetros y retornos

En [`one_step`](ex02/train_step.py) los parámetros son objetos: el modelo, el
batch, la función de pérdida y el optimizador. Llamar a sus métodos puede
modificar el estado del modelo. `loss.item()` convierte un tensor escalar en
un número de Python, conforme al retorno `float` del ejercicio.

El valor se obtiene antes de `optimizer.step()`. Aunque después cambien los
pesos del modelo, el `float` que ya devolvimos sigue representando la pérdida
calculada con la predicción anterior a la actualización.

## Bucles y slices

En [`train.py`](ex03/train.py), `range(81)` produce los índices de epoch de 0
a 80. `epoch % 20 == 0` selecciona los epochs 0, 20, 40, 60 y 80.

Un slice como `inputs[:split]` toma desde el principio hasta `split` (sin
incluirlo); `inputs[split:]` toma el resto. Así separamos los datos de
entrenamiento y validación sin mezclarlos después del split.

## Iteración y desempaquetado

[`dataloader.py`](ex04/dataloader.py) recorre batches así:

```python
for batch_inputs, batch_targets in loader:
    ...
```

Cada elemento de `loader` es una pareja `(entradas, etiquetas)`. Python asigna
cada posición a su variable correspondiente; esto se llama desempaquetado.
El cuerpo del bucle se ejecuta una vez por batch en cada epoch.

---

[⬆️ Networks](README.md#arriba) ·
[🔍 Ejercicios](README.md#-ejercicios) ·
[🔥 Guía de PyTorch](PyTorch.md)
