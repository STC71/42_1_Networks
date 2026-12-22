<p align="center">
  <img src="../1_Networks/imgs/banner_0.png" alt="Piscine Deep Learning — 1 · Networks" width="100%">
</p>

> **Resumen:** ensamblamos neuronas en un perceptrón multicapa y entrenamos
> redes para clasificar ejemplos que no han visto.

**Versión:** 1.0  
**Estado:** 🧪 Beta Testing  
**Autor:** sternero · 42 Málaga

<a id="arriba"></a>

## 🧭 Índice

- [🧭 Índice](#-índice)
- [🔎 Subject audit / Auditoría del subject](#-subject-audit--auditoría-del-subject)
- [📖 Prólogo](#-prólogo)
- [📋 Reglas generales](#-reglas-generales)
- [🏋️ Ejercicios](#️-ejercicios)
  - [Exercise 00 — Build an MLP](#exercise-00--build-an-mlp)
  - [Exercise 01 — Activations](#exercise-01--activations)
  - [Exercise 02 — One optimization step](#exercise-02--one-optimization-step)
  - [Exercise 03 — Training loop](#exercise-03--training-loop)
  - [Exercise 04 — Dataset, batching and regularization](#exercise-04--dataset-batching-and-regularization)
- [🧪 Comprobación local](#-comprobación-local)

**Ruta:** [← Tensors](../0_Tensors/README.md) ·
[🏠 Índice de la piscine](../README.md) · [Vision →](../2_Vision/README.md)

---

## 🔎 Subject audit / Auditoría del subject

| Página | Ejercicio | Hallazgo | Corrección propuesta | Confianza |
|---|---|---|---|---|
| 11 | Exercise 04 — Dataset, batching and regularization | El subject dice `torch.utils.data.Datas`, un nombre truncado que no corresponde a la API de PyTorch. | Usar `torch.utils.data.Dataset` para envolver los datos y `DataLoader` para crear mini-batches. | Alta |

⬆️ [Volver arriba](#arriba)

---

## 📖 Prólogo

En [0_Tensors](../0_Tensors/README.md) construimos una neurona y usamos
autograd para calcular gradientes. Ahora apilamos neuronas en un
**multilayer perceptron** (MLP) y cerramos el ciclo de aprendizaje:
predicción, pérdida (*loss*), propagación hacia atrás y actualización de los
parámetros.

Trabajaremos con clasificación: el modelo debe elegir una clase para cada
ejemplo. Empezaremos viendo la estructura de la red, aislaremos las funciones
de activación y un único paso de optimización, y terminaremos con entrenamiento
por epochs y mini-batches.

---

## 📋 Reglas generales

- **Python ≥ 3.10**.
- La única librería externa autorizada es **PyTorch (`torch`)**. Se permite
  `matplotlib` únicamente cuando se solicite un gráfico. No usamos NumPy,
  scikit-learn ni helpers de entrenamiento de alto nivel.
- Los imports deben ser explícitos: `import torch`; no usamos `from torch import *`.
- No se permiten variables globales. Las funciones tienen documentación y
  cada programa contiene un `main()`.
- Para resultados reproducibles, cada `main()` inicializa el generador con
  `torch.manual_seed(42)`.
- **By Odin, by Thor! Use your brain!!!**

---

## 🏋️ Ejercicios

### Exercise 00 — Build an MLP

| Campo | Valor |
|---|---|
| **Directorio** | `ex00/` |
| **Archivo a entregar** | `mlp.py` |
| **Autorizado** | `torch` |

Implementamos `MLP`, una clase derivada de `torch.nn.Module`. Su atributo
`net`, construido con `torch.nn.Sequential`, contiene una capa lineal, ReLU y
una capa lineal de salida.

```python
model = MLP(4, 8, 3)
output = model(torch.randn(5, 4))
print(output.shape)  # torch.Size([5, 3])
```

La dimensión final de la salida es `out_features`; las dimensiones anteriores
representan los ejemplos del batch.

- [🔍 Recorrido del ejercicio](ex00/README.md)
- [🐍 Guía de Python](Python.md#clases-y-métodos)
- [🔥 Guía de PyTorch](PyTorch.md#capas-y-modelos)
- [📜 Código](ex00/mlp.py)

---

### Exercise 01 — Activations

| Campo | Valor |
|---|---|
| **Directorio** | `ex01/` |
| **Archivo a entregar** | `activations.py` |
| **Autorizado** | `torch` |

La función `activate(x)` devuelve un diccionario con `x` pasado por ReLU,
sigmoid y tanh. Las tres funciones reciben el tensor completo; no hace falta
recorrer sus elementos uno a uno.

- [🔍 Recorrido del ejercicio](ex01/README.md)
- [🐍 Guía de Python](Python.md#diccionarios-y-funciones)
- [🔥 Guía de PyTorch](PyTorch.md#funciones-de-activación)
- [📜 Código](ex01/activations.py)

---

### Exercise 02 — One optimization step

| Campo | Valor |
|---|---|
| **Directorio** | `ex02/` |
| **Archivo a entregar** | `train_step.py` |
| **Autorizado** | `torch` |

`one_step` hace exactamente una actualización: obtiene predicciones, calcula
la pérdida, limpia los gradientes, ejecuta `backward()` y actualiza los
parámetros. Devuelve la pérdida como `float`, medida antes de la actualización.
El ejemplo repite el paso sobre el mismo batch y comprueba que la pérdida baja.

- [🔍 Recorrido del ejercicio](ex02/README.md)
- [🐍 Guía de Python](Python.md#parámetros-y-retornos)
- [🔥 Guía de PyTorch](PyTorch.md#el-ciclo-de-optimización)
- [📜 Código](ex02/train_step.py)

---

### Exercise 03 — Training loop

| Campo | Valor |
|---|---|
| **Directorio** | `ex03/` |
| **Archivo a entregar** | `train.py` |
| **Autorizado** | `torch` |

Creamos dos clases gaussianas, mezclamos los ejemplos y reservamos un 20 % para
validación. Entrenamos el MLP durante varias epochs y mostramos la pérdida cada
20 epochs. Al final calculamos la accuracy sobre ejemplos que no participaron
en el entrenamiento.

- [🔍 Recorrido del ejercicio](ex03/README.md)
- [🐍 Guía de Python](Python.md#bucles-y-slices)
- [🔥 Guía de PyTorch](PyTorch.md#datos-y-validación)
- [📜 Código](ex03/train.py)

---

### Exercise 04 — Dataset, batching and regularization

| Campo | Valor |
|---|---|
| **Directorio** | `ex04/` |
| **Archivo a entregar** | `dataloader.py` |
| **Autorizado** | `torch` |

Envolvemos el conjunto de entrenamiento en `TensorDataset` y usamos un
`DataLoader` con `shuffle=True` para recorrerlo por mini-batches. Añadimos
Dropout y `weight_decay`; usamos `model.train()` al optimizar y `model.eval()`
al medir accuracy.

- [🔍 Recorrido del ejercicio](ex04/README.md)
- [🐍 Guía de Python](Python.md#iteración-y-desempaquetado)
- [🔥 Guía de PyTorch](PyTorch.md#mini-batches-y-regularización)
- [📜 Código](ex04/dataloader.py)

---

## 🧪 Comprobación local

Desde `1_Networks/`, ejecutamos:

```bash
./run_test.sh
```

El guion comprueba Python y PyTorch, compila los módulos, aplica flake8 si está
instalado y ejecuta los cinco ejemplos. Comprueba también las formas de salida,
la disminución de la pérdida y una accuracy de validación superior a 0.90.
Para omitir la comprobación de estilo:

```bash
./run_test.sh --no-flake8
```

También podemos ejecutar cada ejercicio directamente:

```bash
python3 ex00/mlp.py
python3 ex01/activations.py
python3 ex02/train_step.py
python3 ex03/train.py
python3 ex04/dataloader.py
```

El test local es una ayuda para preparar la defensa; no sustituye la evaluación
oficial ni la explicación del funcionamiento del código.

---

⬆️ [Volver arriba](#arriba) ·
[← Tensors](../0_Tensors/README.md) ·
[🏠 Índice](../README.md) · [Vision →](../2_Vision/README.md)

<div align="center">

Piscine Pedago Deep Learning — Versión Beta — sternero — 42 Málaga

</div>
