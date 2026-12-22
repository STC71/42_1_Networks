# 🔍 Exercise 03 · Training loop

[🏠 Networks](../README.md#exercise-03--training-loop) ·
[🐍 Python](../Python.md#bucles-y-slices) ·
[🔥 PyTorch](../PyTorch.md#datos-y-validación)

## Objetivo

Generar un problema de clasificación binaria, separar datos de entrenamiento y
validación, y entrenar durante varias epochs.

## Recorrido

[`train.py`](train.py) crea dos grupos gaussianos desplazados en direcciones
opuestas. Mezcla las filas con una permutación reproducible, reserva el 20 %
final para validación y entrena un MLP con `CrossEntropyLoss` y SGD.

Cada epoch completa un paso de optimización sobre el conjunto de entrenamiento.
Cada 20 epochs se imprime la loss; al terminar se calcula la accuracy del
conjunto reservado sin gradientes.

```bash
python3 ex03/train.py
```

La separación clara entre los grupos hace que la accuracy de validación supere
0.90 con la semilla del ejemplo.

## Comprueba que lo entiendes

- ¿Por qué mezclamos antes de cortar los conjuntos?
- ¿Qué riesgo habría al medir accuracy sobre el conjunto de entrenamiento?
- ¿Qué aporta `torch.no_grad()` al calcular las predicciones finales?

[⬆️ Volver a Networks](../README.md#arriba)
