# 🔍 Exercise 02 · One optimization step

[🏠 Networks](../README.md#exercise-02--one-optimization-step) ·
[🐍 Python](../Python.md#parámetros-y-retornos) ·
[🔥 PyTorch](../PyTorch.md#el-ciclo-de-optimización)

## Objetivo

Aislar una actualización del modelo para poder seguir su orden y observar el
valor de la loss justo antes de cambiar los parámetros.

## Recorrido

[`one_step`](train_step.py) calcula logits y loss, limpia los gradientes,
ejecuta `backward()` y luego `optimizer.step()`. `loss.item()` captura el
escalar previo al paso. El ejemplo llama a la función dos veces con el mismo
batch y una tasa de aprendizaje que permite observar una disminución.

```bash
python3 ex02/train_step.py
```

La comparación de dos losses es una demostración controlada, no una garantía de
que cada paso de cualquier problema reduzca siempre la pérdida.

## Comprueba que lo entiendes

- ¿Qué pasaría si no llamáramos a `zero_grad()`?
- ¿Por qué `CrossEntropyLoss` recibe logits en vez de probabilidades?
- ¿En qué punto se mide y devuelve la pérdida?

[⬆️ Volver a Networks](../README.md#arriba)
