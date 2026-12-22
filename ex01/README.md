# 🔍 Exercise 01 · Activations

[🏠 Networks](../README.md#exercise-01--activations) ·
[🐍 Python](../Python.md#diccionarios-y-funciones) ·
[🔥 PyTorch](../PyTorch.md#funciones-de-activación)

## Objetivo

Aplicar ReLU, sigmoid y tanh al mismo tensor, y devolver los tres resultados en
un diccionario.

## Recorrido

[`activate`](activations.py) usa `torch.relu`, `torch.sigmoid` y `torch.tanh`.
Cada operación conserva la forma del tensor. El `main` imprime los valores de
entrada y cada resultado para compararlos.

```bash
python3 ex01/activations.py
```

## Comprueba que lo entiendes

- ¿Qué ocurre con los valores negativos después de ReLU?
- ¿En qué intervalos se encuentran sigmoid y tanh?
- ¿Por qué usar estas funciones entre capas lineales?

[⬆️ Volver a Networks](../README.md#arriba)
