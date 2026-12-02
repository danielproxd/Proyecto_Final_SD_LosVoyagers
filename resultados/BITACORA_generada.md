# Bitacora de experimentos (generada por el sistema)

Generada el 2026-12-02 20:46. Todos los trabajos se mandaron por el coordinador con `cliente.py experimentos`.

## REF - Conjunto de referencia

| Modelo | grid_id | Trabajos | Mejor job_id | Config | Metricas val | Metricas test | Nodo |
|---|---|---|---|---|---|---|---|
| lineal | g7146be203cc | 8 | 313d6d20f022 | `{"tipo": "lasso", "alpha": 10.0, "normalizar": true, "objetivo": "num_lidar_pts"}` | RMSE 317.390, R2 0.1759 | RMSE 224.511, R2 0.0889 | 9252ab2e-8e48 |
| mlp | gfe30bf90604 | 18 | 7aa147fe40e4 | `{"capas": [128, 64], "lr": 0.001, "epocas": 30, "lote": 64, "normalizar": true, "objetivo": "num_lidar_pts"}` | RMSE 92.365, R2 0.9302 | RMSE 68.682, R2 0.9147 | 5d5c8838-7eed |
| cnn | gac5cf890bd0 | 8 | 02027fa28fd7 | `{"filtros": 16, "capas": 2, "lr": 0.003, "epocas": 40, "tam_img": 64, "lote": 64}` | exactitud 0.7093 | exactitud 0.8260 | 30cbe283-0372 |

## E1 - Normalizar o no las variables

- **ID:** E1, job_id: `f2af3cd11ab7`, `7c6d1bf71886`, `7beed88d6869`, `5a40e5b9c10f`
- **Hipotesis:** sin normalizar la distancia (va de 0 a 50 m) pesa mucho mas que el tamaño o la visibilidad y el MLP aprende peor, entonces esperamos un RMSE mas alto sin normalizar. En ridge casi no deberia cambiar porque el alpha es chico.
- **Modelo y datos:** MLP y regresion lineal ridge, nuScenes mini, particion por escena (particion.json), variables: distancia, ancho, largo, alto, visibilidad y categoria en one hot. Objetivo: num_lidar_pts
- **Configuracion:**
  - MLP normalizado (mlp): `{"capas": [64, 32], "lr": 0.005, "epocas": 60, "normalizar": true}`, semilla 42
  - MLP sin normalizar (mlp): `{"capas": [64, 32], "lr": 0.005, "epocas": 60, "normalizar": false}`, semilla 42
  - Ridge normalizado (lineal): `{"tipo": "ridge", "alpha": 0.1, "normalizar": true}`, semilla 42
  - Ridge sin normalizar (lineal): `{"tipo": "ridge", "alpha": 0.1, "normalizar": false}`, semilla 42
- **Resultados:**

| Variante | job_id | Validacion | Prueba | Tiempo (s) | Nodo |
|---|---|---|---|---|---|
| MLP normalizado | f2af3cd11ab7 | RMSE 104.113, R2 0.9113 | RMSE 67.604, R2 0.9174 | 5.032 | 9252ab2e-8e48 |
| MLP sin normalizar | 7c6d1bf71886 | RMSE 103.044, R2 0.9131 | RMSE 80.684, R2 0.8823 | 2.703 | 9252ab2e-8e48 |
| Ridge normalizado | 7beed88d6869 | RMSE 360.835, R2 -0.0651 | RMSE 229.409, R2 0.0488 | 0.132 | cccb8674-5a6a |
| Ridge sin normalizar | 5a40e5b9c10f | RMSE 360.303, R2 -0.0620 | RMSE 229.319, R2 0.0495 | 0.078 | 30cbe283-0372 |

- **Conclusion:** (escribir aqui si se cumplio la hipotesis y que aprendimos)

## E2 - Predecir la velocidad en lugar de los puntos de lidar

- **ID:** E2, job_id: `2253f545dca7`, `3dbd379667b4`
- **Hipotesis:** la velocidad casi no depende del tamaño ni de la distancia, solo un poco de la categoria (los coches se mueven y los conos no). Esperamos un R2 bajo en los dos modelos y que el MLP le gane poquito a la lineal.
- **Modelo y datos:** ridge y MLP, nuScenes mini, misma particion y variables que E1. Objetivo: velocidad (se quitan las filas donde nuscenes no da la velocidad)
- **Configuracion:**
  - Ridge velocidad (lineal): `{"tipo": "ridge", "alpha": 1, "objetivo": "velocidad"}`, semilla 42
  - MLP velocidad (mlp): `{"capas": [64, 32], "lr": 0.005, "epocas": 60, "objetivo": "velocidad"}`, semilla 42
- **Resultados:**

| Variante | job_id | Validacion | Prueba | Tiempo (s) | Nodo |
|---|---|---|---|---|---|
| Ridge velocidad | 2253f545dca7 | RMSE 5.524, R2 -0.2051 | RMSE 6.400, R2 -0.4622 | 0.082 | cccb8674-5a6a |
| MLP velocidad | 3dbd379667b4 | RMSE 5.253, R2 -0.0895 | RMSE 6.004, R2 -0.2866 | 2.744 | 30cbe283-0372 |

- **Conclusion:** (escribir aqui si se cumplio la hipotesis y que aprendimos)

## E3 - CNN con mas capas

- **ID:** E3, job_id: `4565a9305f97`, `4f38df118c67`, `c08b611aaaec`
- **Hipotesis:** con 3 capas la red ve patrones mas grandes del recorte y deberia distinguir mejor los peatones de los conos y barreras, entonces esperamos mas exactitud que con 1 o 2 capas, pero que tarde mas.
- **Modelo y datos:** CNN, recortes de 64x64 de las 6 camaras de nuScenes mini, 3 clases (vehiculo, peaton, otros), misma particion por escena
- **Configuracion:**
  - CNN 1 capa (cnn): `{"filtros": 16, "capas": 1, "lr": 0.001, "epocas": 40, "tam_img": 64}`, semilla 42
  - CNN 2 capas (cnn): `{"filtros": 16, "capas": 2, "lr": 0.001, "epocas": 40, "tam_img": 64}`, semilla 42
  - CNN 3 capas (cnn): `{"filtros": 16, "capas": 3, "lr": 0.001, "epocas": 40, "tam_img": 64}`, semilla 42
- **Resultados:**

| Variante | job_id | Validacion | Prueba | Tiempo (s) | Nodo |
|---|---|---|---|---|---|
| CNN 1 capa | 4565a9305f97 | exactitud 0.6176 | exactitud 0.7115 | 329.7 | 30cbe283-0372 |
| CNN 2 capas | 4f38df118c67 | exactitud 0.6276 | exactitud 0.7443 | 575.254 | 5d5c8838-7eed |
| CNN 3 capas | c08b611aaaec | exactitud 0.7141 | exactitud 0.8675 | 626.067 | cccb8674-5a6a |

- **Conclusion:** (escribir aqui si se cumplio la hipotesis y que aprendimos)

## E4 - Cambiar solo la semilla en la CNN

- **ID:** E4, job_id: `7bcef2f75c11`, `f49e6345037e`, `93d328bf4537`
- **Hipotesis:** con la misma configuracion y diferente semilla la exactitud se deberia mover poco (menos de 2 puntos). Si se mueve mas entonces las diferencias chicas entre configuraciones del grid no son confiables.
- **Modelo y datos:** CNN, mismos recortes y particion que E3
- **Configuracion:**
  - semilla 1 (cnn): `{"filtros": 8, "lr": 0.001, "epocas": 40, "tam_img": 32}`, semilla 1
  - semilla 2 (cnn): `{"filtros": 8, "lr": 0.001, "epocas": 40, "tam_img": 32}`, semilla 2
  - semilla 3 (cnn): `{"filtros": 8, "lr": 0.001, "epocas": 40, "tam_img": 32}`, semilla 3
- **Resultados:**

| Variante | job_id | Validacion | Prueba | Tiempo (s) | Nodo |
|---|---|---|---|---|---|
| semilla 1 | 7bcef2f75c11 | exactitud 0.6868 | exactitud 0.7090 | 86.57 | 30cbe283-0372 |
| semilla 2 | f49e6345037e | exactitud 0.6764 | exactitud 0.7820 | 90.296 | 9252ab2e-8e48 |
| semilla 3 | 93d328bf4537 | exactitud 0.6657 | exactitud 0.7356 | 84.603 | 5d5c8838-7eed |

- **Conclusion:** (escribir aqui si se cumplio la hipotesis y que aprendimos)
