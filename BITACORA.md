# Bitacora de experimentos

Equipo Los Voyagers: Diego Azariel Angelo Fausto Hernández, Christopher Daniel Banda Hernández

Todos los trabajos se mandan por el sistema, no a mano:

```
docker compose up -d --scale nodo=4
docker compose run --rm cliente python cliente.py experimentos
```

Ese comando manda el conjunto de referencia y los experimentos de `experimentos/experimentos.json`, espera a que terminen y escribe `resultados/BITACORA_generada.md` con los job_id, las metricas de validacion y prueba, el tiempo y el nodo que corrio cada uno. De ahi pasamos las tablas a este archivo.

Esta corrida fue el 2 de diciembre de 2026, con 4 nodos en una sola laptop (Intel Core i5-13450HX, 16 GB). Los tiempos son con varios trabajos a la vez, entonces sirven para darse una idea y no para comparar fino. Ningun trabajo se reasigno.

Datos en todos: nuScenes mini (version mini-c935d0ae7d), particion por escena de particion.json (train: 0061, 0103, 0655, 0757, 0916, 1094 / val: 0553, 1077 / test: 0796, 1100). Variables de la tabla: distancia, ancho, largo, alto, visibilidad y categoria en one hot. Semilla 42 si no se dice otra.

---

## REF - Conjunto de referencia

- **ID:** REF. grid_id lineal: g7146be203cc mlp: gfe30bf90604 cnn: gac5cf890bd0
- **Hipotesis:** pensamos que el MLP le va a ganar a la regresion lineal en RMSE porque la relacion entre la distancia y los puntos de lidar no es lineal (los puntos bajan muy rapido conforme el objeto esta mas lejos). En la cnn pensamos que las imagenes de 64x64 van a dar mejor exactitud que las de 32x32.
- **Modelo y datos:** los 3 modelos, objetivo num_lidar_pts para lineal y MLP, recortes con 3 clases para la CNN.
- **Configuracion:** 34 trabajos, semilla 42. Lineal: ridge y lasso con alpha 0.01, 0.1, 1, 10. MLP: capas [32], [64,32], [128,64] por lr 0.001, 0.005, 0.01 por 30 y 60 epocas. CNN: 8 y 16 filtros por lr 0.001 y 0.003 por imagen 32 y 64, 2 capas, 40 epocas.
- **Resultados (la mejor de cada grid, elegida con validacion):**

| Modelo | Mejor job_id | Config | Validacion | Prueba | Tiempo (s) | Nodo |
|---|---|---|---|---|---|---|
| lineal | 313d6d20f022 | lasso, alpha 10 | RMSE 317.390, R2 0.1759 | RMSE 224.511, R2 0.0889 | 0.15 | 9252ab2e-8e48 |
| mlp | 7aa147fe40e4 | capas [128, 64], lr 0.001, 30 epocas | RMSE 92.365, R2 0.9302 | RMSE 68.682, R2 0.9147 | 4.985 | 5d5c8838-7eed |
| cnn | 02027fa28fd7 | 16 filtros, lr 0.003, imagen 64 | exactitud 0.7093 | exactitud 0.8260 | 505.41 | 30cbe283-0372 |

- **Los 34 trabajos:**

| job_id | Modelo | Configuracion | Validacion | Prueba | Tiempo (s) | Nodo |
|---|---|---|---|---|---|---|
| c279f7b3232e | lineal | ridge, alpha 0.01 | RMSE 360.857, R2 -0.0653 | RMSE 229.413, R2 0.0487 | 0.128 | 30cbe283-0372 |
| 6c5c8d8f9c96 | lineal | lasso, alpha 0.01 | RMSE 360.560, R2 -0.0635 | RMSE 229.362, R2 0.0492 | 3.082 | 9252ab2e-8e48 |
| 7beed88d6869 | lineal | ridge, alpha 0.1 | RMSE 360.835, R2 -0.0651 | RMSE 229.409, R2 0.0488 | 0.132 | cccb8674-5a6a |
| 6edb8466267c | lineal | lasso, alpha 0.1 | RMSE 357.880, R2 -0.0478 | RMSE 228.904, R2 0.0529 | 0.254 | 5d5c8838-7eed |
| 12c624002af5 | lineal | ridge, alpha 1 | RMSE 360.609, R2 -0.0638 | RMSE 229.371, R2 0.0491 | 0.132 | cccb8674-5a6a |
| 0a84fd2f4e50 | lineal | lasso, alpha 1 | RMSE 336.586, R2 0.0732 | RMSE 225.769, R2 0.0787 | 0.144 | 30cbe283-0372 |
| ddb0f9ea0624 | lineal | ridge, alpha 10 | RMSE 358.453, R2 -0.0511 | RMSE 229.004, R2 0.0521 | 0.209 | 9252ab2e-8e48 |
| 313d6d20f022 | lineal | lasso, alpha 10 | RMSE 317.390, R2 0.1759 | RMSE 224.511, R2 0.0889 | 0.15 | 9252ab2e-8e48 |
| c0118ed3b3e2 | mlp | capas [32], lr 0.001, 30 epocas | RMSE 284.466, R2 0.3380 | RMSE 139.981, R2 0.6458 | 1.003 | 9252ab2e-8e48 |
| 1c633a26ff89 | mlp | capas [32], lr 0.005, 30 epocas | RMSE 289.807, R2 0.3129 | RMSE 157.054, R2 0.5542 | 1.022 | 5d5c8838-7eed |
| 4bb859891cc8 | mlp | capas [32], lr 0.01, 30 epocas | RMSE 182.436, R2 0.7277 | RMSE 123.762, R2 0.7231 | 1.065 | cccb8674-5a6a |
| 8c68e4e93947 | mlp | capas [32], lr 0.001, 60 epocas | RMSE 348.554, R2 0.0061 | RMSE 137.126, R2 0.6601 | 2.568 | 30cbe283-0372 |
| 59e38b9f01eb | mlp | capas [32], lr 0.005, 60 epocas | RMSE 375.726, R2 -0.1549 | RMSE 149.011, R2 0.5987 | 3.02 | 5d5c8838-7eed |
| e8fd60a4426e | mlp | capas [32], lr 0.01, 60 epocas | RMSE 142.935, R2 0.8329 | RMSE 104.106, R2 0.8041 | 2.866 | cccb8674-5a6a |
| f3eaedd14efe | mlp | capas [64, 32], lr 0.001, 30 epocas | RMSE 158.289, R2 0.7950 | RMSE 96.464, R2 0.8318 | 2.53 | 9252ab2e-8e48 |
| 081c7ab77860 | mlp | capas [64, 32], lr 0.005, 30 epocas | RMSE 545.117, R2 -1.4309 | RMSE 85.638, R2 0.8674 | 2.423 | 30cbe283-0372 |
| 9d48ef008157 | mlp | capas [64, 32], lr 0.01, 30 epocas | RMSE 247.187, R2 0.5002 | RMSE 130.328, R2 0.6930 | 2.391 | 5d5c8838-7eed |
| 8b7b4283846b | mlp | capas [64, 32], lr 0.001, 60 epocas | RMSE 117.531, R2 0.8870 | RMSE 87.472, R2 0.8617 | 4.642 | cccb8674-5a6a |
| f2af3cd11ab7 | mlp | capas [64, 32], lr 0.005, 60 epocas | RMSE 104.113, R2 0.9113 | RMSE 67.604, R2 0.9174 | 5.032 | 9252ab2e-8e48 |
| 658ad3b10d56 | mlp | capas [64, 32], lr 0.01, 60 epocas | RMSE 159.833, R2 0.7910 | RMSE 93.785, R2 0.8410 | 4.892 | 30cbe283-0372 |
| 7aa147fe40e4 | mlp | capas [128, 64], lr 0.001, 30 epocas | RMSE 92.365, R2 0.9302 | RMSE 68.682, R2 0.9147 | 4.985 | 5d5c8838-7eed |
| ea2618988a6a | mlp | capas [128, 64], lr 0.005, 30 epocas | RMSE 120.027, R2 0.8821 | RMSE 76.442, R2 0.8944 | 4.58 | cccb8674-5a6a |
| 4ed01173802b | mlp | capas [128, 64], lr 0.01, 30 epocas | RMSE 220.629, R2 0.6018 | RMSE 111.174, R2 0.7766 | 4.599 | 9252ab2e-8e48 |
| e28649bf92ed | mlp | capas [128, 64], lr 0.001, 60 epocas | RMSE 106.143, R2 0.9078 | RMSE 70.770, R2 0.9095 | 8.705 | 30cbe283-0372 |
| e2bddb57fccc | mlp | capas [128, 64], lr 0.005, 60 epocas | RMSE 144.318, R2 0.8296 | RMSE 78.111, R2 0.8897 | 8.268 | 5d5c8838-7eed |
| 97ae6ac37f8b | mlp | capas [128, 64], lr 0.01, 60 epocas | RMSE 270.709, R2 0.4005 | RMSE 96.016, R2 0.8334 | 8.266 | cccb8674-5a6a |
| 57ce769a7bac | cnn | 8 filtros, lr 0.001, imagen 32 | exactitud 0.6575 | exactitud 0.7102 | 129.096 | cccb8674-5a6a |
| 0ff0844f0831 | cnn | 8 filtros, lr 0.001, imagen 64 | exactitud 0.6198 | exactitud 0.6879 | 324.833 | 30cbe283-0372 |
| a057e47d2460 | cnn | 8 filtros, lr 0.003, imagen 32 | exactitud 0.6893 | exactitud 0.7827 | 129.194 | 5d5c8838-7eed |
| 3b24c8e8aecc | cnn | 8 filtros, lr 0.003, imagen 64 | exactitud 0.6827 | exactitud 0.7715 | 324.303 | 9252ab2e-8e48 |
| cabe1e9ebc34 | cnn | 16 filtros, lr 0.001, imagen 32 | exactitud 0.6683 | exactitud 0.8043 | 204.571 | cccb8674-5a6a |
| 4f38df118c67 | cnn | 16 filtros, lr 0.001, imagen 64 | exactitud 0.6276 | exactitud 0.7443 | 575.254 | 5d5c8838-7eed |
| a4f9458e4726 | cnn | 16 filtros, lr 0.003, imagen 32 | exactitud 0.7045 | exactitud 0.8402 | 171.145 | 9252ab2e-8e48 |
| 02027fa28fd7 | cnn | 16 filtros, lr 0.003, imagen 64 | exactitud 0.7093 | exactitud 0.8260 | 505.41 | 30cbe283-0372 |

- **Conclusion:** La primera hipótesis se cumplió con claridad: el MLP le ganó por mucho a la regresión lineal (RMSE en prueba 68.7 contra 224.5). La lineal casi no explica nada, con R2 de 0.09 en prueba. La segunda no quedó clara. La mejor CNN sí fue de 64x64, pero ganó por solo 0.5 puntos en validación, y en 3 de los 4 pares con la misma configuración ganó la de 32x32. Además, lasso con alpha 10 está en el borde del grid, así que quizá un alpha mayor funcionaría mejor. De la clase "otros" no concluimos nada porque en prueba solo hay 3 recortes.

---

## E1 - Normalizar o no las variables

- **ID:** E1, job_id: `f2af3cd11ab7`, `7c6d1bf71886`, `7beed88d6869`, `5a40e5b9c10f`
- **Hipotesis:** sin normalizar la distancia (va de 0 a 50 m) pesa mucho mas que el tamaño o la visibilidad y el MLP aprende peor, entonces esperamos un RMSE mas alto sin normalizar. En ridge casi no deberia cambiar porque el alpha es chico.
- **Modelo y datos:** MLP y regresion lineal ridge, objetivo num_lidar_pts.
- **Configuracion:** MLP capas [64, 32], lr 0.005, 60 epocas, normalizado y sin normalizar. Ridge alpha 0.1 normalizado y sin normalizar. Semilla 42.
- **Resultados:**

| Variante | job_id | Validacion | Prueba | Tiempo (s) | Nodo |
|---|---|---|---|---|---|
| MLP normalizado | f2af3cd11ab7 | RMSE 104.113, R2 0.9113 | RMSE 67.604, R2 0.9174 | 5.032 | 9252ab2e-8e48 |
| MLP sin normalizar | 7c6d1bf71886 | RMSE 103.044, R2 0.9131 | RMSE 80.684, R2 0.8823 | 2.703 | 9252ab2e-8e48 |
| Ridge normalizado | 7beed88d6869 | RMSE 360.835, R2 -0.0651 | RMSE 229.409, R2 0.0488 | 0.132 | cccb8674-5a6a |
| Ridge sin normalizar | 5a40e5b9c10f | RMSE 360.303, R2 -0.0620 | RMSE 229.319, R2 0.0495 | 0.078 | 30cbe283-0372 |

- **Conclusion:** Se cumplió a medias. En validación el MLP quedó casi igual con y sin normalizar (RMSE 104.1 contra 103.0), pero en prueba sin normalizar fue 19% peor (80.7 contra 67.6). En ridge casi no cambió nada, como esperábamos. Normalizar ayudó en prueba, pero menos de lo que pensábamos, y con una sola semilla no podemos asegurar que la diferencia sea real.

---

## E2 - Predecir la velocidad en lugar de los puntos de lidar

- **ID:** E2, job_id: `2253f545dca7`, `3dbd379667b4`
- **Hipotesis:** la velocidad casi no depende del tamaño ni de la distancia, solo un poco de la categoria (los coches se mueven y los conos no). Esperamos un R2 bajo en los dos modelos y que el MLP le gane poquito a la lineal.
- **Modelo y datos:** ridge y MLP, objetivo velocidad (se quitan las filas donde nuscenes no da la velocidad).
- **Configuracion:** ridge alpha 1. MLP capas [64, 32], lr 0.005, 60 epocas. Semilla 42.
- **Resultados:**

| Variante | job_id | Validacion | Prueba | Tiempo (s) | Nodo |
|---|---|---|---|---|---|
| Ridge velocidad | 2253f545dca7 | RMSE 5.524, R2 -0.2051 | RMSE 6.400, R2 -0.4622 | 0.082 | cccb8674-5a6a |
| MLP velocidad | 3dbd379667b4 | RMSE 5.253, R2 -0.0895 | RMSE 6.004, R2 -0.2866 | 2.744 | 30cbe283-0372 |

- **Conclusion:** Acertamos en que el R2 sería bajo y que el MLP ganaría por poco, pero salió peor de lo esperado. El R2 es negativo en validación y en prueba en los dos modelos, o sea que predecir siempre el promedio habría sido mejor. El MLP llegó a R2 0.49 en entrenamiento, así que aprendió cosas que no sirven en otras escenas. Con estas variables no se puede predecir la velocidad.

---

## E3 - CNN con mas capas

- **ID:** E3, job_id: `4565a9305f97`, `4f38df118c67`, `c08b611aaaec`
- **Hipotesis:** con 3 capas la red ve patrones mas grandes del recorte y deberia distinguir mejor los peatones de los conos y barreras, entonces esperamos mas exactitud que con 1 o 2 capas, pero que tarde mas.
- **Modelo y datos:** CNN, recortes de 64x64, 3 clases.
- **Configuracion:** 16 filtros, lr 0.001, 40 epocas, imagen 64, con 1, 2 y 3 capas. Semilla 42. La de 2 capas es igual a una del grid de referencia entonces el sistema no la vuelve a entrenar (tiene el mismo job_id).
- **Resultados:**

| Variante | job_id | Validacion | Prueba | Tiempo (s) | Nodo |
|---|---|---|---|---|---|
| CNN 1 capa | 4565a9305f97 | exactitud 0.6176 | exactitud 0.7115 | 329.7 | 30cbe283-0372 |
| CNN 2 capas | 4f38df118c67 | exactitud 0.6276 | exactitud 0.7443 | 575.254 | 5d5c8838-7eed |
| CNN 3 capas | c08b611aaaec | exactitud 0.7141 | exactitud 0.8675 | 626.067 | cccb8674-5a6a |

- **Conclusion:** Se cumplió: más capas dieron más exactitud y más tiempo. En prueba la exactitud fue 0.7115 con 1 capa, 0.7443 con 2 y 0.8675 con 3, y el tiempo fue 330, 575 y 626 s. Los peatones bien clasificados pasaron de 326 a 426 y a 439 de 523. Con 3 capas también superó por muy poco a la mejor CNN del grid en validación (0.7141 contra 0.7093). Hay sobreajuste: entrenamiento llegó a 0.94 y validación a 0.71. Lo de conos y barreras no se puede comprobar porque en prueba solo hay 3 recortes de "otros".

---

## E4 - Cambiar solo la semilla en la CNN

- **ID:** E4, job_id: `7bcef2f75c11`, `f49e6345037e`, `93d328bf4537`
- **Hipotesis:** con la misma configuracion y diferente semilla la exactitud se deberia mover poco (menos de 2 puntos). Si se mueve mas entonces las diferencias chicas entre configuraciones del grid no son confiables.
- **Modelo y datos:** CNN, recortes de 32x32, 3 clases.
- **Configuracion:** 8 filtros, 2 capas, lr 0.001, 40 epocas, imagen 32, semillas 1, 2 y 3.
- **Resultados:**

| Variante | job_id | Validacion | Prueba | Tiempo (s) | Nodo |
|---|---|---|---|---|---|
| semilla 1 | 7bcef2f75c11 | exactitud 0.6868 | exactitud 0.7090 | 86.57 | 30cbe283-0372 |
| semilla 2 | f49e6345037e | exactitud 0.6764 | exactitud 0.7820 | 90.296 | 9252ab2e-8e48 |
| semilla 3 | 93d328bf4537 | exactitud 0.6657 | exactitud 0.7356 | 84.603 | 5d5c8838-7eed |

- **Conclusion:** No se cumplió. Con solo cambiar la semilla, la exactitud se movió 2.1 puntos en validación (de 0.6657 a 0.6868) y 7.3 puntos en prueba (de 0.7090 a 0.7820). Por eso las diferencias chicas entre configuraciones de la CNN no son confiables, por ejemplo los 0.5 puntos entre las dos mejores del grid. La mejora de E3 (8.7 puntos en validación) es mayor que esa variación, pero para estar seguros habría que repetirla con varias semillas.
