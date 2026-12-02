# Bitacora de experimentos

Equipo Los Voyagers: Luis Diego Hernández López, Diego Azariel Angelo Fausto Hernández, Christopher Daniel Banda Hernández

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

| Modelo | Mejor job_id | Config | Validacion | Prueba | Nodo |
|---|---|---|---|---|---|
| lineal | 313d6d20f022 | lasso, alpha 10 | RMSE 317.390, R2 0.1759 | RMSE 224.511, R2 0.0889 | 9252ab2e-8e48 |
| mlp | 7aa147fe40e4 | capas [128, 64], lr 0.001, 30 epocas | RMSE 92.365, R2 0.9302 | RMSE 68.682, R2 0.9147 | 5d5c8838-7eed |
| cnn | 02027fa28fd7 | 16 filtros, lr 0.003, imagen 64 | exactitud 0.7093 | exactitud 0.8260 | 30cbe283-0372 |

- **Conclusion:** Se cumplio la primera parte: el MLP le gano por mucho a la lineal (RMSE en prueba 68.7 contra 224.5). La lineal casi no explica nada (R2 de 0.09 en prueba). La segunda parte no queda clara: la mejor cnn si fue de 64x64, pero solo por 0.5 puntos en validacion, y en 3 de los 4 pares con la misma configuracion gano la de 32x32. Tambien vimos que lasso alpha 10 esta en la orilla del grid, entonces tal vez un alpha mas grande seria mejor. En la cnn solo hay 3 recortes de otros en prueba, de esa clase no concluimos nada.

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

- **Conclusion:** Se cumplio a medias. En validacion el MLP salio casi igual (RMSE 103.0 sin normalizar y 104.1 normalizado), pero en prueba sin normalizar fue 19% peor (80.7 contra 67.6). En ridge casi no cambio, como pensabamos. Aprendimos que normalizar ayudo en prueba pero no tanto como creiamos, y que con una sola semilla no es seguro.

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

- **Conclusion:** Se cumplio que el R2 es bajo y que el MLP gana por poco, pero salio peor de lo esperado: el R2 es negativo en validacion y en prueba en los dos modelos, o sea que predecir siempre el promedio seria mejor. En entrenamiento el MLP llego a R2 0.49, entonces aprendio cosas que no sirven en otras escenas. Aprendimos que con estas variables no se puede predecir la velocidad.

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

- **Conclusion:** Se cumplio que con 3 capas hay mas exactitud: 0.8675 en prueba contra 0.7443 con 2 y 0.7115 con 1, y tardo mas (626, 575 y 330 seg). Los peatones bien clasificados pasaron de 326 a 426 y a 439 de 523. Lo de los conos y barreras no se puede comprobar porque en prueba solo hay 3 recortes de otros. Tambien gana a la mejor cnn del grid en validacion (0.7141 contra 0.7093), pero por muy poco. El entrenamiento llego a 0.94 y la validacion a 0.71, entonces hay sobreajuste.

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

- **Conclusion:** No se cumplio. En validacion se movio 2.1 puntos (de 0.6657 a 0.6868) y en prueba 7.3 puntos (de 0.7090 a 0.7820) solo por cambiar la semilla. Aprendimos que las diferencias chicas entre configuraciones de la cnn no son confiables, por ejemplo las 0.5 puntos entre las dos mejores del grid. La mejora de E3 (8.7 puntos en validacion) es mas grande que eso, pero para estar seguros habria que repetirla con varias semillas.
