# Bitacora de experimentos

Equipo Los Voyagers: Luis Diego Hernández López, Diego Azariel Angelo Fausto Hernández, Christopher Daniel Banda Hernández

Todos los trabajos se mandan por el sistema, no a mano:

```
docker compose up -d --scale nodo=4
docker compose run --rm cliente python cliente.py experimentos
```

Ese comando manda el conjunto de referencia y los experimentos de `experimentos/experimentos.json`, espera a que terminen y escribe `resultados/BITACORA_generada.md` con los job_id, las metricas de validacion y prueba, el tiempo y el nodo que corrio cada uno. De ahi pasamos las tablas a este archivo.

Datos en todos: nuScenes mini (version mini-c935d0ae7d), particion por escena de particion.json (train: 0061, 0103, 0655, 0757, 0916, 1094 / val: 0553, 1077 / test: 0796, 1100). Variables de la tabla: distancia, ancho, largo, alto, visibilidad y categoria en one hot. Semilla 42 si no se dice otra.

---

## REF - Conjunto de referencia

- **ID:** REF. grid_id lineal: ______ mlp: ______ cnn: ______
- **Hipotesis:** pensamos que el MLP le va a ganar a la regresion lineal en RMSE porque la relacion entre la distancia y los puntos de lidar no es lineal (los puntos bajan muy rapido conforme el objeto esta mas lejos). En la cnn pensamos que las imagenes de 64x64 van a dar mejor exactitud que las de 32x32.
- **Modelo y datos:** los 3 modelos, objetivo num_lidar_pts para lineal y MLP, recortes con 3 clases para la CNN.
- **Configuracion:** 34 trabajos, semilla 42. Lineal: ridge y lasso con alpha 0.01, 0.1, 1, 10. MLP: capas [32], [64,32], [128,64] por lr 0.001, 0.005, 0.01 por 30 y 60 epocas. CNN: 8 y 16 filtros por lr 0.001 y 0.003 por imagen 32 y 64, 2 capas, 30 epocas.
- **Resultados (la mejor de cada grid, elegida con validacion):**

| Modelo | Mejor job_id | Config | Validacion | Prueba | Nodo |
|---|---|---|---|---|---|
| lineal | | | | | |
| mlp | | | | | |
| cnn | | | | | |

- **Conclusion:**

---

## E1 - Normalizar o no las variables

- **ID:** E1, job_id: ______
- **Hipotesis:** sin normalizar la distancia (va de 0 a 50 m) pesa mucho mas que el tamaño o la visibilidad y el MLP aprende peor, entonces esperamos un RMSE mas alto sin normalizar. En ridge casi no deberia cambiar porque el alpha es chico.
- **Modelo y datos:** MLP y regresion lineal ridge, objetivo num_lidar_pts.
- **Configuracion:** MLP capas [64, 32], lr 0.005, 60 epocas, normalizado y sin normalizar. Ridge alpha 0.1 normalizado y sin normalizar. Semilla 42.
- **Resultados:**

| Variante | job_id | Validacion | Prueba | Tiempo (s) | Nodo |
|---|---|---|---|---|---|
| MLP normalizado | | | | | |
| MLP sin normalizar | | | | | |
| Ridge normalizado | | | | | |
| Ridge sin normalizar | | | | | |

- **Conclusion:**

---

## E2 - Predecir la velocidad en lugar de los puntos de lidar

- **ID:** E2, job_id: ______
- **Hipotesis:** la velocidad casi no depende del tamaño ni de la distancia, solo un poco de la categoria (los coches se mueven y los conos no). Esperamos un R2 bajo en los dos modelos y que el MLP le gane poquito a la lineal.
- **Modelo y datos:** ridge y MLP, objetivo velocidad (se quitan las filas donde nuscenes no da la velocidad).
- **Configuracion:** ridge alpha 1. MLP capas [64, 32], lr 0.005, 60 epocas. Semilla 42.
- **Resultados:**

| Variante | job_id | Validacion | Prueba | Tiempo (s) | Nodo |
|---|---|---|---|---|---|
| Ridge velocidad | | | | | |
| MLP velocidad | | | | | |

- **Conclusion:**

---

## E3 - CNN con mas capas

- **ID:** E3, job_id: ______
- **Hipotesis:** con 3 capas la red ve patrones mas grandes del recorte y deberia distinguir mejor los peatones de los conos y barreras, entonces esperamos mas exactitud que con 1 o 2 capas, pero que tarde mas.
- **Modelo y datos:** CNN, recortes de 64x64, 3 clases.
- **Configuracion:** 16 filtros, lr 0.001, 30 epocas, imagen 64, con 1, 2 y 3 capas. Semilla 42. La de 2 capas es igual a una del grid de referencia entonces el sistema no la vuelve a entrenar (tiene el mismo job_id).
- **Resultados:**

| Variante | job_id | Validacion | Prueba | Tiempo (s) | Nodo |
|---|---|---|---|---|---|
| CNN 1 capa | | | | | |
| CNN 2 capas | | | | | |
| CNN 3 capas | | | | | |

- **Conclusion:**

---

## E4 - Cambiar solo la semilla en la CNN

- **ID:** E4, job_id: ______
- **Hipotesis:** con la misma configuracion y diferente semilla la exactitud se deberia mover poco (menos de 2 puntos). Si se mueve mas entonces las diferencias chicas entre configuraciones del grid no son confiables.
- **Modelo y datos:** CNN, recortes de 32x32, 3 clases.
- **Configuracion:** 8 filtros, 2 capas, lr 0.001, 30 epocas, imagen 32, semillas 1, 2 y 3.
- **Resultados:**

| Variante | job_id | Validacion | Prueba | Tiempo (s) | Nodo |
|---|---|---|---|---|---|
| semilla 1 | | | | | |
| semilla 2 | | | | | |
| semilla 3 | | | | | |

- **Conclusion:**
