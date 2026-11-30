# Reporte de medicion

**Equipo Los Voyagers**
- Luis Diego Hernández López
- Diego Azariel Angelo Fausto Hernández
- Christopher Daniel Banda Hernández

> Las tablas de abajo se llenan con lo que genera `python medir.py --nodos 1 2 4 --repeticiones 3` en `resultados/REPORTE_MEDICION_generado.md`. Hay que copiar esas tablas aqui y escribir el analisis al final.

## Como medimos

- **Conjunto:** el de referencia, 34 trabajos: 8 de regresion lineal (Ridge y Lasso con alpha 0.01, 0.1, 1 y 10), 18 de MLP (capas [32], [64,32], [128,64] x lr 0.001, 0.005, 0.01 x 30 y 60 epocas) y 8 de CNN (8 y 16 filtros x lr 0.001 y 0.003 x imagen de 32 y 64, 8 epocas).
- **Datos:** nuScenes mini preparado una vez con `preparar_datos.py`, misma particion por escena (`particion.json`) y semilla 42 en todas las corridas. Version de datos: `__________` (sale en `datos/version.txt`).
- **T_base:** los 34 trabajos en secuencia, en un solo contenedor con la imagen de nodo, sin coordinador ni gRPC (`docker compose run base`). Se cuenta desde que se lanza el contenedor hasta que termina.
- **T_distribuido:** desde `docker compose up` (coordinador + N nodos) hasta que el cliente recibe el ultimo resultado. Incluye el arranque de los contenedores. Antes de cada corrida se borra el estado del coordinador para que no use resultados guardados.
- **Nodos:** 1, 2 y 4, cada uno con limite de 2 CPU y 3 GB, maximo 2 trabajos a la vez (solo 1 CNN), 1 hilo por trabajo. La base tambien usa 1 hilo por trabajo para que sea justo.
- **Repeticiones:** 3 de cada configuracion, se reporta el promedio y la desviacion estandar.
- **Formula:** reduccion(%) = (T_base − T_distribuido) / T_base × 100
- **Hardware:** (procesador, nucleos, RAM, sistema operativo de la PC donde se midio)

## Tiempos

| Configuracion | Repeticiones | Promedio (s) | Desv. estandar (s) | Min (s) | Max (s) | Reduccion (%) | Aceleracion |
|---|---|---|---|---|---|---|---|
| Base (sin distribuir) | 3 | | | | | - | 1.00x |
| 1 nodo | 3 | | | | | | |
| 2 nodos | 3 | | | | | | |
| 4 nodos | 3 | | | | | | |

## Metricas contra la referencia

Cada trabajo de las corridas distribuidas se compara con el mismo job_id de la corrida base. Tolerancia: diferencia relativa de 1e-6 en cada metrica (sin contar el tiempo de entrenamiento) y la matriz de confusion igualita.

| Corrida | Modelo | Trabajos que coinciden | Max. diferencia relativa |
|---|---|---|---|
| 1 nodo | lineal | /8 | |
| 1 nodo | mlp | /18 | |
| 1 nodo | cnn | /8 | |
| 2 nodos | lineal | /8 | |
| 2 nodos | mlp | /18 | |
| 2 nodos | cnn | /8 | |
| 4 nodos | lineal | /8 | |
| 4 nodos | mlp | /18 | |
| 4 nodos | cnn | /8 | |

## Mejor configuracion de cada modelo

| Modelo | job_id | Configuracion | Validacion | Prueba |
|---|---|---|---|---|
| Regresion lineal | | | RMSE / R² | RMSE / R² |
| MLP | | | RMSE / R² | RMSE / R² |
| CNN | | | exactitud | exactitud |

Matriz de confusion de la mejor CNN (prueba):

| real \ predicho | vehiculo | peaton | otros |
|---|---|---|---|
| vehiculo | | | |
| peaton | | | |
| otros | | | |

## Analisis

(Escribir aqui: cuanto bajo el tiempo con 2 y 4 nodos, si la reduccion fue proporcional o no y por que. Cosas que pueden explicar que no sea lineal: el arranque de los contenedores, que al final quedan CNNs largas corriendo mientras otros nodos ya no tienen nada, y que si los 4 nodos estan en la misma PC se pelean por los mismos nucleos.)
