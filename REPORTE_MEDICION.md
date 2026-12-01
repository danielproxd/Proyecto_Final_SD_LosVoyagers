# Reporte de medicion

Equipo Los Voyagers
- Luis Diego Hernández López
- Diego Azariel Angelo Fausto Hernández
- Christopher Daniel Banda Hernández

Las tablas se llenan con lo que saca `python medir.py --nodos 1 2 4 --repeticiones 3` en `resultados/REPORTE_MEDICION_generado.md`.

## Como medimos

- Conjunto: el de referencia, 34 trabajos. 8 de regresion lineal (ridge y lasso con alpha 0.01, 0.1, 1 y 10), 18 de MLP (capas [32], [64,32] y [128,64] por lr 0.001, 0.005 y 0.01 por 30 y 60 epocas) y 8 de CNN (8 y 16 filtros por lr 0.001 y 0.003 por imagen de 32 y 64, 8 epocas).
- Datos: nuScenes mini preparado una vez con preparar_datos.py, la misma particion por escena (particion.json) y semilla 42 en todas las corridas. Version de datos: mini-c935d0ae7d
- T_base: los 34 trabajos uno por uno en un solo contenedor con la imagen del nodo, sin coordinador ni grpc (`docker compose run base`). Se cuenta desde que se lanza el contenedor hasta que termina.
- T_distribuido: desde el `docker compose up` (coordinador + N nodos) hasta que el cliente recibe el ultimo resultado, o sea que cuenta el arranque de los contenedores. Antes de cada corrida se borra el estado del coordinador para que no use resultados guardados.
- Nodos: 1, 2 y 4, cada uno con limite de 1 cpu y 1.5 GB, un trabajo a la vez y 1 hilo por trabajo. La base corre en un contenedor con los mismos limites y tambien 1 hilo, para que sea justo.
- Repeticiones: 3 de cada una, se reporta el promedio y la desviacion estandar.
- Formula: reduccion(%) = (T_base - T_distribuido) / T_base x 100
- Compu donde se midio: laptop con Intel Core i7-1255U (10 nucleos, 12 hilos), 8 GB de RAM, Windows con Docker Desktop (WSL2)

## Tiempos

| Configuracion | Repeticiones | Promedio (s) | Desv. estandar (s) | Min (s) | Max (s) | Reduccion (%) | Aceleracion |
|---|---|---|---|---|---|---|---|
| Base (sin distribuir) | 3 | | | | | - | 1.00x |
| 1 nodo | 3 | | | | | | |
| 2 nodos | 3 | | | | | | |
| 4 nodos | 3 | | | | | | |

## Metricas contra la referencia

Cada trabajo de las corridas distribuidas se compara contra el mismo job_id de la corrida base. Tolerancia: diferencia relativa de 1e-6 en cada metrica (sin contar el tiempo de entrenamiento) y la matriz de confusion tiene que ser igual.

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
| Regresion lineal | | | RMSE / R2 | RMSE / R2 |
| MLP | | | RMSE / R2 | RMSE / R2 |
| CNN | | | exactitud | exactitud |

Matriz de confusion de la mejor CNN (prueba):

| real \ predicho | vehiculo | peaton | otros |
|---|---|---|---|
| vehiculo | | | |
| peaton | | | |
| otros | | | |

## Analisis

(aqui va cuanto bajo el tiempo con 2 y 4 nodos y si fue proporcional o no. Lo que puede hacer que no sea lineal: el arranque de los contenedores, que al final quedan cnn largas corriendo mientras los otros nodos ya no tienen nada, y que si los 4 nodos estan en la misma compu se pelean por los mismos nucleos)
