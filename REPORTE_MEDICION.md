# Reporte de medicion

Equipo Los Voyagers
- Luis Diego Hernández López
- Diego Azariel Angelo Fausto Hernández
- Christopher Daniel Banda Hernández

Las tablas se llenan con lo que saca `python medir.py --nodos 1 2 4 --repeticiones 3` en `resultados/REPORTE_MEDICION_generado.md`.

## Como medimos

- Conjunto: el de referencia, 34 trabajos. 8 de regresion lineal (ridge y lasso con alpha 0.01, 0.1, 1 y 10), 18 de MLP (capas [32], [64,32] y [128,64] por lr 0.001, 0.005 y 0.01 por 30 y 60 epocas) y 8 de CNN (8 y 16 filtros por lr 0.001 y 0.003 por imagen de 32 y 64, 30 epocas para que hasta la cnn mas chica dure mas de un minuto).
- Datos: nuScenes mini preparado una vez con preparar_datos.py, la misma particion por escena (particion.json) y semilla 42 en todas las corridas. Version de datos: mini-c935d0ae7d
- T_base: los 34 trabajos uno por uno en un solo contenedor con la imagen del nodo, sin coordinador ni grpc (`docker compose run base`). Se cuenta desde que se lanza el contenedor hasta que termina.
- T_distribuido: desde el `docker compose up` (coordinador + los nodos de la laptop) hasta que el cliente recibe el ultimo resultado, o sea que cuenta el arranque de los contenedores. Los nodos de la otra compu se prenden antes y se quedan esperando a que el coordinador conteste. Antes de cada corrida se borra el estado del coordinador para que no use resultados guardados.
- Nodos: 1 nodo en la laptop; 2 nodos = 1 en la laptop y 1 en la otra compu; 4 nodos = 2 en la laptop y 2 en la otra compu. Cada nodo con limite de 2 cpu y 2 GB, maximo 2 trabajos a la vez (solo 1 cnn y 1 mlp) y 1 hilo por trabajo. La base corre en la laptop en un contenedor con los mismos limites y tambien 1 hilo, para que sea justo.
- Repeticiones: 3 de cada una, se reporta el promedio y la desviacion estandar.
- Formula: reduccion(%) = (T_base - T_distribuido) / T_base x 100
- Compus: laptop con Intel Core i7-1255U (10 nucleos, 12 hilos), 8 GB de RAM, Windows con Docker Desktop (WSL2), aqui corren el coordinador y la base. Otra compu: (procesador, nucleos y RAM), conectadas por la misma red.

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

(aqui va cuanto bajo el tiempo con 2 y 4 nodos y si fue proporcional o no)

Antes de esta medicion intentamos medir todo en la laptop sola. Con 2 nodos si bajo el tiempo (16%) pero con 4 nodos salia igual o peor que la base, porque con 4 entrenamientos a la vez cada uno tardaba como 4 veces mas (la laptop tiene un procesador de bajo consumo y se le baja la velocidad cuando trabajan varios nucleos). Por eso repartimos los nodos en 2 compus. Las metricas en esa medicion tambien salieron iguales a la base en los 34 trabajos.
