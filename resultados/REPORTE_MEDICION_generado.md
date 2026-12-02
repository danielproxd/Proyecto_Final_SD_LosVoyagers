# Reporte de medicion (generado por medir.py)

Equipo Los Voyagers: Luis Diego Hernandez Lopez, Diego Azariel Angelo Fausto Hernandez, Christopher Daniel Banda Hernandez

Generado el 2026-12-02 14:45. Conjunto de referencia: 34 trabajos (8 lineal, 18 MLP, 8 CNN), semilla 42.

Version de datos: ver `datos/version.txt`. Hardware: Intel Core i5-13450HX, 10 nucleos (16 hilos), 16 GB de RAM, Windows 11 con Docker Desktop (WSL2)

## Tiempos

reduccion(%) = (T_base - T_distribuido) / T_base x 100

| Configuracion | Repeticiones | Promedio (s) | Desv. estandar (s) | Min (s) | Max (s) | Reduccion (%) | Aceleracion |
|---|---|---|---|---|---|---|---|
| Base (sin distribuir) | 3 | 1474.7 | 16.3 | 1461.3 | 1492.8 | - | 1.00x |
| 1 nodo(s) | 3 | 1708.9 | 20.1 | 1696.5 | 1732.2 | -15.9 | 0.86x |
| 2 nodo(s) | 3 | 1050.3 | 32.9 | 1025.6 | 1087.7 | 28.8 | 1.40x |
| 4 nodo(s) | 3 | 838.6 | 5.1 | 833.9 | 843.9 | 43.1 | 1.76x |

Tiempos de cada corrida:

| Configuracion | Repeticion | Tiempo (s) |
|---|---|---|
| base | 1 | 1469.9 |
| base | 2 | 1492.8 |
| base | 3 | 1461.3 |
| 1 nodo(s) | 1 | 1696.5 |
| 1 nodo(s) | 2 | 1732.2 |
| 1 nodo(s) | 3 | 1698.1 |
| 2 nodo(s) | 1 | 1037.7 |
| 2 nodo(s) | 2 | 1087.7 |
| 2 nodo(s) | 3 | 1025.6 |
| 4 nodo(s) | 1 | 843.9 |
| 4 nodo(s) | 2 | 833.9 |
| 4 nodo(s) | 3 | 837.9 |

Trabajos que hizo cada nodo en la repeticion 1:

| Configuracion | Nodo | Trabajos | CNN | Tiempo entrenando (s) |
|---|---|---|---|---|
| 1 nodo(s) | 7cfd1f5e-ddf7 | 34 | 8 | 1737 |
| 2 nodo(s) | 0cc6342d-af4c | 13 | 3 | 877 |
| 2 nodo(s) | 2ff2ae72-5d2f | 21 | 5 | 1051 |
| 4 nodo(s) | 308ae8de-3d7c | 8 | 2 | 353 |
| 4 nodo(s) | 502fd2e2-63f7 | 8 | 2 | 858 |
| 4 nodo(s) | ab8cb02a-a47d | 8 | 2 | 509 |
| 4 nodo(s) | c5c85857-925a | 10 | 2 | 712 |

## Metricas contra la referencia

Cada trabajo distribuido se compara contra el mismo job_id de la corrida base (base_r1). Tolerancia: diferencia relativa <= 1e-06 en cada metrica (sin contar el tiempo); la matriz de confusion debe ser identica.

| Corrida | Modelo | Trabajos que coinciden | Max. diferencia relativa |
|---|---|---|---|
| base_r2.json | lineal | 8/8 | 0.00e+00 |
| base_r2.json | mlp | 18/18 | 0.00e+00 |
| base_r2.json | cnn | 8/8 | 0.00e+00 |
| base_r3.json | lineal | 8/8 | 0.00e+00 |
| base_r3.json | mlp | 18/18 | 0.00e+00 |
| base_r3.json | cnn | 8/8 | 0.00e+00 |
| dist_n1_r1.json | lineal | 8/8 | 0.00e+00 |
| dist_n1_r1.json | mlp | 18/18 | 0.00e+00 |
| dist_n1_r1.json | cnn | 8/8 | 0.00e+00 |
| dist_n1_r2.json | lineal | 8/8 | 0.00e+00 |
| dist_n1_r2.json | mlp | 18/18 | 0.00e+00 |
| dist_n1_r2.json | cnn | 8/8 | 0.00e+00 |
| dist_n1_r3.json | lineal | 8/8 | 0.00e+00 |
| dist_n1_r3.json | mlp | 18/18 | 0.00e+00 |
| dist_n1_r3.json | cnn | 8/8 | 0.00e+00 |
| dist_n2_r1.json | lineal | 8/8 | 0.00e+00 |
| dist_n2_r1.json | mlp | 18/18 | 0.00e+00 |
| dist_n2_r1.json | cnn | 8/8 | 0.00e+00 |
| dist_n2_r2.json | lineal | 8/8 | 0.00e+00 |
| dist_n2_r2.json | mlp | 18/18 | 0.00e+00 |
| dist_n2_r2.json | cnn | 8/8 | 0.00e+00 |
| dist_n2_r3.json | lineal | 8/8 | 0.00e+00 |
| dist_n2_r3.json | mlp | 18/18 | 0.00e+00 |
| dist_n2_r3.json | cnn | 8/8 | 0.00e+00 |
| dist_n4_r1.json | lineal | 8/8 | 0.00e+00 |
| dist_n4_r1.json | mlp | 18/18 | 0.00e+00 |
| dist_n4_r1.json | cnn | 8/8 | 0.00e+00 |
| dist_n4_r2.json | lineal | 8/8 | 0.00e+00 |
| dist_n4_r2.json | mlp | 18/18 | 0.00e+00 |
| dist_n4_r2.json | cnn | 8/8 | 0.00e+00 |
| dist_n4_r3.json | lineal | 8/8 | 0.00e+00 |
| dist_n4_r3.json | mlp | 18/18 | 0.00e+00 |
| dist_n4_r3.json | cnn | 8/8 | 0.00e+00 |

## Mejor configuracion de cada modelo (elegida por validacion)

| Modelo | job_id | Configuracion | Metricas |
|---|---|---|---|
| lineal | 313d6d20f022 | `{"tipo": "lasso", "alpha": 10.0, "normalizar": true, "objetivo": "num_lidar_pts"}` | RMSE val 317.390, R2 val 0.1759 / RMSE test 224.511, R2 test 0.0889 |
| mlp | 7aa147fe40e4 | `{"capas": [128, 64], "lr": 0.001, "epocas": 30, "lote": 64, "normalizar": true, "objetivo": "num_lidar_pts"}` | RMSE val 92.365, R2 val 0.9302 / RMSE test 68.682, R2 test 0.9147 |
| cnn | 02027fa28fd7 | `{"filtros": 16, "capas": 2, "lr": 0.003, "epocas": 40, "tam_img": 64, "lote": 64}` | exactitud val 0.7093 / test 0.8260 |

Matriz de confusion (prueba) de la mejor CNN. Filas = real, columnas = predicho (vehiculo, peaton, otros):

| | vehiculo | peaton | otros |
|---|---|---|---|
| vehiculo | 921 | 119 | 49 |
| peaton | 104 | 410 | 9 |
| otros | 0 | 0 | 3 |

## Duracion por modelo en la corrida base

| Modelo | Trabajos | Promedio por trabajo (s) | Maximo (s) | Suma (s) |
|---|---|---|---|---|
| lineal | 8 | 0.4 | 2.4 | 3.2 |
| mlp | 18 | 2.5 | 5.5 | 44.7 |
| cnn | 8 | 177.3 | 366.5 | 1418.1 |
