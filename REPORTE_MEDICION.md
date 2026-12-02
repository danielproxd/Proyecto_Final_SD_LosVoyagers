# Reporte de medicion

Equipo Los Voyagers
- Diego Azariel Angelo Fausto Hernández
- Christopher Daniel Banda Hernández

Las tablas se llenan con lo que saca `python medir.py --nodos 1 2 4 --repeticiones 3` en `resultados/REPORTE_MEDICION_generado.md`.

## Como medimos

- Conjunto: el de referencia, 34 trabajos. 8 de regresion lineal (ridge y lasso con alpha 0.01, 0.1, 1 y 10), 18 de MLP (capas [32], [64,32] y [128,64] por lr 0.001, 0.005 y 0.01 por 30 y 60 epocas) y 8 de CNN (8 y 16 filtros por lr 0.001 y 0.003 por imagen de 32 y 64, 40 epocas para que las cnn duren alrededor de un minuto o mas). Las 2 cnn mas chicas (8 filtros, 32x32) quedaron justo en el limite: en la base tardaron de 58.4 a 65.5 seg y en las corridas con el sistema de 68 seg para arriba. Las otras 6 siempre pasaron del minuto.
- Datos: nuScenes mini preparado una vez con preparar_datos.py, la misma particion por escena (particion.json) y semilla 42 en todas las corridas. Version de datos: mini-c935d0ae7d
- T_base: los 34 trabajos uno por uno en un solo contenedor con la imagen del nodo, sin coordinador ni grpc (`docker compose run base`). Se cuenta desde que se lanza el contenedor hasta que termina.
- T_distribuido: desde el `docker compose up` (coordinador + nodos) hasta que el cliente recibe el ultimo resultado, o sea que cuenta el arranque de los contenedores. Antes de cada corrida se borra el estado del coordinador para que no use resultados guardados.
- Nodos: 1, 2 y 4 contenedores nodo, todos en la misma laptop (`--scale nodo=N`). Cada nodo con limite de 2 cpu y 2 GB, maximo 2 trabajos a la vez (solo 1 cnn y 1 mlp) y 1 hilo por trabajo. La base corre en la misma laptop en un contenedor con los mismos limites y tambien 1 hilo, para que sea justo.
- Repeticiones: 3 de cada una, se reporta el promedio y la desviacion estandar.
- Formula: reduccion(%) = (T_base - T_distribuido) / T_base x 100
- Compu: una sola laptop con Intel Core i5-13450HX (10 nucleos, 16 hilos) y 16 GB de RAM, Windows 11 con Docker Desktop (motor de Docker 29.9.3, WSL2, Docker ve 16 cpu y 7.6 GB). Estuvo conectada a la corriente y sin suspenderse toda la medicion. Fecha: 2 de diciembre de 2026, de 10:31 a 14:45. Las 12 corridas se hicieron una tras otra.

## Tiempos

| Configuracion | Repeticiones | Promedio (s) | Desv. estandar (s) | Min (s) | Max (s) | Reduccion (%) | Aceleracion |
|---|---|---|---|---|---|---|---|
| Base (sin distribuir) | 3 | 1474.7 | 16.3 | 1461.3 | 1492.8 | - | 1.00x |
| 1 nodo | 3 | 1708.9 | 20.1 | 1696.5 | 1732.2 | -15.9 | 0.86x |
| 2 nodos | 3 | 1050.3 | 32.9 | 1025.6 | 1087.7 | 28.8 | 1.40x |
| 4 nodos | 3 | 838.6 | 5.1 | 833.9 | 843.9 | 43.1 | 1.76x |

El -15.9 de 1 nodo quiere decir que tardo mas que la base. Los tiempos de cada repeticion estan en `resultados/REPORTE_MEDICION_generado.md`.

## Metricas contra la referencia

Cada trabajo de las corridas distribuidas se compara contra el mismo job_id de la corrida base. Tolerancia: diferencia relativa de 1e-6 en cada metrica (sin contar el tiempo de entrenamiento) y la matriz de confusion tiene que ser igual.

| Corrida | Modelo | Trabajos que coinciden | Max. diferencia relativa |
|---|---|---|---|
| 1 nodo | lineal | 8/8 en las 3 repeticiones | 0 |
| 1 nodo | mlp | 18/18 en las 3 repeticiones | 0 |
| 1 nodo | cnn | 8/8 en las 3 repeticiones | 0 |
| 2 nodos | lineal | 8/8 en las 3 repeticiones | 0 |
| 2 nodos | mlp | 18/18 en las 3 repeticiones | 0 |
| 2 nodos | cnn | 8/8 en las 3 repeticiones | 0 |
| 4 nodos | lineal | 8/8 en las 3 repeticiones | 0 |
| 4 nodos | mlp | 18/18 en las 3 repeticiones | 0 |
| 4 nodos | cnn | 8/8 en las 3 repeticiones | 0 |

## Mejor configuracion de cada modelo

| Modelo | job_id | Configuracion | Validacion | Prueba |
|---|---|---|---|---|
| Regresion lineal | 313d6d20f022 | lasso, alpha 10, normalizado | RMSE 317.39 / R2 0.176 | RMSE 224.51 / R2 0.089 |
| MLP | 7aa147fe40e4 | capas [128, 64], lr 0.001, 30 epocas, normalizado | RMSE 92.37 / R2 0.930 | RMSE 68.68 / R2 0.915 |
| CNN | 02027fa28fd7 | 16 filtros, 2 capas, lr 0.003, imagen 64, 40 epocas | exactitud 0.7093 | exactitud 0.8260 |

Matriz de confusion de la mejor CNN (prueba):

| real \ predicho | vehiculo | peaton | otros |
|---|---|---|---|
| vehiculo | 921 | 119 | 49 |
| peaton | 104 | 410 | 9 |
| otros | 0 | 0 | 3 |

Ojo: en prueba solo hay 3 recortes de otros (de 1615), entonces de esa clase no se puede concluir nada. Como 1089 de los 1615 son vehiculos, contestar siempre vehiculo daria 0.674 de exactitud.

## Analisis

**El tiempo bajo 28.8% con 2 nodos y 43.1% con 4 nodos.** Con 1 nodo subio 15.9%. La variacion entre repeticiones fue chica (desviacion de 0.6% a 3.1% del promedio) y las diferencias entre configuraciones son mucho mas grandes que eso.

**No fue proporcional.** Con 4 nodos lo ideal seria 4 veces mas rapido y salio 1.76. En los datos se ven dos causas:

1. Los trabajos se frenan entre ellos. Una cnn tarda en promedio 178 seg en la base, 211 con 1 nodo, 236 con 2 y 291 con 4. Sumando lo que dura cada trabajo, la base junta unos 1472 seg y con 4 nodos como 2420, o sea 64% mas. Creemos que es porque los 4 nodos comparten el mismo procesador, la memoria y la temperatura de la laptop, pero eso no lo medimos por separado.
2. El reparto no queda parejo. La cola manda primero las cnn, pero entre las cnn el orden es por llegada y las mas pesadas (16 filtros, 64x64) entran al ultimo. En la repeticion 1 con 4 nodos, uno sumo 831 seg de cnn y otro solo 329, y al final todos esperan al que le toco la cnn pesada. Si cada cnn tardara lo mismo pero salieran primero las pesadas, calculamos que serian como 634 seg de cnn y no 831.

**Con 1 nodo es mas lento que la base** porque paga el coordinador, los latidos, los checkpoints y grpc, y no hay con quien repartir. Ademas corre dos trabajos a la vez. No medimos cuanto pone cada cosa.

**Casi todo el tiempo es de las cnn.** En la base son 1418 de 1466 seg de entrenamiento (97%). Las lineales y los mlp son tan cortos que casi no ayudan a bajar el tiempo.

**Las metricas salieron identicas.** Los 34 trabajos de las 9 corridas distribuidas dieron lo mismo que la base, diferencia 0 (la tolerancia era 1e-6), y las matrices de confusion son iguales. Ningun trabajo se reasigno en la medicion. Repartir el trabajo no cambio los resultados.

**Que mejorariamos:** ordenar tambien las cnn de la mas pesada a la mas ligera para que no quede una larga sola al final (ahorita solo se ordena por tipo de modelo), y usar mas computadoras para que no compitan por el mismo procesador.

### Medicion anterior

Antes intentamos medir todo en otra laptop (Intel Core i7-1255U, 10 nucleos, 12 hilos, 8 GB de RAM). Con 2 nodos si bajo el tiempo (16%) pero con 4 nodos salia igual o peor que la base, porque con 4 entrenamientos a la vez cada uno tardaba como 4 veces mas (esa laptop tiene un procesador de bajo consumo y se le baja la velocidad cuando trabajan varios nucleos). Por eso planeamos repartir los nodos en 2 compus, pero al final medimos en una laptop con mejor procesador. Las metricas en esa medicion tambien salieron iguales a la base en los 34 trabajos. Esos tiempos no se mezclan con los de arriba porque son de otro equipo.
