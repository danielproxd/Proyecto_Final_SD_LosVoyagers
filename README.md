# Proyecto final Sistemas Distribuidos - Servidor distribuido de pipelines de entrenamiento

Equipo **Los Voyagers**

| Integrante | Usuario GitHub |
|---|---|
| Diego Azariel Angelo Fausto Hernández | diegoo132 |
| Christopher Daniel Banda Hernández | danielproxd |

Es un sistema que recibe peticiones para entrenar 3 modelos (regresion lineal, MLP y CNN) con los datos de nuScenes mini y los reparte entre varios nodos. Todo corre en contenedores de docker y se comunica con gRPC. El coordinador tiene una cola de trabajos, los nodos le van pidiendo trabajo cuando estan libres y si un nodo se cae o se tarda mucho sus trabajos se le pasan a otro.

Otros documentos:

- [ARQUITECTURA.md](ARQUITECTURA.md) diagrama y tabla de patrones
- [REPORTE_MEDICION.md](REPORTE_MEDICION.md) tiempos y metricas
- [BITACORA.md](BITACORA.md) experimentos

## Que hay en cada carpeta

```
app/
  entrenamiento.proto   el servicio grpc del coordinador
  comun.py              cosas que usan todos (job_id, grids, retry con backoff)
  coordinador.py        cola de trabajos, heartbeat, timeouts, guarda el estado en disco
  nodo.py               el worker, pide trabajo, lo corre y manda el resultado
  pipelines/            lineal.py, mlp.py, cnn.py y datos.py
  cliente.py            lo que usa el usuario para mandar trabajos
  dashboard.py          dashboard en tiempo real (static/index.html es la pagina)
  base.py               corrida sin distribuir para sacar el T_base
  healthcheck.py        health check de los contenedores
preparacion/
  preparar_datos.py     saca objetos.csv y recortes.npy de nuscenes
  particion.json        que escenas van a train, val y test
  datos_prueba.py       datos falsos, solo para probar que levanta
experimentos/           los experimentos de la bitacora
Dockerfile              imagen del coordinador, el cliente y el dashboard
Dockerfile.nodo         imagen de los nodos (versiones fijas, solo cpu)
Dockerfile.preparar     imagen para preparar los datos
docker-compose.yml      todo el sistema en una compu
docker-compose.remoto.yml   para levantar nodos en otras compus
medir.py                mide los tiempos con 1, 2 y 4 nodos y hace el reporte
docs/                   diagrama de la arquitectura
resultados/             los json de la medicion y los reportes que generan medir.py y el cliente
```

## Que se necesita

- Docker Desktop con docker compose
- Python 3 en la compu, solo para correr medir.py (no ocupa instalar nada mas)
- nuScenes mini, la del drive del profe
- No se necesita GPU, todo corre en cpu

## 1. Preparar los datos (solo una vez)

Descomprimir nuScenes mini en la carpeta `nuscenes/` del proyecto, tiene que quedar asi:

```
nuscenes/
  maps/
  samples/
  sweeps/
  v1.0-mini/
```

Luego correr:

```
docker compose --profile prep build preparar
docker compose --profile prep run --rm preparar
```

Al final dice cuantos objetos y recortes salieron y la version de los datos. Todo queda en `datos/`:

- `objetos.csv` una fila por objeto con su categoria, ancho, largo, alto, distancia al coche, visibilidad, puntos de lidar y radar y velocidad
- `recortes.npy` el recorte de cada objeto en la camara donde se ve mas grande, de 64x64
- `recortes_meta.csv` escena, grupo (vehiculo, peaton u otros) y etiqueta de cada recorte
- `particion.json` 6 escenas para train, 2 para val y 2 para test, separado por escena no al azar
- `version.txt` un hash de los archivos, se usa para el job_id

Si los nodos van a estar en otras compus hay que copiarles la carpeta `datos/` completa. Decidimos tener una copia local en cada nodo porque asi no se pasan datos por la red mientras se entrena.

Si nada mas quieren ver que levanta sin tener nuscenes se puede usar `python preparacion/datos_prueba.py --salida datos` (ocupa numpy), pero son datos falsos y no sirven para el reporte.

## 2. Levantar el sistema

```
docker compose up -d --build --scale nodo=4
docker compose ps
```

Se prende el coordinador, 4 nodos y el dashboard. Los nodos esperan a que el health check del coordinador salga bien para arrancar. La primera vez se tarda porque descarga pytorch.

El dashboard queda en http://localhost:8081 (lo pusimos en el 8081 porque en una de nuestras compus el 8080 ya estaba ocupado, si se quiere otro se cambia en el docker-compose.yml).

Para ver lo que va pasando:

```
docker compose logs -f coordinador
docker compose logs -f nodo
```

## 3. Mandar trabajos

El cliente tambien es un contenedor, todo es con `docker compose run --rm cliente python cliente.py ...`

```
# un trabajo (-p clave=valor, se puede poner varias veces)
docker compose run --rm cliente python cliente.py enviar --modelo cnn -p filtros=16 -p epocas=40 --esperar

# grid search, -g para lo que cambia y -p para lo que se queda fijo
docker compose run --rm cliente python cliente.py grid --modelo lineal -g tipo=[ridge,lasso] -g alpha=[0.01,0.1,1,10] --esperar
docker compose run --rm cliente python cliente.py grid --modelo mlp -g "capas=[[32],[64,32]]" -g lr=[0.001,0.01] -p epocas=30 --esperar

# los 34 trabajos del conjunto de referencia
docker compose run --rm cliente python cliente.py referencia --salida referencia.json

# ver como van
docker compose run --rm cliente python cliente.py estado
docker compose run --rm cliente python cliente.py estado --grid GRID_ID

# metricas y modelo (con --guardar queda en resultados/modelos/)
docker compose run --rm cliente python cliente.py resultado JOB_ID --guardar

# experimentos de la bitacora
docker compose run --rm cliente python cliente.py experimentos
```

Al final del grid sale la mejor combinacion, la elegimos con validacion no con prueba.

Tambien se puede mandar la config en json con `--config` pero en powershell las comillas dan problemas, por eso hicimos lo de `-p` y `-g`.

Lo que acepta cada modelo (si no se manda algo se usa el default):

| Modelo | Campos y default |
|---|---|
| lineal | tipo (ridge, lasso u ols) = ridge, alpha = 1.0, normalizar = true, objetivo = num_lidar_pts |
| mlp | capas = [64, 32], lr = 0.001, epocas = 30, lote = 64, normalizar = true, objetivo = num_lidar_pts |
| cnn | filtros = 16, capas = 2, lr = 0.001, epocas = 40, tam_img = 64 (puede ser 16, 32 o 64), lote = 64 |

objetivo puede ser num_lidar_pts, num_radar_pts o velocidad. Si se manda otro modelo el coordinador lo rechaza con INVALID_ARGUMENT.

Ojo con las epocas de la CNN: el profe pide que un trabajo de CNN dure por lo menos un minuto. Con 8 epocas las de 32x32 tardaban como 20 seg, y con 30 epocas la mas chica tardo 59 seg, por eso las subimos a 40 en `GRIDS_REFERENCIA` de `app/comun.py`, asi las 2 mas chicas (8 filtros, 32x32) duran como un minuto (de 58.4 a 65.5 seg en la base, en las corridas con el sistema de 68 seg para arriba) y las otras 6 pasan del minuto. Si se cambia hay que volver a hacer el build.

## 4. Nodos en otras compus (opcional)

En la compu del coordinador se levanta normal, el puerto 50051 queda abierto. En las otras compus, con su copia de `datos/`:

```
$env:IP_COORDINADOR="148.220.214.199"
$env:NOMBRE="diego"
docker compose -f docker-compose.remoto.yml up -d --build --scale nodo=2
```

Es igual que en la practica P2.4, hay que poner la IP de la compu en la red (no la 172 de docker) y que el firewall deje pasar el 50051. Los nodos remotos salen en el log del coordinador con el nombre que se puso. Si se prenden antes que el coordinador se quedan intentando registrarse hasta que conteste.

La otra compu necesita el repo (`git clone https://github.com/danielproxd/Proyecto_Final_SD_LosVoyagers.git`) y una copia de la carpeta `datos/` igualita a la de la compu del coordinador, si no el coordinador no le da trabajos porque la version de datos no coincide (en el log del nodo sale `[datos]` y en el dashboard dice SIN DATOS).

## 5. Medir los tiempos

```
python medir.py --nodos 1 2 4 --repeticiones 3
```

La medicion del reporte la hicimos con ese comando, con todos los nodos en una sola laptop. Tambien se puede medir con 2 compus, por si en una sola los nodos se pelean por el procesador. Para eso:

```
python medir.py --nodos 1 2 4 --remotos 0 1 2 --ip IP_DE_ESTA_COMPU
```

`--remotos 0 1 2` quiere decir: con 1 nodo todo en esta compu, con 2 nodos uno aqui y uno en la otra, con 4 nodos dos aqui y dos en la otra. Antes de cada corrida que usa la otra compu el script dice que comando poner alla y espera a que le den Enter, y al terminar dice como apagarlos. Los nodos de la otra compu se prenden antes y se quedan esperando al coordinador, el tiempo empieza a contar cuando se prende el coordinador.

En cada repeticion corre la base (los 34 trabajos uno por uno en un contenedor, sin coordinador) y luego el sistema con 1, 2 y 4 nodos. Antes de cada corrida se borra el estado del coordinador con `docker compose down -v` porque si no los trabajos saldrian directo de lo guardado por la idempotencia. El tiempo distribuido se cuenta desde el `docker compose up` hasta que llega el ultimo resultado, o sea que tambien cuenta el arranque de los contenedores.

Al final sale `resultados/REPORTE_MEDICION_generado.md` con el promedio, la desviacion, el % de reduccion y la comparacion de metricas contra la base. Si ya se midio y solo se quiere volver a hacer el reporte: `python medir.py --solo-reporte`.

Para que la medicion salga justa la base se corre en la compu del coordinador (la misma donde corren los nodos locales), hay que cerrar otros programas y no cambiar `HILOS_POR_TRABAJO`.

Si la medicion se corta a medio camino (por ej si docker se cae) se vuelve a correr el mismo comando y sigue donde se quedo, lo que ya estaba medido no se repite. Para empezar todo de cero esta `python medir.py --de-nuevo --nodos 1 2 4 --repeticiones 3`, eso mueve lo anterior a `resultados/anteriores_...`.

## Demostracion

El sistema se acuerda de los trabajos que ya hizo, si se van a repetir primero hay que borrar el estado (`docker compose down -v`), si no salen terminados luego luego y no hay que apagar. Ojo: eso borra los resultados y modelos que tenia guardados el coordinador, no los archivos de `resultados/`.

Con el sistema arriba (`docker compose up -d --build --scale nodo=3`), el dashboard abierto en http://localhost:8081 y el log del coordinador en otra terminal (`docker compose logs -f coordinador`).

**Envio repetido**

```
docker compose run --rm cliente python cliente.py repetido
```

Manda el mismo trabajo 3 veces (la tercera con la config escrita diferente pero es lo mismo). Las 3 dan el mismo job_id, la 2 y la 3 dicen `nuevo=False` y al final solo hay un trabajo con ese id.

**Se cae un nodo**

Se mandan 2 cnn con 3 nodos, asi queda uno libre que toma el trabajo de inmediato:

```
docker compose run --rm cliente python cliente.py grid --modelo cnn -g "filtros=[8,16]" -p lr=0.001 -p tam_img=32 -p epocas=40
# como a los 30 seg, NODO son los primeros 8 caracteres del nodo que esta entrenando (se ve en el dashboard):
docker stop NODO
```

Como a los 6 segundos (3 heartbeats perdidos) el coordinador marca el nodo como caido y regresa sus trabajos a la cola. En el log sale `[caido]`, `[reasignar]` y despues `[asignar] ... retoma checkpoint epoca N`, el otro nodo sigue desde el checkpoint no desde cero. En el dashboard la pista de ese nodo se pone roja y dice fuera de linea y el trabajo sale con ↺ (reasignado). Con `cliente.py estado` tambien se ve el trabajo con `reasig 1` y el nodo nuevo.

**Nodo lento**

Este nodo se espera 30 seg de mas en cada epoca. Para que se vea rapido se bajan `PLAZO_MLP` y `PLAZO_CNN` a 90 en el docker-compose.yml. Se usa una cnn chica de 10 epocas porque una normal se pasa de los 90 seg. Los nodos normales se apagan un momento para que el trabajo le toque al lento:

```
docker compose up -d --no-deps coordinador
docker compose stop nodo
docker compose --profile demo up -d --no-deps nodo_lento
# cuando el nodo lento ya salga en el dashboard:
docker compose run --rm --no-deps cliente python cliente.py enviar --modelo cnn -p filtros=8 -p tam_img=32 -p epocas=10 -p lr=0.001
# cuando ya lo este corriendo:
docker compose start nodo
```

Cuando se vence el plazo el trabajo se reasigna, otro nodo lo retoma del checkpoint y al nodo lento se le dice que ya no siga. Al terminar se quita el nodo lento (`docker compose --profile demo rm -sf nodo_lento`), se regresan los plazos como estaban y se hace `docker compose up -d --no-deps coordinador`.

**Resultado duplicado**

Si un nodo que ya fue reemplazado alcanza a mandar su resultado despues de que otro ya termino, el coordinador lo descarta (`[duplicado] ... descartado`). Solo se guarda un resultado por job_id.

**Se cae el coordinador**

```
docker compose kill coordinador
docker compose start coordinador
```

Al volver dice `Estado recuperado de disco` y sigue con lo que tenia. Los nodos van reintentando mientras no esta.

**Modelo invalido**

```
docker compose run --rm cliente python cliente.py invalido
```

Responde `INVALID_ARGUMENT - modelo 'xgboost' no soportado`.

## Apagar

```
docker compose down       # el estado se queda guardado
docker compose down -v    # borra tambien el estado del coordinador
```
