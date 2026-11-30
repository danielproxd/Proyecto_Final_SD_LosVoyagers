# Proyecto final: servidor distribuido de pipelines de entrenamiento

**Sistemas Distribuidos - Equipo Los Voyagers**

| Integrante | Matricula |
|---|---|
| Luis Diego Hernández López | 333337 |
| Diego Azariel Angelo Fausto Hernández | |
| Christopher Daniel Banda Hernández | |

Sistema que recibe peticiones para entrenar tres modelos (regresion lineal, MLP y CNN) con nuScenes mini y las reparte entre varios nodos. Todo corre en contenedores Docker y se comunica con gRPC. El coordinador tiene una cola de trabajos, los nodos le piden trabajo cuando tienen lugar, y si un nodo se cae o se pone lento sus trabajos se reasignan a otro.

- Diagrama y patrones: [ARQUITECTURA.md](ARQUITECTURA.md)
- Reporte de medicion: [REPORTE_MEDICION.md](REPORTE_MEDICION.md)
- Bitacora de experimentos: [BITACORA.md](BITACORA.md)

## Estructura

```
proyecto/
├── app/
│   ├── entrenamiento.proto     servicio gRPC del coordinador
│   ├── comun.py                modelos validos, job_id, grids, retry con backoff
│   ├── coordinador.py          cola de trabajos, heartbeat, timeouts, estado en disco
│   ├── nodo.py                 worker: pide trabajo, lo corre, manda avance y resultado
│   ├── pipelines/              plantillas lineal.py, mlp.py, cnn.py (misma interfaz) y datos.py
│   ├── cliente.py              lo que usa el usuario (enviar, grid, estado, resultado...)
│   ├── base.py                 corrida NO distribuida para sacar T_base
│   └── healthcheck.py          health check de los contenedores
├── preparacion/
│   ├── preparar_datos.py       nuScenes -> objetos.csv, recortes.npy (se corre una vez)
│   ├── particion.json          que escenas van a train, val y test
│   └── datos_prueba.py         datos falsos solo para probar que levanta
├── experimentos/experimentos.json   experimentos propios de la bitacora
├── Dockerfile                  imagen ligera (coordinador y cliente)
├── Dockerfile.nodo             imagen de nodo preparada (versiones fijas, solo CPU)
├── Dockerfile.preparar         imagen para preparar los datos (nuscenes-devkit)
├── docker-compose.yml          todo el sistema en una PC
├── docker-compose.remoto.yml   nodos en otras PCs
├── medir.py                    mide T_base y T_distribuido con 1, 2 y 4 nodos y arma el reporte
└── docs/arquitectura.png
```

## Requisitos

- Docker Desktop (o Docker Engine) con `docker compose`
- Python 3 en la PC solo para correr `medir.py` (no necesita librerias extra)
- nuScenes mini (la del Drive del profe), unos 4 GB descomprimida
- Ninguna GPU, todo corre en CPU

## Paso 1: preparar los datos (una sola vez)

1. Descomprimir nuScenes mini dentro de la carpeta `nuscenes/` del proyecto. Debe quedar asi:

```
nuscenes/
├── maps/
├── samples/
├── sweeps/
└── v1.0-mini/
```

2. Correr la preparacion (construye su propia imagen con la biblioteca de nuScenes):

```
docker compose --profile prep build preparar
docker compose --profile prep run --rm preparar
```

Al final dice cuantos objetos y recortes salieron y la version de los datos. Quedan en `datos/`:

| Archivo | Que tiene |
|---|---|
| objetos.csv | una fila por objeto: escena, categoria, grupo, ancho, largo, alto, distancia al vehiculo, visibilidad, num_lidar_pts, num_radar_pts, velocidad |
| recortes.npy | recorte de cada objeto en la camara donde se ve mas grande, 64x64x3 |
| recortes_meta.csv | escena, grupo (vehiculo, peaton, otros) y etiqueta de cada recorte |
| particion.json | 6 escenas train, 2 val, 2 test (separado por escena, no al azar) |
| version.txt | hash de los archivos, entra en el job_id |

3. Si los nodos van a estar en otras computadoras, copiar la carpeta `datos/` completa a cada una (la misma, para que la version coincida). Decidimos tener **copia local en cada nodo** porque asi no hay transferencia durante el entrenamiento y el coordinador no se vuelve cuello de botella.

> Si solo quieren ver que levanta sin tener nuScenes: `python preparacion/datos_prueba.py --salida datos` (necesita numpy). Son datos falsos, NO sirven para el reporte.

## Paso 2: levantar el sistema en una computadora

```
docker compose up -d --build --scale nodo=4
docker compose ps
```

Se levantan el coordinador y 4 nodos. Los nodos esperan a que el coordinador este sano (health check) antes de arrancar.

Ver los logs:

```
docker compose logs -f coordinador
docker compose logs -f nodo
```

## Paso 3: mandar trabajos (cliente)

El cliente tambien es un contenedor. Todos los comandos son `docker compose run --rm cliente python cliente.py ...`

```
# un trabajo (-p clave=valor, se puede repetir)
docker compose run --rm cliente python cliente.py enviar --modelo cnn -p filtros=16 -p epocas=8 --esperar

# grid search: -g clave=[valores] para lo que varia y -p para lo fijo.
# al final dice la mejor combinacion (elegida con validacion)
docker compose run --rm cliente python cliente.py grid --modelo lineal -g tipo=[ridge,lasso] -g alpha=[0.01,0.1,1,10] --esperar
docker compose run --rm cliente python cliente.py grid --modelo mlp -g "capas=[[32],[64,32]]" -g lr=[0.001,0.01] -p epocas=30 --esperar

# conjunto de referencia completo (34 trabajos)
docker compose run --rm cliente python cliente.py referencia --salida referencia.json

# estado de todos los trabajos, o de un grid
docker compose run --rm cliente python cliente.py estado
docker compose run --rm cliente python cliente.py estado --grid GRID_ID

# metricas y modelo entrenado (con --guardar queda en resultados/modelos/)
docker compose run --rm cliente python cliente.py resultado JOB_ID --guardar

# experimentos de la bitacora (genera resultados/BITACORA_generada.md)
docker compose run --rm cliente python cliente.py experimentos
```

Tambien se puede mandar la config como JSON con `--config` (y `--grid` / `--base`), pero en PowerShell las comillas dan problemas, por eso estan `-p` y `-g`.

Configuraciones que acepta cada modelo (si no se manda un campo se usa el default):

| Modelo | Campos (default) |
|---|---|
| lineal | tipo (ridge, lasso u ols), alpha (1.0), normalizar (true), objetivo (num_lidar_pts) |
| mlp | capas ([64, 32]), lr (0.001), epocas (30), lote (64), normalizar (true), objetivo (num_lidar_pts) |
| cnn | filtros (16), capas (2), lr (0.001), epocas (8), tam_img (64; puede ser 16, 32 o 64), lote (64) |

`objetivo` puede ser num_lidar_pts, num_radar_pts o velocidad. Cualquier otro modelo se rechaza con INVALID_ARGUMENT.

**Nota de las epocas de la CNN:** dejamos 8 epocas en el conjunto de referencia. Hay que revisar en la corrida base que la CNN de 64x64 tarde al menos un minuto en su PC; si tarda menos, subir `"epocas"` en `GRIDS_REFERENCIA` de `app/comun.py` y volver a construir (`docker compose build`).

## Paso 4: nodos en varias computadoras (opcional)

En la PC del coordinador se levanta normal (`docker compose up -d --build --scale nodo=2`), el puerto 50051 queda publicado. En cada una de las otras PCs, con su copia de `datos/`:

```
# PowerShell
$env:IP_COORDINADOR="148.220.214.199"
$env:NOMBRE="diego"
docker compose -f docker-compose.remoto.yml up -d --build --scale nodo=2
```

Es lo mismo que hicimos en la practica P2.4: hay que usar la IP de la PC en la red (no la 172 de Docker) y que el firewall deje pasar el 50051. Los nodos remotos salen en el log del coordinador con el nombre que se puso.

## Paso 5: medir la reduccion de tiempo

```
python medir.py --nodos 1 2 4 --repeticiones 3
```

Por cada repeticion corre la base (los 34 trabajos en secuencia en un solo contenedor, sin coordinador) y luego el sistema con 1, 2 y 4 nodos. Antes de cada corrida distribuida borra el estado del coordinador (`docker compose down -v`), si no los trabajos saldrian del cache por la idempotencia. El tiempo distribuido se toma desde el `docker compose up` hasta que llega el ultimo resultado, o sea que incluye el arranque de los contenedores.

Al final escribe `resultados/REPORTE_MEDICION_generado.md` con promedio, desviacion, % de reduccion y la comparacion de metricas trabajo por trabajo contra la base. Ese contenido se pasa a REPORTE_MEDICION.md. Si ya se midio y solo se quiere rearmar el reporte: `python medir.py --solo-reporte`.

Para que la medicion sea justa: misma PC, cerrar otros programas, mismo `datos/`, y no cambiar `HILOS_POR_TRABAJO` entre la base y los nodos.

## Demostracion en vivo

Con el sistema arriba (`docker compose up -d --scale nodo=3`) y el log del coordinador abierto en otra terminal (`docker compose logs -f coordinador`).

**1. Envio repetido (idempotencia)**

```
docker compose run --rm cliente python cliente.py repetido
```

Manda el mismo trabajo tres veces (la tercera con la config escrita diferente pero equivalente). Las tres dan el mismo job_id, la 2 y la 3 dicen `nuevo=False` y al final hay un solo trabajo con ese id.

**2. Caida de un nodo a media ejecucion**

```
docker compose run --rm cliente python cliente.py referencia
# en otra terminal, cuando ya esten corriendo CNNs:
docker compose ps
docker stop pipelines_sd-nodo-2
```

En unos 6 segundos (3 latidos perdidos) el coordinador marca el nodo como caido y regresa sus trabajos a la cola. En el log sale `[caido]`, `[reasignar]` y luego `[asignar] ... retoma checkpoint epoca N`: el otro nodo sigue desde el checkpoint, no desde cero.
Con `docker compose run --rm cliente python cliente.py estado` se ve el trabajo con `reasig 1` y el nodo nuevo.

**3. Nodo lento (timeout)**

```
docker compose --profile demo up -d nodo_lento
```

Este nodo duerme 30 s extra en cada epoca. Para que se vea rapido en la demo se pueden bajar los plazos: `PLAZO_MLP=90` y `PLAZO_CNN=90` en el docker-compose.yml y `docker compose up -d coordinador` (se recupera de disco). Despues se manda el conjunto de referencia. Al terminar la demo hay que regresar los plazos a como estaban, si no una CNN normal que tarde mas de 90 s tambien se reasigna. Cuando vence el plazo el trabajo se reasigna, y cuando el nodo lento manda su siguiente avance el coordinador le contesta `seguir=false` y se detiene.

**4. Resultado duplicado**

Si un nodo reemplazado alcanza a mandar su resultado despues de que otro ya termino, el coordinador lo descarta (`[duplicado] ... descartado`). Solo se guarda un resultado por job_id.

**5. Caida del coordinador**

```
docker compose kill coordinador
docker compose start coordinador
```

Al arrancar lee `/estado/estado.json` y dice `Estado recuperado de disco`. Los nodos reintentan con backoff mientras no esta, y siguen con sus trabajos. Ver ARQUITECTURA.md para el detalle.

**6. Modelo invalido**

```
docker compose run --rm cliente python cliente.py invalido
```

Responde `INVALID_ARGUMENT - modelo 'xgboost' no soportado`.

## Apagar todo

```
docker compose down        # deja guardado el estado (volumen)
docker compose down -v     # borra tambien el estado y los resultados del coordinador
```
