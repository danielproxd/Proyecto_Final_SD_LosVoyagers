# Arquitectura

Equipo Los Voyagers: Luis Diego Hernández López, Diego Azariel Angelo Fausto Hernández, Christopher Daniel Banda Hernández

![arquitectura](docs/arquitectura.png)

## Componentes

| Componente | Contenedor / imagen | Que hace |
|---|---|---|
| Coordinador | `coordinador` / sd-ligera | Recibe las peticiones por gRPC, genera los trabajos (y las combinaciones del grid), tiene la cola y el estado de cada trabajo, vigila heartbeats y plazos, reasigna, guarda resultados y su estado en disco |
| Nodo | `nodo` (se escala con `--scale`) / sd-nodo | Pide trabajo cuando tiene lugar, corre el pipeline en un proceso aparte, manda avance + checkpoints y al final el resultado. Manda heartbeat cada 2 s |
| Cliente | `cliente` / sd-ligera | Lo que usa el usuario: enviar un trabajo, un grid, consultar estado, bajar metricas y modelo |
| Base | `base` / sd-nodo | Corre el conjunto de referencia sin el sistema para sacar T_base |
| Preparacion | `preparar` / sd-preparar | Convierte nuScenes en objetos.csv y recortes.npy, una sola vez |

Todos se hablan por gRPC (`app/entrenamiento.proto`). Las configuraciones y las metricas viajan como texto JSON dentro de los mensajes, asi no hay que hacer un mensaje distinto para cada modelo.

### Vida de un trabajo

1. El usuario manda `EnviarTrabajo(modelo, config, semilla)` o `EnviarGrid(...)`. Si el modelo no es lineal, mlp o cnn, o la config trae campos que no existen, se rechaza con `INVALID_ARGUMENT`.
2. El coordinador completa la config con los defaults y calcula el `job_id`. Si ya existe regresa el que ya estaba (no lo encola otra vez). Si no, lo deja `pendiente`.
3. Un nodo con lugar llama `PedirTrabajo(libres=[...])`. El coordinador le da el pendiente mas prioritario que quepa: primero CNN, luego MLP y al final lineal, para que los trabajos largos no queden solos al final. Pasa a `corriendo`, se guarda el nodo, el numero de intento y la hora.
4. El nodo lo corre en un proceso hijo. Cada epoca manda `ReportarAvance` (epoca, perdida) y cada cierto numero de epocas un checkpoint. Si el coordinador contesta `seguir=false` el nodo mata ese proceso.
5. Al final el nodo escribe metricas y modelo en una carpeta `.tmp`, la renombra, y manda `ReportarResultado`. El coordinador guarda un solo resultado por job_id (tambien con escritura atomica) y lo marca `terminado`.
6. Si algo falla (nodo caido, plazo vencido, error) el trabajo regresa a `pendiente` con `reasignaciones + 1`. Despues de 4 intentos queda `fallido`.

### Los tres pipelines

Las tres plantillas tienen la misma interfaz: `entrenar(config, semilla, dir_datos, avance, checkpoint) -> (metricas, modelo_bytes)`.

| Modelo | Tarea | Datos | Metricas |
|---|---|---|---|
| lineal.py | Ridge, Lasso u OLS para predecir num_lidar_pts con distancia, ancho, largo, alto, visibilidad y categoria (one-hot) | objetos.csv | RMSE y R² en train, val y test |
| mlp.py | MLPRegressor de scikit-learn, misma tarea. Se entrena epoca por epoca con `partial_fit` para poder mandar avance y checkpoints. La y se escala por dentro | objetos.csv | RMSE y R² |
| cnn.py | CNN en PyTorch (CPU): bloques conv 3x3 + ReLU + maxpool, el numero de filtros se duplica en cada capa, al final avgpool y una capa lineal a 3 clases | recortes.npy | exactitud y matriz de confusion |

La particion es por escena (`particion.json`): 6 escenas para entrenar, 2 para validacion y 2 para prueba. El mejor de cada grid se elige con validacion, no con prueba.

## Patrones de diseño

### Nucleo (los cinco obligatorios)

| Patron | Donde esta | Por que lo usamos |
|---|---|---|
| Coordinador con cola de trabajos | `coordinador.py`, clase `Estado` y `PedirTrabajo` | Alguien tiene que saber que trabajos hay, en que estado esta cada uno y de que nodo son, para poder reasignar los de un nodo que se cae. Tambien genera las combinaciones del grid y al final elige la mejor |
| Health check y heartbeat | `nodo.py` (`latidos`), `coordinador.py` (`vigilante`, `Heartbeat`), `healthcheck.py` y los `healthcheck` del compose | Cada nodo manda latido cada 2 s. Si faltan 3 seguidos (6 s) el coordinador lo marca caido y sus trabajos vuelven a la cola. Un nodo que no tiene sus datos dice `listo=false` y no recibe trabajos. Docker usa los health checks para no arrancar los nodos antes que el coordinador |
| Timeout (plazo) | `PLAZO_LINEAL/MLP/CNN` en el coordinador, `timeout=` en todas las llamadas gRPC | Un nodo lento no puede detener todo. Cada trabajo tiene un plazo segun el modelo (120 s lineal, 900 s MLP, 1800 s CNN, se cambian en el compose); si se vence se reasigna. Cada llamada gRPC tambien tiene su plazo para no quedarse colgada |
| Retry con backoff | `comun.con_reintento` | Si una llamada falla por algo pasajero (UNAVAILABLE, DEADLINE_EXCEEDED) se reintenta esperando 0.5, 1, 2, 4... s con jitter (un valor al azar entre la mitad y el total) y con un maximo de intentos. El jitter es para que todos los nodos no reintenten al mismo tiempo cuando el coordinador regresa. No se reintentan errores como INVALID_ARGUMENT porque van a fallar igual. Es seguro reintentar porque los trabajos son idempotentes |
| Idempotencia (job_id) | `comun.calcular_job_id`, `agregar_trabajo`, `ReportarResultado` | Ver la seccion de abajo |

### Recomendados (usamos dos)

| Patron | Donde esta | Por que lo usamos |
|---|---|---|
| Consumidores competidores | `nodo.py` (`correr`) y `PedirTrabajo` | Los nodos piden trabajo cuando estan libres en vez de que el coordinador se los mande. Un nodo rapido (o una PC con mejor procesador) termina antes y pide mas, y el reparto se equilibra solo. Ademas el coordinador no necesita saber la carga de cada nodo. `PedirTrabajo` espera hasta 2 s a que haya algo (long polling) para no estar preguntando a cada rato |
| Bulkhead | `CAPACIDAD` y `MAX_SLOTS` del nodo, limites `cpus`/`memory` del compose | Cada nodo corre maximo 2 trabajos y solo 1 CNN a la vez, y el contenedor tiene limite de 2 CPU y 3 GB, asi una CNN no tira al nodo ni se acaba la memoria |

### Otros que agregamos

| Que | Por que |
|---|---|
| Prioridad en la cola (CNN primero) | Si la cola fuera en orden de llegada, las CNN (las mas largas) podian quedar al final corriendo solas mientras los demas nodos estan sin hacer nada. Mandando primero las largas, el tiempo total baja |
| Checkpoints por job_id | Para MLP y CNN. El nodo los manda con el avance y el coordinador los guarda en disco. Si el trabajo se reasigna, el nuevo nodo lo recibe con `Asignacion.checkpoint` y sigue desde esa epoca. Al estar en el coordinador sirve aunque los nodos esten en otras PCs |
| Procesos con forkserver | Cada trabajo corre en un proceso hijo: usa su propio CPU (no le estorba el GIL), y si hay que cancelarlo se mata sin tirar el nodo. El forkserver ya tiene torch y sklearn importados, asi no se pierden 2-3 s por trabajo importandolos |

No usamos Circuit Breaker porque con el heartbeat, el plazo y el maximo de 4 intentos por trabajo ya se cubren los nodos que fallan, y preferimos dejarlo mas sencillo. Tampoco usamos Kafka, Embajador ni balanceadores externos, no hacian falta: la cola vive en el coordinador y los consumidores competidores ya reparten la carga.

## Idempotencia

| Requisito | Como lo resolvimos |
|---|---|
| Identificador determinista | `job_id = sha256(modelo, config completa, version de datos, semilla)[:12]`. Antes del hash la config se completa con los defaults y se ordenan las llaves, asi `{"alpha": 0.5}` y `{"tipo": "ridge", "alpha": 0.5, ...}` dan el mismo id. La version de datos es un hash de los archivos preparados, si cambian los datos cambia el id |
| Envio repetido | Si el job_id ya existe el coordinador regresa su estado (`nuevo=false`) y no lo vuelve a encolar. Si ya termino, el usuario ve `terminado` y puede bajar el resultado guardado sin que se entrene otra vez. Con los grids pasa lo mismo: un experimento que repite una configuracion del grid de referencia no la vuelve a entrenar |
| Resultado unico | Se guarda el primer resultado valido que llega por job_id. Si llega otro (por ejemplo de un nodo lento que ya habia sido reemplazado) se descarta con el mensaje "duplicado". Ademas cuando un trabajo se reasigna, el nodo viejo recibe `seguir=false` en su siguiente avance y se detiene |
| Escritura atomica | El nodo escribe metricas y modelo en una carpeta `.tmp` y la renombra con `os.replace`. El coordinador hace lo mismo con resultados, checkpoints y `estado.json` (archivo `.tmp` + fsync + rename) |
| Mismo resultado al repetir | Semillas fijas en todo: sklearn (`random_state`), torch (`manual_seed`), `use_deterministic_algorithms(True)`, y el orden de los lotes de cada epoca de la CNN sale de `semilla*1000 + epoca`. Por eso retomar de un checkpoint da exactamente lo mismo que no haberse cortado. Tambien se fija un hilo por trabajo (`HILOS_POR_TRABAJO=1`) porque con distinto numero de hilos las sumas en punto flotante cambian en los ultimos decimales |

Lo probamos: un trabajo de CNN al que le matamos el nodo en la epoca 5 se termino en otro nodo desde el checkpoint y dio la misma perdida final, hasta el ultimo decimal, que corriendolo de corrido.

## Tolerancia a fallos

| Falla | Que pasa |
|---|---|
| Se cae un nodo a media ejecucion | Dejan de llegar sus latidos. A los 6 s el vigilante lo marca caido y regresa sus trabajos a la cola. Otro nodo los toma y sigue desde el ultimo checkpoint. Si el nodo regresa, vuelve a mandar latido y se marca vivo (o se registra otra vez) |
| Nodo lento | Se vence el plazo del modelo, el trabajo se reasigna. El nodo lento recibe `seguir=false` y lo deja. El nodo tambien respeta el plazo por su lado: si ya se paso, mata el proceso |
| Resultados duplicados | Un solo resultado por job_id, el segundo se descarta (ver idempotencia) |
| Error dentro del pipeline | El nodo lo reporta con `ok=false`, el trabajo regresa a la cola. Despues de 4 intentos queda `fallido` (se puede volver a mandar) |
| Entrenamientos largos | Checkpoints por job_id: MLP cada 5 epocas y CNN cada epoca |
| Se cae el coordinador | Cada cambio importante (trabajo nuevo, asignado, reasignado, terminado) se guarda en `/estado/estado.json` con escritura atomica, en un volumen de Docker. Mientras no esta, los nodos siguen entrenando, los latidos fallan y las llamadas importantes (`ReportarResultado`, `Registrar`) se reintentan con backoff. Al arrancar, el coordinador lee el estado: lo terminado sigue terminado y lo pendiente sigue en la cola. A los nodos que conocia y a los trabajos que estaban corriendo les da tiempo de gracia (se reinicia el reloj). Si un nodo no regresa en 6 s se marca caido y se reasignan sus trabajos. Si regresa pero en su latido ya no reporta un trabajo que el coordinador tenia como suyo, ese trabajo vuelve a la cola. Lo que si se pierde es el avance de las epocas que pasaron mientras estaba caido si el nodo no pudo entregar sus checkpoints, pero se retoma del ultimo que si se guardo |

Lo que no cubrimos: el coordinador sigue siendo uno solo. Si se pierde el disco donde esta el volumen `estado` se pierde la cola. Para eso habria que replicar el estado en otro coordinador, y eso no lo pide el proyecto.

## Donde viven los datos

Elegimos **copia local en cada nodo**: `datos/` se monta en `/datos` como solo lectura. Es lo mas simple, no hay transferencia durante el entrenamiento y si el coordinador se pone lento no afecta la lectura de datos. El costo es copiar la carpeta una vez a cada PC antes de medir. Para que nadie entrene con otros datos sin darse cuenta, el nodo manda su `version.txt` al registrarse y revisa que cada trabajo traiga la misma version; si no coincide lo rechaza.
