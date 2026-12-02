# Arquitectura

Equipo Los Voyagers: Diego Azariel Angelo Fausto Hernández, Christopher Daniel Banda Hernández

![arquitectura](docs/arquitectura.png)

## Componentes

| Componente | Contenedor / imagen | Que hace |
|---|---|---|
| Coordinador | coordinador / sd-ligera | recibe las peticiones por grpc, arma los trabajos (y las combinaciones del grid), tiene la cola y el estado de cada trabajo, vigila los heartbeats y los plazos, reasigna y guarda todo en disco |
| Nodo | nodo / sd-nodo (se escala con --scale) | pide trabajo cuando tiene lugar, lo corre en otro proceso, manda el avance y los checkpoints y al final el resultado. Manda heartbeat cada 2 seg |
| Cliente | cliente / sd-ligera | lo que usa el usuario para mandar un trabajo o un grid, ver el estado y bajar las metricas y el modelo |
| Dashboard | dashboard / sd-ligera | pagina en tiempo real (puerto 8081), recibe los eventos del coordinador por grpc streaming |
| Base | base / sd-nodo | corre el conjunto de referencia sin el sistema para sacar el T_base |
| Preparacion | preparar / sd-preparar | saca objetos.csv y recortes.npy de nuscenes, solo se corre una vez |

Todos se comunican con grpc, el servicio esta en `app/entrenamiento.proto`. Las configuraciones y las metricas van como texto json adentro de los mensajes, asi no tuvimos que hacer un mensaje diferente para cada modelo.

## Como va un trabajo

1. El usuario manda `EnviarTrabajo` (modelo, config y semilla) o `EnviarGrid`. Si el modelo no es lineal, mlp o cnn o la config trae campos que no existen se rechaza con INVALID_ARGUMENT.
2. El coordinador le pone los defaults a la config y saca el job_id. Si ya existia regresa el que ya estaba, si no lo deja como pendiente.
3. Un nodo con lugar llama `PedirTrabajo`. El coordinador le da el pendiente que le toque: primero cnn, luego mlp y al final lineal, para que los largos no se queden solos al final. El trabajo pasa a corriendo y se guarda el nodo, el numero de intento y la hora.
4. El nodo lo corre en un proceso hijo. Cada epoca manda `ReportarAvance` con la epoca y la perdida y cada cierto numero de epocas un checkpoint. Si el coordinador le contesta `seguir=false` el nodo mata ese proceso.
5. Al terminar el nodo escribe las metricas y el modelo en una carpeta .tmp, la renombra y manda `ReportarResultado`. El coordinador guarda un solo resultado por job_id y lo marca terminado.
6. Si algo falla (nodo caido, plazo vencido o error) el trabajo regresa a pendiente con una reasignacion mas. Despues de 4 intentos queda como fallido.

## Los 3 pipelines

Los tres tienen la misma funcion: `entrenar(config, semilla, dir_datos, avance, checkpoint)` y regresan las metricas y el modelo.

| Modelo | Que hace | Datos | Metricas |
|---|---|---|---|
| lineal.py | ridge, lasso u ols para predecir num_lidar_pts con distancia, ancho, largo, alto, visibilidad y categoria (one hot) | objetos.csv | RMSE y R2 en train, val y test |
| mlp.py | MLPRegressor de scikit-learn para lo mismo, lo entrenamos epoca por epoca con partial_fit para poder mandar el avance y los checkpoints | objetos.csv | RMSE y R2 |
| cnn.py | CNN en pytorch (cpu), bloques de conv 3x3 + relu + maxpool, los filtros se duplican en cada capa y al final una capa lineal a 3 clases | recortes.npy | exactitud y matriz de confusion |

La particion es por escena (`particion.json`), 6 escenas para entrenar, 2 para validacion y 2 para prueba. La mejor combinacion de cada grid se elige con validacion.

## Patrones de diseño

### Los 5 obligatorios

| Patron | Donde esta | Por que lo usamos |
|---|---|---|
| Coordinador con cola de trabajos | coordinador.py (clase Estado y PedirTrabajo) | alguien tiene que saber que trabajos hay, en que estado esta cada uno y en que nodo esta, si no no se pueden reasignar los de un nodo que se cae. Tambien arma las combinaciones del grid y elige la mejor |
| Health check y heartbeat | nodo.py (latidos), coordinador.py (vigilante), healthcheck.py y los healthcheck del compose | cada nodo manda heartbeat cada 2 seg, si faltan 3 seguidos (6 seg) el coordinador lo marca caido y sus trabajos regresan a la cola. Si un nodo no tiene sus datos manda listo=false y no le damos trabajo. Docker usa el health check para no prender los nodos antes que el coordinador |
| Timeout | PLAZO_LINEAL, PLAZO_MLP y PLAZO_CNN en el coordinador y timeout= en las llamadas grpc | para que un nodo lento no detenga todo. Cada trabajo tiene un plazo segun el modelo (120 seg lineal, 900 mlp, 3600 cnn, se cambian en el compose) y si se vence se reasigna. Las llamadas grpc tambien tienen su plazo para no quedarse colgadas, menos el stream de eventos del dashboard que se queda abierto a proposito (el coordinador le manda un ping cada segundo) |
| Retry con backoff | comun.py (con_reintento) | si una llamada falla por algo pasajero (UNAVAILABLE, DEADLINE_EXCEEDED o RESOURCE_EXHAUSTED) se vuelve a intentar esperando 0.5, 1, 2, 4 seg con jitter y con un maximo de intentos. El jitter es para que cuando regresa el coordinador no le reintenten todos los nodos al mismo tiempo. Errores como INVALID_ARGUMENT no se reintentan porque van a fallar igual. Se puede reintentar sin miedo porque los trabajos son idempotentes. El heartbeat y PedirTrabajo no usan con_reintento porque ya se repiten solos (cada 2 seg y en el ciclo del nodo) |
| Idempotencia (job_id) | comun.py (calcular_job_id), agregar_trabajo y ReportarResultado | esta explicado abajo |

### Recomendados (usamos 2)

| Patron | Donde esta | Por que lo usamos |
|---|---|---|
| Consumidores competidores | nodo.py (correr) y PedirTrabajo | los nodos piden trabajo cuando estan libres en lugar de que el coordinador se los mande. Un nodo mas rapido termina antes y pide mas, asi el reparto se equilibra solo y el coordinador no tiene que saber la carga de cada nodo. PedirTrabajo espera hasta 2 seg a que haya algo para no estar preguntando a cada rato |
| Bulkhead | CAPACIDAD y MAX_SLOTS del nodo y los limites de cpus y memory del compose | cada nodo limita cuantos trabajos corre a la vez segun el modelo: hasta 2 regresiones lineales juntas pero solo 1 MLP y 1 CNN, y maximo 2 trabajos en total. Ademas el contenedor tiene limite de 2 cpu y 2 GB, asi una cnn no tumba al nodo. Las imagenes de la cnn se guardan en memoria como uint8 y solo se pasa a float el lote que se va usando, al principio las pasabamos todas a float y con 4 nodos docker se quedaba sin memoria. El dashboard tambien esta en su propio contenedor y cada dashboard conectado tiene su cola de eventos con tope, si va lento se pierden eventos pero el coordinador no se frena |

No usamos circuit breaker porque con el heartbeat, el plazo y el maximo de 4 intentos por trabajo ya cubrimos a los nodos que fallan, y preferimos dejarlo mas sencillo. Tampoco usamos kafka, embajador ni balanceadores, no hacian falta porque la cola vive en el coordinador y los consumidores competidores ya reparten la carga.

### Otras cosas que agregamos

| Que | Por que |
|---|---|
| Prioridad en la cola (cnn primero) | si la cola fuera en orden de llegada las cnn podian quedar al final corriendo solas mientras los otros nodos no hacen nada. Mandando primero las largas baja el tiempo total |
| Checkpoints por job_id | para mlp y cnn. El nodo los manda junto con el avance y el coordinador los guarda en disco. Si el trabajo se reasigna el nuevo nodo lo recibe y sigue desde esa epoca. Como se guardan en el coordinador sirven aunque los nodos esten en otras compus |
| Procesos con forkserver | cada trabajo corre en un proceso aparte, usa su propio cpu y si hay que cancelarlo se mata sin tumbar el nodo. El forkserver ya tiene torch y sklearn cargados, asi no se pierden 2 o 3 seg por trabajo importandolos |

## Idempotencia

| Lo que pide el profe | Como lo hicimos |
|---|---|
| Identificador determinista | job_id = sha256 del modelo, la config completa, la version de datos y la semilla (los primeros 12 caracteres). Antes del hash a la config se le ponen los defaults y se ordenan las llaves, asi `{"alpha": 0.5}` y `{"tipo": "ridge", "alpha": 0.5, ...}` dan el mismo id. La version de datos es un hash de los archivos, si cambian los datos cambia el id |
| Envio repetido | si el job_id ya existe el coordinador regresa su estado (nuevo=false) y no lo vuelve a meter a la cola. Si ya termino el usuario ve terminado y puede bajar el resultado sin entrenar otra vez. Con los grids pasa igual, si un experimento repite una config del grid de referencia no se vuelve a entrenar |
| Resultado unico | se guarda el primer resultado que llega de cada job_id. Si llega otro (por ej de un nodo lento que ya habia sido reemplazado) se descarta como duplicado. Ademas cuando un trabajo se reasigna el nodo viejo recibe seguir=false en su siguiente avance y se detiene |
| Escritura atomica | el nodo escribe las metricas y el modelo en una carpeta .tmp y la renombra con os.replace. El coordinador hace lo mismo con los resultados, los checkpoints y el estado.json (archivo .tmp + fsync + rename) |
| Mismo resultado al repetir | semillas fijas en todo: sklearn (random_state), torch (manual_seed), use_deterministic_algorithms y el orden de los lotes de cada epoca de la cnn sale de semilla*1000 + epoca. Por eso retomar de un checkpoint da exactamente lo mismo que no haberse cortado. Tambien dejamos un hilo por trabajo (HILOS_POR_TRABAJO=1) porque con diferente numero de hilos las sumas cambian en los ultimos decimales |

Lo probamos: a un trabajo de cnn le matamos el nodo en la epoca 5, otro nodo lo termino desde el checkpoint y la perdida final salio igual hasta el ultimo decimal que corriendolo de corrido.

## Tolerancia a fallos

| Falla | Que pasa |
|---|---|
| Se cae un nodo a media ejecucion | dejan de llegar sus heartbeats, a los 6 seg el vigilante lo marca caido y regresa sus trabajos a la cola. Otro nodo los toma y sigue desde el ultimo checkpoint. Si el nodo regresa vuelve a mandar heartbeat y se marca vivo (o se registra otra vez) |
| Nodo lento | se vence el plazo del modelo y el trabajo se reasigna. El nodo lento recibe seguir=false y lo deja. El nodo tambien revisa el plazo por su lado, si ya se paso mata el proceso |
| Resultados duplicados | un solo resultado por job_id, el segundo se descarta |
| Error en el pipeline | el nodo lo reporta con ok=false y el trabajo regresa a la cola. Despues de 4 intentos queda fallido (se puede volver a mandar) |
| Entrenamientos largos | checkpoints por job_id, el mlp cada 5 epocas y la cnn cada epoca |
| Se cae el dashboard | no pasa nada, el coordinador solo deja de mandarle eventos. Cuando vuelve se conecta solo |
| Se cae el coordinador | cada cambio importante (trabajo nuevo, asignado, reasignado, terminado) se guarda en /estado/estado.json con escritura atomica, en un volumen de docker. Mientras no esta los nodos siguen entrenando, los heartbeats fallan y las llamadas importantes (ReportarResultado, Registrar) se reintentan con backoff. Cuando arranca lee el estado, lo terminado sigue terminado y lo pendiente sigue en la cola. A los nodos que conocia y a los trabajos que estaban corriendo les da tiempo (se reinicia el reloj). Si un nodo no regresa en 6 seg se marca caido y se reasignan sus trabajos. Si regresa pero en su heartbeat ya no trae un trabajo que el coordinador tenia como suyo, ese trabajo regresa a la cola. Lo que si se puede perder es el avance de las epocas mientras estaba caido si el nodo no alcanzo a mandar el checkpoint, pero se sigue desde el ultimo que si se guardo |

Lo que no cubrimos: sigue habiendo un solo coordinador. Si se pierde el disco donde esta el volumen estado se pierde la cola, para eso habria que tener otro coordinador con el estado replicado y eso ya no lo pide el proyecto.

## Donde estan los datos

Elegimos copia local en cada nodo, la carpeta `datos/` se monta en `/datos` como solo lectura. Es lo mas simple, no se pasan datos por la red mientras se entrena y si el coordinador se pone lento no afecta la lectura. Lo malo es que hay que copiar la carpeta una vez a cada compu antes de medir. Para que nadie entrene con otros datos sin darse cuenta, el nodo manda su `version.txt` al registrarse y si no coincide con la del coordinador se marca como no listo y no recibe trabajos. El nodo tambien revisa que cada trabajo traiga la misma version.

## Dashboard (punto extra)

Lo hicimos como un tablero de control de mision (por lo de voyagers), esta en http://localhost:8081 y se actualiza solo cada segundo sin recargar la pagina.

- contadores de trabajos en cola, corriendo, terminados, fallidos y reasignados
- **pistas**: cada nodo es una columna con su foco (verde vivo, rojo caido), hace cuanto llego su ultimo heartbeat y cuantos trabajos lleva. Adentro salen los trabajos que esta corriendo con una barra por epoca y la perdida. Si el nodo se cae la pista se pone roja y dice fuera de linea
- **en cola**: los trabajos pendientes en el orden en que llegaron (salen primero las cnn, luego mlp y al final lineal), con su color por modelo (cnn naranja, mlp azul, lineal verde) y ↺ si ya fueron reasignados
- **bitacora de vuelo**: los trabajos terminados del mas nuevo al mas viejo con su metrica, los reasignados en amarillo. Si se pasa el mouse sale el historial del trabajo
- **radio**: todos los eventos en vivo (nodo caido, reasignado, duplicado, terminado...)

Como funciona: el coordinador publica los eventos con `Eventos` (grpc server streaming). El backend del dashboard (dashboard.py) esta suscrito y cuando le llega un evento pide la foto del estado con `Instantanea` (maximo 2 veces por segundo). La pagina le pregunta cada segundo a `/api/estado`. Si el coordinador no responde el dashboard sigue arriba, se pone "SIN ENLACE" y se reconecta con backoff. Esta en su propio contenedor con limite de 0.5 cpu y 256 MB.
