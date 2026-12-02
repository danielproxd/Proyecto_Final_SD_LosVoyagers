# coordinador con la cola de trabajos
# recibe las peticiones del cliente (un trabajo o un grid) y las vuelve trabajos con su job_id
# los nodos le piden trabajo cuando tienen lugar, el no se los manda
# vigila los heartbeats y los plazos y si un nodo se cae o se tarda reasigna sus trabajos
# todo lo importante lo guarda en disco por si se cae
import json
import os
import queue
import threading
import time
from concurrent import futures

import grpc

import comun
import entrenamiento_pb2 as pb
import entrenamiento_pb2_grpc as pb_grpc

PUERTO = int(os.environ.get("PUERTO", 50051))
DIR_ESTADO = os.environ.get("DIR_ESTADO", "/estado")
DIR_DATOS = os.environ.get("DIR_DATOS", "/datos")

HB_SEG = float(os.environ.get("HB_SEG", 2))           # cada cuanto manda latido un nodo
HB_FALTAS = int(os.environ.get("HB_FALTAS", 3))       # latidos perdidos para darlo por caido
MAX_INTENTOS = int(os.environ.get("MAX_INTENTOS", 4))
# plazo maximo de cada trabajo segun el modelo, en segundos
PLAZOS = {"lineal": float(os.environ.get("PLAZO_LINEAL", 120)),
          "mlp": float(os.environ.get("PLAZO_MLP", 900)),
          "cnn": float(os.environ.get("PLAZO_CNN", 3600))}
# primero salen las cnn, luego mlp y al final lineal, para que no quede una cnn sola al final
PRIORIDAD = {"cnn": 0, "mlp": 1, "lineal": 2}
TERMINALES = ("terminado", "fallido")


def ahora():
    return time.time()


def escribir_atomico(ruta, datos):
    # escribe en un .tmp y luego lo renombra, asi nunca queda un archivo a medias
    tmp = ruta + ".tmp"
    modo = "wb" if isinstance(datos, bytes) else "w"
    with open(tmp, modo) as f:
        f.write(datos)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, ruta)


class Estado:
    def __init__(self):
        self.lock = threading.RLock()
        self.hay_trabajo = threading.Condition(self.lock)
        self.trabajos = {}     # job_id -> dict
        self.grids = {}        # grid_id -> dict
        self.nodos = {}        # nodo_id -> dict
        self.orden = 0
        self.suscriptores = []   # colas de los que estan viendo el dashboard
        self.version_datos = comun.leer_version_datos(DIR_DATOS)
        os.makedirs(os.path.join(DIR_ESTADO, "resultados"), exist_ok=True)
        os.makedirs(os.path.join(DIR_ESTADO, "checkpoints"), exist_ok=True)
        self.cargar()

    # guardar y cargar el estado
    def ruta_estado(self):
        return os.path.join(DIR_ESTADO, "estado.json")

    def guardar(self):
        with self.lock:
            datos = {"trabajos": self.trabajos, "grids": self.grids, "orden": self.orden,
                     "nodos": {k: {c: v for c, v in n.items() if c != "corriendo"}
                               for k, n in self.nodos.items()}}
            escribir_atomico(self.ruta_estado(), json.dumps(datos))

    def cargar(self):
        if not os.path.exists(self.ruta_estado()):
            print("Sin estado previo, empiezo de cero", flush=True)
            return
        with open(self.ruta_estado()) as f:
            datos = json.load(f)
        self.trabajos, self.grids, self.orden = datos["trabajos"], datos["grids"], datos["orden"]
        t = ahora()
        # a los nodos que ya conocia les damos tiempo para que vuelvan a mandar latido
        for nid, n in datos.get("nodos", {}).items():
            n.update(ultimo_hb=t, vivo=True, listo=False, corriendo=set())   # listo hasta su primer latido
            self.nodos[nid] = n
        for j in self.trabajos.values():
            if j["estado"] == "corriendo":
                j["asignado_en"] = t      # se reinicia el plazo
                if j["nodo"] in self.nodos:
                    self.nodos[j["nodo"]]["corriendo"].add(j["job_id"])
        cuenta = {}
        for j in self.trabajos.values():
            cuenta[j["estado"]] = cuenta.get(j["estado"], 0) + 1
        print(f"Estado recuperado de disco: {cuenta}", flush=True)

    # trabajos
    # eventos para el dashboard
    def publicar(self, tipo, **datos):
        ev = pb.Evento(tipo=tipo, json=json.dumps(datos), t=ahora())
        for q in list(self.suscriptores):
            try:
                q.put_nowait(ev)
            except queue.Full:
                pass   # si el dashboard va lento se pierden eventos pero el coordinador no se frena

    def foto(self):
        # todo el estado en un json para el dashboard
        with self.lock:
            t = ahora()
            conteo = {e: 0 for e in ("pendiente", "corriendo", "terminado", "fallido")}
            trabajos = []
            for j in sorted(self.trabajos.values(), key=lambda x: x["orden"]):
                conteo[j["estado"]] += 1
                m = j.get("metricas") or {}
                trabajos.append({"job_id": j["job_id"], "modelo": j["modelo"], "estado": j["estado"],
                                 "nodo": j["nodo"] or j.get("nodo_final", ""), "config": j["config"],
                                 "avance": j["avance"], "reasignaciones": j["reasignaciones"],
                                 "intentos": j["intentos"], "fin": j["fin"],
                                 "metricas": {k: v for k, v in m.items() if not isinstance(v, list)},
                                 "historial": j["historial"][-5:]})
            nodos = [{"nodo_id": nid, "vivo": n["vivo"], "listo": n["listo"], "hace": round(t - n["ultimo_hb"], 1),
                      "corriendo": sorted(n["corriendo"]), "terminados": n["terminados"]}
                     for nid, n in sorted(self.nodos.items())]
            return {"t": t, "version_datos": self.version_datos, "conteo": conteo,
                    "reasignados": sum(1 for j in self.trabajos.values() if j["reasignaciones"]),
                    "nodos": nodos, "trabajos": trabajos}

    def agregar_trabajo(self, modelo, config, semilla):
        # si el job_id ya existe no se crea otro, se regresa el que ya estaba
        config = comun.normalizar_config(modelo, config)
        job_id = comun.calcular_job_id(modelo, config, self.version_datos, semilla)
        with self.lock:
            if job_id in self.trabajos:
                j = self.trabajos[job_id]
                if j["estado"] == "fallido":   # un fallido si se puede volver a intentar
                    j.update(estado="pendiente", intentos=0)
                    j["historial"].append(f"{time.strftime('%H:%M:%S')} reenviado por el usuario")
                    self.hay_trabajo.notify_all()
                    return job_id, False
                self.publicar("repetido", job_id=job_id, estado=j["estado"])
                return job_id, False
            self.orden += 1
            self.trabajos[job_id] = {
                "job_id": job_id, "modelo": modelo, "config": config, "semilla": semilla,
                "version_datos": self.version_datos, "estado": "pendiente", "nodo": "",
                "intentos": 0, "reasignaciones": 0, "orden": self.orden, "creado": ahora(),
                "asignado_en": None, "inicio": None, "fin": None, "avance": {}, "metricas": None,
                "tiene_checkpoint": False, "historial": [f"{time.strftime('%H:%M:%S')} creado"]}
            self.publicar("nuevo", job_id=job_id, modelo=modelo)
            self.hay_trabajo.notify_all()
            return job_id, True

    def regresar_a_cola(self, j, motivo):
        # regresa el trabajo a pendiente, o lo marca fallido si ya no le quedan intentos
        nodo = self.nodos.get(j["nodo"])
        if nodo:
            nodo["corriendo"].discard(j["job_id"])
        j["reasignaciones"] += 1
        j["historial"].append(f"{time.strftime('%H:%M:%S')} {motivo} (nodo {j['nodo']})")
        if j["intentos"] >= MAX_INTENTOS:
            j["estado"] = "fallido"
            print(f"[fallido] {j['job_id']} ya no tiene intentos: {motivo}", flush=True)
            self.publicar("fallido", job_id=j["job_id"], motivo=motivo)
        else:
            j["estado"] = "pendiente"
            print(f"[reasignar] {j['job_id']} ({j['modelo']}) regresa a la cola: {motivo}", flush=True)
            self.publicar("reasignado", job_id=j["job_id"], nodo=j["nodo"], motivo=motivo)
            self.hay_trabajo.notify_all()
        j["nodo"] = ""


def nuevo_nodo(capacidad, version_datos):
    return {"vivo": True, "listo": False, "ultimo_hb": ahora(), "corriendo": set(),
            "terminados": 0, "capacidad": capacidad, "version_datos": version_datos}


class Servicio(pb_grpc.CoordinadorServicer):
    def __init__(self, est):
        self.e = est

    # funciones para el cliente
    def EnviarTrabajo(self, req, ctx):
        try:
            config = json.loads(req.config_json or "{}")
            job_id, nuevo = self.e.agregar_trabajo(req.modelo, config, req.semilla)
        except (comun.ErrorConfig, json.JSONDecodeError, ValueError, TypeError) as ex:
            ctx.abort(grpc.StatusCode.INVALID_ARGUMENT, str(ex))
        self.e.guardar()
        estado = self.e.trabajos[job_id]["estado"]
        print(f"[envio] {req.modelo} -> {job_id} ({'nuevo' if nuevo else 'ya existia: ' + estado})",
              flush=True)
        return pb.RespuestaEnvio(job_id=job_id, estado=estado, nuevo=nuevo)

    def EnviarGrid(self, req, ctx):
        try:
            grid = json.loads(req.grid_json or "{}")
            base = json.loads(req.base_json or "{}")
            if req.modelo not in comun.MODELOS:
                raise comun.ErrorConfig(f"modelo '{req.modelo}' no soportado")
            combos = comun.combinaciones(grid)
            configs = []
            for c in combos:
                cfg = dict(base)
                cfg.update(c)
                configs.append(comun.normalizar_config(req.modelo, cfg))   # valida todo antes de encolar
        except (comun.ErrorConfig, json.JSONDecodeError, ValueError, TypeError) as ex:
            ctx.abort(grpc.StatusCode.INVALID_ARGUMENT, str(ex))
        grid_id = comun.calcular_grid_id(req.modelo, grid, base, self.e.version_datos, req.semilla)
        ids, nuevos = [], 0
        for cfg in configs:
            jid, nuevo = self.e.agregar_trabajo(req.modelo, cfg, req.semilla)
            ids.append(jid)
            nuevos += int(nuevo)
        with self.e.lock:
            self.e.grids[grid_id] = {"modelo": req.modelo, "grid": grid, "base": base, "job_ids": ids}
        self.e.guardar()
        print(f"[grid] {req.modelo} {grid_id}: {len(ids)} combinaciones, {nuevos} nuevas", flush=True)
        return pb.RespuestaGrid(grid_id=grid_id, job_ids=ids, nuevos=nuevos)

    def _estado_msg(self, j):
        dur = 0.0
        if j["inicio"]:
            dur = (j["fin"] or ahora()) - j["inicio"]
        return pb.EstadoTrabajo(job_id=j["job_id"], modelo=j["modelo"],
                                config_json=json.dumps(j["config"]), estado=j["estado"],
                                nodo=j["nodo"] or j.get("nodo_final", ""), intentos=j["intentos"],
                                reasignaciones=j["reasignaciones"], avance_json=json.dumps(j["avance"]),
                                metricas_json=json.dumps(j["metricas"] or {}), duracion=dur)

    def ConsultarEstado(self, req, ctx):
        with self.e.lock:
            ids = list(req.job_ids)
            if req.grid_id:
                if req.grid_id not in self.e.grids:
                    ctx.abort(grpc.StatusCode.NOT_FOUND, f"no existe el grid {req.grid_id}")
                ids += self.e.grids[req.grid_id]["job_ids"]
            if not ids:
                ids = [j["job_id"] for j in sorted(self.e.trabajos.values(), key=lambda x: x["orden"])]
            faltan = [i for i in ids if i not in self.e.trabajos]
            if faltan:
                ctx.abort(grpc.StatusCode.NOT_FOUND, f"no existen: {faltan}")
            return pb.ListaEstados(trabajos=[self._estado_msg(self.e.trabajos[i]) for i in ids])

    def _resultado(self, job_id, ctx):
        j = self.e.trabajos.get(job_id)
        if not j:
            ctx.abort(grpc.StatusCode.NOT_FOUND, f"no existe el trabajo {job_id}")
        modelo = b""
        ruta = os.path.join(DIR_ESTADO, "resultados", job_id, "modelo.bin")
        if j["estado"] == "terminado" and os.path.exists(ruta):
            with open(ruta, "rb") as f:
                modelo = f.read()
        return pb.Resultado(job_id=job_id, estado=j["estado"], metricas_json=json.dumps(j["metricas"] or {}),
                            modelo=modelo, nodo=j.get("nodo_final", ""), config_json=json.dumps(j["config"]),
                            modelo_tipo=j["modelo"])

    def ObtenerResultado(self, req, ctx):
        return self._resultado(req.job_id, ctx)

    def MejorDelGrid(self, req, ctx):
        with self.e.lock:
            g = self.e.grids.get(req.grid_id)
            if not g:
                ctx.abort(grpc.StatusCode.NOT_FOUND, f"no existe el grid {req.grid_id}")
            hechos = [self.e.trabajos[i] for i in g["job_ids"] if self.e.trabajos[i]["estado"] == "terminado"]
        if not hechos:
            ctx.abort(grpc.StatusCode.FAILED_PRECONDITION, "ningun trabajo del grid ha terminado")
        # la mejor se elige con validacion no con prueba
        if g["modelo"] == "cnn":
            mejor = max(hechos, key=lambda j: j["metricas"]["exactitud_val"])
        else:
            mejor = min(hechos, key=lambda j: j["metricas"]["rmse_val"])
        return self._resultado(mejor["job_id"], ctx)

    # funciones para los nodos
    def Registrar(self, req, ctx):
        with self.e.lock:
            cap = json.loads(req.capacidad_json or "{}")
            if req.nodo_id in self.e.nodos:
                n = self.e.nodos[req.nodo_id]
                n.update(vivo=True, ultimo_hb=ahora(), capacidad=cap, version_datos=req.version_datos)
            else:
                self.e.nodos[req.nodo_id] = nuevo_nodo(cap, req.version_datos)
            if req.version_datos != self.e.version_datos:
                print(f"[aviso] nodo {req.nodo_id} tiene datos {req.version_datos} y el coordinador "
                      f"{self.e.version_datos}, no se le va a dar trabajo", flush=True)
        print(f"[registro] nodo {req.nodo_id} capacidad {cap}", flush=True)
        self.e.publicar("nodo_registrado", nodo=req.nodo_id)
        return pb.Ack(ok=True, mensaje=self.e.version_datos)

    def Heartbeat(self, req, ctx):
        with self.e.lock:
            n = self.e.nodos.get(req.nodo_id)
            if not n:
                return pb.RespuestaLatido(conocido=False)   # que se registre otra vez
            if not n["vivo"]:
                print(f"[heartbeat] nodo {req.nodo_id} volvio", flush=True)
                self.e.publicar("nodo_vivo", nodo=req.nodo_id)
            # un nodo con otra version de datos no esta listo, si no rechazaria los trabajos hasta dejarlos fallidos
            distintos = n.get("version_datos", self.e.version_datos) != self.e.version_datos
            n.update(vivo=True, listo=req.listo and not distintos, ultimo_hb=ahora())
            # si segun nosotros el nodo tiene un trabajo pero el nodo ya no lo reporta, lo regresamos a la cola
            # esto pasa por ej cuando se reinicia el coordinador
            reportados = set(req.corriendo)
            for jid in list(n["corriendo"]):
                j = self.e.trabajos.get(jid)
                if j and j["estado"] == "corriendo" and jid not in reportados \
                        and ahora() - j["asignado_en"] > 3 * HB_SEG:
                    self.e.regresar_a_cola(j, "el nodo ya no lo tiene")
        return pb.RespuestaLatido(conocido=True, datos_distintos=distintos)

    def PedirTrabajo(self, req, ctx):
        libres = set(req.libres)
        limite = ahora() + 2.0     # long polling: espera hasta 2 s a que haya algo
        with self.e.hay_trabajo:
            while True:
                n = self.e.nodos.get(req.nodo_id)
                if not n or not n["vivo"] or not n["listo"]:
                    return pb.Asignacion(hay=False)
                candidatos = [j for j in self.e.trabajos.values()
                              if j["estado"] == "pendiente" and j["modelo"] in libres]
                if candidatos:
                    break
                restante = limite - ahora()
                if restante <= 0 or not ctx.is_active():
                    return pb.Asignacion(hay=False)
                self.e.hay_trabajo.wait(restante)

            j = min(candidatos, key=lambda x: (PRIORIDAD[x["modelo"]], x["orden"]))
            j["estado"] = "corriendo"
            j["nodo"] = req.nodo_id
            j["intentos"] += 1
            j["asignado_en"] = ahora()
            j["inicio"] = j["inicio"] or ahora()
            j["historial"].append(f"{time.strftime('%H:%M:%S')} asignado a {req.nodo_id} "
                                  f"(intento {j['intentos']})")
            n["corriendo"].add(j["job_id"])
            checkpoint = b""
            ruta_cp = os.path.join(DIR_ESTADO, "checkpoints", j["job_id"] + ".bin")
            if j["tiene_checkpoint"] and os.path.exists(ruta_cp):
                with open(ruta_cp, "rb") as f:
                    checkpoint = f.read()
            asig = pb.Asignacion(hay=True, job_id=j["job_id"], modelo=j["modelo"],
                                 config_json=json.dumps(j["config"]), semilla=j["semilla"],
                                 intento=j["intentos"], checkpoint=checkpoint,
                                 plazo_seg=PLAZOS[j["modelo"]], version_datos=j["version_datos"])
        self.e.guardar()
        extra = f", retoma checkpoint epoca {j['avance'].get('epoca')}" if checkpoint else ""
        print(f"[asignar] {j['job_id']} ({j['modelo']}) -> {req.nodo_id} intento {j['intentos']}{extra}",
              flush=True)
        self.e.publicar("asignado", job_id=j["job_id"], nodo=req.nodo_id, intento=j["intentos"])
        return asig

    def ReportarAvance(self, req, ctx):
        with self.e.lock:
            j = self.e.trabajos.get(req.job_id)
            # solo cuenta el avance si viene del nodo que tiene el trabajo ahorita
            if not j or j["estado"] != "corriendo" or j["nodo"] != req.nodo_id or j["intentos"] != req.intento:
                return pb.RespuestaAvance(seguir=False)
            j["avance"] = json.loads(req.avance_json or "{}")
            if req.checkpoint:
                ruta = os.path.join(DIR_ESTADO, "checkpoints", req.job_id + ".bin")
                escribir_atomico(ruta, req.checkpoint)
                j["tiene_checkpoint"] = True
                self.e.guardar()   # si no, al caerse el coordinador se olvida que ya habia checkpoint
        self.e.publicar("avance", job_id=req.job_id, nodo=req.nodo_id, **j["avance"])
        return pb.RespuestaAvance(seguir=True)

    def ReportarResultado(self, req, ctx):
        with self.e.lock:
            j = self.e.trabajos.get(req.job_id)
            n = self.e.nodos.get(req.nodo_id)
            if n:
                n["corriendo"].discard(req.job_id)
            if not j:
                return pb.Ack(ok=False, mensaje="trabajo desconocido")
            # idempotencia, solo un resultado por job_id, si llega otro se descarta
            if j["estado"] == "terminado":
                print(f"[duplicado] resultado de {req.job_id} desde {req.nodo_id} descartado, "
                      f"ya estaba terminado", flush=True)
                self.e.publicar("duplicado", job_id=req.job_id, nodo=req.nodo_id)
                return pb.Ack(ok=False, mensaje="duplicado, ya habia resultado")
            actual = j["estado"] == "corriendo" and j["nodo"] == req.nodo_id and j["intentos"] == req.intento
            if not req.ok:
                if actual:
                    self.e.regresar_a_cola(j, f"error en el nodo: {req.error[:120]}")
                    self.e.guardar()
                return pb.Ack(ok=True, mensaje="error registrado")
            # aunque venga de un nodo que ya habia sido reemplazado el resultado sirve (con la semilla fija sale igual)
            # se queda el primero que llega
            dir_res = os.path.join(DIR_ESTADO, "resultados", req.job_id)
            os.makedirs(dir_res, exist_ok=True)
            escribir_atomico(os.path.join(dir_res, "modelo.bin"), req.modelo)
            escribir_atomico(os.path.join(dir_res, "metricas.json"), req.metricas_json)
            otro = j["nodo"]
            if otro and otro != req.nodo_id and otro in self.e.nodos:
                self.e.nodos[otro]["corriendo"].discard(req.job_id)
            j.update(estado="terminado", metricas=json.loads(req.metricas_json), fin=ahora(),
                     nodo_final=req.nodo_id, nodo="")
            j["historial"].append(f"{time.strftime('%H:%M:%S')} terminado en {req.nodo_id}")
            if n:
                n["terminados"] += 1
        self.e.guardar()
        print(f"[terminado] {req.job_id} ({j['modelo']}) en {req.nodo_id}", flush=True)
        self.e.publicar("terminado", job_id=req.job_id, nodo=req.nodo_id)
        return pb.Ack(ok=True, mensaje="guardado")

    # dashboard
    def Instantanea(self, req, ctx):
        return pb.Foto(json=json.dumps(self.e.foto()))

    def Eventos(self, req, ctx):
        # streaming, cada dashboard que se conecta tiene su propia cola de eventos
        q = queue.Queue(maxsize=500)
        self.e.suscriptores.append(q)
        try:
            yield pb.Evento(tipo="hola", json="{}", t=ahora())
            while ctx.is_active():
                try:
                    yield q.get(timeout=1.0)
                except queue.Empty:
                    yield pb.Evento(tipo="ping", json="{}", t=ahora())
        finally:
            self.e.suscriptores.remove(q)

    # health check
    def Ping(self, req, ctx):
        return pb.Ack(ok=True, mensaje="vivo")


def vigilante(est):
    # hilo que cada segundo revisa los heartbeats y los plazos
    while True:
        time.sleep(1.0)
        cambio = False
        with est.lock:
            t = ahora()
            for nid, n in est.nodos.items():
                if n["vivo"] and t - n["ultimo_hb"] > HB_SEG * HB_FALTAS:
                    n["vivo"] = False
                    n["listo"] = False
                    print(f"[caido] nodo {nid}: {HB_FALTAS} latidos sin llegar", flush=True)
                    est.publicar("nodo_caido", nodo=nid)
                    for jid in list(n["corriendo"]):
                        j = est.trabajos.get(jid)
                        if j and j["estado"] == "corriendo" and j["nodo"] == nid:
                            est.regresar_a_cola(j, "nodo caido")
                    n["corriendo"] = set()
                    cambio = True
            for j in est.trabajos.values():
                if j["estado"] == "corriendo" and t - j["asignado_en"] > PLAZOS[j["modelo"]]:
                    est.regresar_a_cola(j, f"timeout de {PLAZOS[j['modelo']]:.0f}s")
                    cambio = True
        if cambio:
            est.guardar()


def main():
    est = Estado()
    print(f"Version de datos: {est.version_datos}", flush=True)
    threading.Thread(target=vigilante, args=(est,), daemon=True).start()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=32), options=comun.OPCIONES_CANAL)
    pb_grpc.add_CoordinadorServicer_to_server(Servicio(est), server)
    server.add_insecure_port(f"0.0.0.0:{PUERTO}")
    server.start()
    print(f"Coordinador escuchando en el puerto {PUERTO} | plazos {PLAZOS} | "
          f"heartbeat {HB_SEG}s x {HB_FALTAS}", flush=True)
    server.wait_for_termination()


if __name__ == "__main__":
    main()
