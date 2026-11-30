# Nodo (worker). Pide trabajo al coordinador cuando tiene lugar, lo corre en un proceso aparte
# y manda avance, checkpoints y el resultado. Tambien manda heartbeat cada HB_SEG segundos.
import os
# un hilo por trabajo en numpy/BLAS (el paralelismo viene de correr varios trabajos a la vez).
# se pone antes de importar numpy y torch para que si haga efecto
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, os.environ.get("HILOS_POR_TRABAJO", "1"))
import json
import multiprocessing as mp
import queue
import shutil
import socket
import threading
import time

import grpc

import comun
import entrenamiento_pb2 as pb
import entrenamiento_pb2_grpc as pb_grpc

COORDINADOR = os.environ.get("COORDINADOR", "coordinador:50051")
DIR_DATOS = os.environ.get("DIR_DATOS", "/datos")
DIR_TRABAJO = os.environ.get("DIR_TRABAJO", "/trabajo")
# se le agrega un sufijo al azar para que dos nodos nunca tengan el mismo id
# (por ejemplo si alguien pone el mismo NODO_ID en dos computadoras, o si el nodo se reinicia)
NODO_ID = (os.environ.get("NODO_ID") or socket.gethostname()[:8]) + "-" + os.urandom(2).hex()
HB_SEG = float(os.environ.get("HB_SEG", 2))
# bulkhead: cuantos trabajos de cada tipo a la vez, y cuantos en total
CAPACIDAD = json.loads(os.environ.get("CAPACIDAD", '{"lineal": 2, "mlp": 2, "cnn": 1}'))
MAX_SLOTS = int(os.environ.get("MAX_SLOTS", 2))
HILOS_POR_TRABAJO = int(os.environ.get("HILOS_POR_TRABAJO", 1))
# para simular un nodo lento en la demo (segundos extra por epoca)
RETRASO_EPOCA = float(os.environ.get("RETRASO_EPOCA", 0))
ARCHIVO_LISTO = "/tmp/nodo_listo"
ARCHIVO_HB = "/tmp/nodo_ultimo_hb"


def proceso_trabajo(asig, cola, cancelar):
    """corre dentro de un proceso hijo. Asi el trabajo usa su propio CPU y se puede matar"""
    try:
        import torch
        torch.set_num_threads(HILOS_POR_TRABAJO)
    except ImportError:
        pass
    from pipelines import PIPELINES

    def avance(epoca, total, perdida, checkpoint):
        if RETRASO_EPOCA:
            time.sleep(RETRASO_EPOCA)
        cola.put(("avance", {"epoca": epoca, "total": total, "perdida": perdida}, checkpoint))
        return not cancelar.is_set()

    try:
        config = json.loads(asig["config_json"])
        metricas, modelo = PIPELINES[asig["modelo"]].entrenar(
            config, asig["semilla"], DIR_DATOS, avance=avance, checkpoint=asig["checkpoint"] or None)
        if metricas is None:
            cola.put(("cancelado", None, None))
            return
        # escritura atomica: se escribe en una carpeta .tmp y al final se renombra
        final = os.path.join(DIR_TRABAJO, asig["job_id"])
        tmp = final + f".tmp{os.getpid()}"
        os.makedirs(tmp, exist_ok=True)
        with open(os.path.join(tmp, "modelo.bin"), "wb") as f:
            f.write(modelo)
        with open(os.path.join(tmp, "metricas.json"), "w") as f:
            json.dump(metricas, f)
        if os.path.exists(final):
            shutil.rmtree(final)
        os.replace(tmp, final)
        cola.put(("fin", final, None))
    except Exception as ex:   # cualquier error se reporta al coordinador
        cola.put(("error", f"{type(ex).__name__}: {ex}", None))


class Nodo:
    def __init__(self):
        self.canal = grpc.insecure_channel(COORDINADOR, options=comun.OPCIONES_CANAL)
        self.stub = pb_grpc.CoordinadorStub(self.canal)
        self.lock = threading.Lock()
        self.activos = {}     # job_id -> modelo
        self.listo = False
        self.version = comun.leer_version_datos(DIR_DATOS)
        # forkserver: un proceso limpio que ya tiene torch y sklearn importados.
        # cada trabajo es un fork de ese proceso, asi no se tarda 2-3 s importando torch cada vez
        self.ctx = mp.get_context("forkserver")
        self.ctx.set_forkserver_preload(["pipelines", "pipelines.cnn", "pipelines.mlp", "pipelines.lineal"])

    # ---------- health check ----------
    def revisar_datos(self):
        faltan = [a for a in ("objetos.csv", "recortes.npy", "recortes_meta.csv", "particion.json",
                              "version.txt") if not os.path.exists(os.path.join(DIR_DATOS, a))]
        if faltan:
            print(f"Faltan datos en {DIR_DATOS}: {faltan}. El nodo no va a estar listo.", flush=True)
            return False
        os.makedirs(DIR_TRABAJO, exist_ok=True)
        return True

    def registrar(self):
        comun.con_reintento(self.stub.Registrar,
                            pb.InfoNodo(nodo_id=NODO_ID, capacidad_json=json.dumps(CAPACIDAD),
                                        version_datos=self.version),
                            timeout=5, intentos=20, nombre="Registrar")

    def latidos(self):
        while True:
            with self.lock:
                corriendo = list(self.activos)
            try:
                r = self.stub.Heartbeat(pb.Latido(nodo_id=NODO_ID, listo=self.listo, corriendo=corriendo),
                                        timeout=HB_SEG)
                if not r.conocido:
                    print("El coordinador no me conoce (se reinicio?), me registro otra vez", flush=True)
                    self.registrar()
                with open(ARCHIVO_HB, "w") as f:
                    f.write(str(time.time()))
            except grpc.RpcError as e:
                print(f"[heartbeat] no llego ({e.code().name})", flush=True)
            time.sleep(HB_SEG)

    # ---------- bulkhead ----------
    def libres(self):
        with self.lock:
            if len(self.activos) >= MAX_SLOTS:
                return []
            usados = {}
            for m in self.activos.values():
                usados[m] = usados.get(m, 0) + 1
            return [m for m in comun.MODELOS if usados.get(m, 0) < CAPACIDAD.get(m, 0)]

    # ---------- un trabajo ----------
    def supervisar(self, asig):
        """hilo que vigila el proceso del trabajo y habla con el coordinador por el"""
        jid = asig.job_id
        datos = {"job_id": jid, "modelo": asig.modelo, "config_json": asig.config_json,
                 "semilla": asig.semilla, "checkpoint": asig.checkpoint}
        cola, cancelar = self.ctx.Queue(), self.ctx.Event()
        p = self.ctx.Process(target=proceso_trabajo, args=(datos, cola, cancelar), daemon=True)
        t0 = time.time()
        p.start()
        print(f"[inicio] {jid} {asig.modelo} intento {asig.intento} plazo {asig.plazo_seg:.0f}s"
              f"{' (con checkpoint)' if asig.checkpoint else ''}", flush=True)
        try:
            while True:
                try:
                    tipo, info, cp = cola.get(timeout=1.0)
                except queue.Empty:
                    if not p.is_alive():
                        self.reportar(asig, False, error="el proceso del trabajo murio")
                        return
                    # el nodo tambien respeta el plazo: si se pasa, deja de gastar CPU
                    if time.time() - t0 > asig.plazo_seg + 10:
                        print(f"[plazo] {jid} se paso del plazo, lo detengo", flush=True)
                        p.terminate()
                        return
                    continue
                if tipo == "avance":
                    try:
                        r = comun.con_reintento(self.stub.ReportarAvance,
                                                pb.Avance(job_id=jid, nodo_id=NODO_ID, intento=asig.intento,
                                                          avance_json=json.dumps(info), checkpoint=cp or b""),
                                                timeout=10, intentos=3, nombre="ReportarAvance")
                        if not r.seguir:
                            print(f"[cancelar] el coordinador dice que {jid} ya no es mio, lo detengo",
                                  flush=True)
                            cancelar.set()
                            p.terminate()
                            return
                    except grpc.RpcError:
                        pass   # si no se pudo avisar el avance, el entrenamiento sigue igual
                elif tipo == "fin":
                    with open(os.path.join(info, "metricas.json")) as f:
                        metricas = f.read()
                    with open(os.path.join(info, "modelo.bin"), "rb") as f:
                        modelo = f.read()
                    self.reportar(asig, True, metricas=metricas, modelo=modelo)
                    print(f"[fin] {jid} en {time.time() - t0:.1f}s", flush=True)
                    return
                elif tipo == "error":
                    print(f"[error] {jid}: {info}", flush=True)
                    self.reportar(asig, False, error=info)
                    return
                elif tipo == "cancelado":
                    return
        finally:
            p.join(timeout=5)
            with self.lock:
                self.activos.pop(jid, None)

    def reportar(self, asig, ok, metricas="", modelo=b"", error=""):
        try:
            r = comun.con_reintento(self.stub.ReportarResultado,
                                    pb.ResultadoNodo(job_id=asig.job_id, nodo_id=NODO_ID, intento=asig.intento,
                                                     ok=ok, metricas_json=metricas, modelo=modelo, error=error),
                                    timeout=30, intentos=8, nombre="ReportarResultado")
            if ok and not r.ok:
                print(f"[aviso] {asig.job_id}: {r.mensaje}", flush=True)
        except grpc.RpcError as e:
            print(f"[error] no se pudo entregar {asig.job_id}: {e.code().name}", flush=True)

    # ---------- ciclo principal (consumidor competidor) ----------
    def correr(self):
        print(f"Nodo {NODO_ID} | coordinador {COORDINADOR} | capacidad {CAPACIDAD} max {MAX_SLOTS} | "
              f"datos {self.version}", flush=True)
        self.listo = self.revisar_datos()
        if self.listo:
            with open(ARCHIVO_LISTO, "w") as f:
                f.write("ok")
        self.registrar()
        threading.Thread(target=self.latidos, daemon=True).start()
        while True:
            libres = self.libres()
            if not self.listo or not libres:
                time.sleep(0.5)
                continue
            try:
                asig = self.stub.PedirTrabajo(pb.SolicitudTrabajo(nodo_id=NODO_ID, libres=libres),
                                              timeout=5)
            except grpc.RpcError as e:
                print(f"[pedir] fallo ({e.code().name}), espero", flush=True)
                time.sleep(2)
                continue
            if not asig.hay:
                continue
            if asig.version_datos != self.version:
                self.reportar(asig, False, error=f"version de datos distinta: nodo {self.version}, "
                                                 f"trabajo {asig.version_datos}")
                continue
            with self.lock:
                self.activos[asig.job_id] = asig.modelo
            threading.Thread(target=self.supervisar, args=(asig,), daemon=True).start()


if __name__ == "__main__":
    Nodo().correr()
