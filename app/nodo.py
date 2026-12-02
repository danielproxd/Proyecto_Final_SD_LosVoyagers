# nodo (worker), le pide trabajo al coordinador cuando tiene lugar y lo corre en otro proceso
# manda el avance, los checkpoints y el resultado, y un heartbeat cada 2 seg
import os
# un hilo por trabajo, el paralelismo sale de correr varios trabajos a la vez
# tiene que ir antes de importar numpy y torch si no no hace efecto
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
# le ponemos un pedazo al azar al id para que nunca haya dos nodos con el mismo
# (nos paso en las pruebas con dos nodos que tenian el mismo NODO_ID)
NODO_ID = (os.environ.get("NODO_ID") or socket.gethostname()[:8]) + "-" + os.urandom(2).hex()
HB_SEG = float(os.environ.get("HB_SEG", 2))
# bulkhead, cuantos trabajos de cada tipo puede correr a la vez y cuantos en total
CAPACIDAD = json.loads(os.environ.get("CAPACIDAD", '{"lineal": 2, "mlp": 1, "cnn": 1}'))
MAX_SLOTS = int(os.environ.get("MAX_SLOTS", 2))
HILOS_POR_TRABAJO = int(os.environ.get("HILOS_POR_TRABAJO", 1))
# para la demo del nodo lento, segundos de mas en cada epoca
RETRASO_EPOCA = float(os.environ.get("RETRASO_EPOCA", 0))
ARCHIVO_LISTO = "/tmp/nodo_listo"
ARCHIVO_HB = "/tmp/nodo_ultimo_hb"


def proceso_trabajo(asig, cola, cancelar):
    # esto corre en un proceso hijo, asi usa su propio cpu y si hay que cancelarlo se mata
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
        # escritura atomica, primero a una carpeta .tmp y al final se renombra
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
        self.datos_distintos = False   # lo dice el coordinador en cada latido
        self.version = comun.leer_version_datos(DIR_DATOS)
        # forkserver ya tiene torch y sklearn importados, cada trabajo sale de ahi
        # sin esto se tardaba como 2-3 seg en importar torch en cada trabajo
        self.ctx = mp.get_context("forkserver")
        self.ctx.set_forkserver_preload(["pipelines", "pipelines.cnn", "pipelines.mlp", "pipelines.lineal"])

    # health check
    def revisar_datos(self):
        faltan = [a for a in ("objetos.csv", "recortes.npy", "recortes_meta.csv", "particion.json",
                              "version.txt") if not os.path.exists(os.path.join(DIR_DATOS, a))]
        if faltan:
            print(f"Faltan datos en {DIR_DATOS}: {faltan}. El nodo no va a estar listo.", flush=True)
            return False
        os.makedirs(DIR_TRABAJO, exist_ok=True)
        return True

    def registrar(self):
        # se queda intentando hasta que el coordinador conteste (puede que todavia no este prendido,
        # por ej los nodos de la otra compu que se prenden antes)
        while True:
            try:
                comun.con_reintento(self.stub.Registrar,
                                    pb.InfoNodo(nodo_id=NODO_ID, capacidad_json=json.dumps(CAPACIDAD),
                                                version_datos=self.version),
                                    timeout=5, intentos=6, nombre="Registrar")
                return
            except grpc.RpcError as e:
                print(f"[registro] el coordinador no contesta ({e.code().name}), sigo intentando", flush=True)
                time.sleep(5)

    def marcar_datos(self, distintos):
        # si los datos no son los del coordinador el nodo no pide trabajo y su health check sale mal
        if distintos != self.datos_distintos:
            print("[datos] mi version no es la del coordinador, no pido trabajo" if distintos
                  else "[datos] la version ya coincide", flush=True)
            self.datos_distintos = distintos
        if self.listo and not distintos:
            with open(ARCHIVO_LISTO, "w") as f:
                f.write("ok")
        elif os.path.exists(ARCHIVO_LISTO):
            os.remove(ARCHIVO_LISTO)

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
                self.marcar_datos(r.datos_distintos)
                with open(ARCHIVO_HB, "w") as f:
                    f.write(str(time.time()))
            except grpc.RpcError as e:
                print(f"[heartbeat] no llego ({e.code().name})", flush=True)
            time.sleep(HB_SEG)

    # bulkhead
    def libres(self):
        with self.lock:
            if len(self.activos) >= MAX_SLOTS:
                return []
            usados = {}
            for m in self.activos.values():
                usados[m] = usados.get(m, 0) + 1
            return [m for m in comun.MODELOS if usados.get(m, 0) < CAPACIDAD.get(m, 0)]

    # correr un trabajo
    def supervisar(self, asig):
        # hilo que vigila el proceso del trabajo y le avisa al coordinador como va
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
                    # si ya se paso del plazo lo matamos para no gastar cpu de a gratis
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

    # ciclo principal, aqui el nodo pide trabajo (consumidores competidores)
    def correr(self):
        print(f"Nodo {NODO_ID} | coordinador {COORDINADOR} | capacidad {CAPACIDAD} max {MAX_SLOTS} | "
              f"datos {self.version}", flush=True)
        self.listo = self.revisar_datos()
        self.registrar()
        threading.Thread(target=self.latidos, daemon=True).start()
        while True:
            libres = self.libres()
            if not self.listo or self.datos_distintos or not libres:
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
                time.sleep(0.2)   # por si el coordinador contesto luego luego (todavia no estamos listos)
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
