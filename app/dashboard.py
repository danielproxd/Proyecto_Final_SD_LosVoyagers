# dashboard en tiempo real, corre en su propio contenedor
# un hilo se conecta al stream de eventos del coordinador (grpc streaming) y cada que llega algo
# pide la foto del estado. la pagina pregunta cada segundo a /api/estado
# si el coordinador se cae el dashboard sigue arriba y se vuelve a conectar solo
import json
import os
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import grpc

import comun
import entrenamiento_pb2 as pb
import entrenamiento_pb2_grpc as pb_grpc

COORDINADOR = os.environ.get("COORDINADOR", "coordinador:50051")
PUERTO = int(os.environ.get("PUERTO_WEB", 8080))
AQUI = os.path.dirname(os.path.abspath(__file__))

estado = {"foto": None, "eventos": [], "conectado": False}
lock = threading.Lock()


def escuchar():
    espera = 1.0
    while True:
        try:
            canal = grpc.insecure_channel(COORDINADOR, options=comun.OPCIONES_CANAL)
            stub = pb_grpc.CoordinadorStub(canal)
            ultima_foto = 0.0
            for ev in stub.Eventos(pb.Vacio()):
                espera = 1.0
                t = time.time()
                if ev.tipo not in ("ping", "hola"):
                    with lock:
                        estado["eventos"].insert(0, {"t": ev.t, "tipo": ev.tipo, "datos": json.loads(ev.json)})
                        del estado["eventos"][60:]
                # la foto se pide maximo 2 veces por segundo aunque lleguen muchos eventos
                if t - ultima_foto > 0.5:
                    foto = stub.Instantanea(pb.Vacio(), timeout=5)
                    ultima_foto = t
                    with lock:
                        estado["foto"] = json.loads(foto.json)
                        estado["conectado"] = True
        except grpc.RpcError as e:
            with lock:
                estado["conectado"] = False
            espera = min(espera * 2, 10)
            print(f"no hay conexion con el coordinador ({e.code().name}), reintento en {espera:.0f}s", flush=True)
            time.sleep(random.uniform(espera / 2, espera))


class Pagina(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def responder(self, codigo, tipo, cuerpo):
        self.send_response(codigo)
        self.send_header("Content-Type", tipo)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(cuerpo)

    def do_GET(self):
        if self.path == "/api/estado":
            with lock:
                cuerpo = json.dumps(estado).encode()
            self.responder(200, "application/json", cuerpo)
        elif self.path in ("/", "/index.html"):
            with open(os.path.join(AQUI, "static", "index.html"), "rb") as f:
                self.responder(200, "text/html; charset=utf-8", f.read())
        else:
            self.responder(404, "text/plain", b"no existe")


if __name__ == "__main__":
    threading.Thread(target=escuchar, daemon=True).start()
    print(f"dashboard en el puerto {PUERTO}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PUERTO), Pagina).serve_forever()
