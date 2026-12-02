# health check que usa docker, python healthcheck.py coordinador o nodo
import os
import sys
import time


def coordinador():
    import grpc
    import entrenamiento_pb2 as pb
    import entrenamiento_pb2_grpc as pb_grpc
    canal = grpc.insecure_channel(f"localhost:{os.environ.get('PUERTO', 50051)}")
    pb_grpc.CoordinadorStub(canal).Ping(pb.Vacio(), timeout=2)


def nodo():
    # el nodo esta bien si tiene sus datos y su ultimo heartbeat llego hace poco
    if not os.path.exists("/tmp/nodo_listo"):
        raise SystemExit("sin datos o con otra version de datos")
    with open("/tmp/nodo_ultimo_hb") as f:
        if time.time() - float(f.read()) > 15:
            raise SystemExit("sin heartbeat reciente")


try:
    {"coordinador": coordinador, "nodo": nodo}[sys.argv[1]]()
except Exception as e:
    print("no sano:", e)
    sys.exit(1)
