# health check para docker. Uso: python healthcheck.py coordinador|nodo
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
    # listo = tiene sus datos, y el ultimo heartbeat que si llego fue hace poco
    if not os.path.exists("/tmp/nodo_listo"):
        raise SystemExit("sin datos")
    with open("/tmp/nodo_ultimo_hb") as f:
        if time.time() - float(f.read()) > 15:
            raise SystemExit("sin heartbeat reciente")


try:
    {"coordinador": coordinador, "nodo": nodo}[sys.argv[1]]()
except Exception as e:
    print("no sano:", e)
    sys.exit(1)
