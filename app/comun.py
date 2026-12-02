# funciones que usan el coordinador, los nodos y el cliente
import hashlib
import itertools
import json
import os
import random
import time

import grpc

MODELOS = ("lineal", "mlp", "cnn")

# defaults de cada modelo, si el usuario no manda algo se usa esto
# asi mandar {} o mandar todo con los defaults da el mismo job_id
DEFAULTS = {
    "lineal": {"tipo": "ridge", "alpha": 1.0, "normalizar": True, "objetivo": "num_lidar_pts"},
    "mlp": {"capas": [64, 32], "lr": 0.001, "epocas": 30, "lote": 64,
            "normalizar": True, "objetivo": "num_lidar_pts"},
    "cnn": {"filtros": 16, "capas": 2, "lr": 0.001, "epocas": 40, "tam_img": 64, "lote": 64},
}

OBJETIVOS = ("num_lidar_pts", "num_radar_pts", "velocidad")

# conjunto de referencia que pide el profe, 8 + 18 + 8 = 34 trabajos
GRIDS_REFERENCIA = {
    "lineal": {"grid": {"tipo": ["ridge", "lasso"], "alpha": [0.01, 0.1, 1, 10]},
               "base": {}},
    "mlp": {"grid": {"capas": [[32], [64, 32], [128, 64]], "lr": [0.001, 0.005, 0.01],
                     "epocas": [30, 60]},
            "base": {}},
    "cnn": {"grid": {"filtros": [8, 16], "lr": [0.001, 0.003], "tam_img": [32, 64]},
            "base": {"epocas": 40}},   # con 40 epocas las cnn mas chicas (8 filtros, 32x32) duran como un minuto
}
SEMILLA_REFERENCIA = 42


class ErrorConfig(Exception):
    pass


def normalizar_config(modelo, config):
    # revisa que el modelo y la config esten bien y regresa la config ya con los defaults
    if modelo not in MODELOS:
        raise ErrorConfig(f"modelo '{modelo}' no soportado, solo: {', '.join(MODELOS)}")
    if not isinstance(config, dict):
        raise ErrorConfig("la config debe ser un objeto JSON")
    base = DEFAULTS[modelo]
    sobran = set(config) - set(base)
    if sobran:
        raise ErrorConfig(f"campos que no existen para {modelo}: {sorted(sobran)}")
    c = dict(base)
    c.update(config)

    # revisiones para no mandarle cosas raras a los nodos
    if modelo == "lineal":
        if c["tipo"] not in ("ridge", "lasso", "ols"):
            raise ErrorConfig("tipo debe ser ridge, lasso u ols")
        c["alpha"] = float(c["alpha"])
        if c["alpha"] < 0:
            raise ErrorConfig("alpha no puede ser negativo")
    if modelo == "mlp":
        c["capas"] = [int(x) for x in c["capas"]]
        if not c["capas"] or min(c["capas"]) <= 0:
            raise ErrorConfig("capas debe ser una lista de enteros positivos")
        c["lr"] = float(c["lr"])
        c["epocas"] = int(c["epocas"])
        c["lote"] = int(c["lote"])
    if modelo == "cnn":
        c["filtros"] = int(c["filtros"])
        c["capas"] = int(c["capas"])
        c["lr"] = float(c["lr"])
        c["epocas"] = int(c["epocas"])
        c["tam_img"] = int(c["tam_img"])
        c["lote"] = int(c["lote"])
        if c["tam_img"] not in (16, 32, 64):
            raise ErrorConfig("tam_img debe ser 16, 32 o 64")
        if not 1 <= c["capas"] <= 4:
            raise ErrorConfig("capas de la cnn debe estar entre 1 y 4")
    if modelo in ("lineal", "mlp") and c["objetivo"] not in OBJETIVOS:
        raise ErrorConfig(f"objetivo debe ser uno de {OBJETIVOS}")
    if modelo in ("mlp", "cnn") and (c["epocas"] <= 0 or c["lr"] <= 0):
        raise ErrorConfig("epocas y lr deben ser mayores a 0")
    return c


def _hash(obj):
    texto = json.dumps(obj, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(texto.encode()).hexdigest()[:12]


def calcular_job_id(modelo, config, version_datos, semilla):
    # el job_id sale de un hash, mismo modelo, config, datos y semilla = mismo id
    return _hash({"modelo": modelo, "config": config, "datos": version_datos, "semilla": semilla})


def calcular_grid_id(modelo, grid, base, version_datos, semilla):
    return "g" + _hash({"modelo": modelo, "grid": grid, "base": base,
                        "datos": version_datos, "semilla": semilla})[:11]


def combinaciones(grid):
    # saca todas las combinaciones del grid ej {'a':[1,2],'b':[3]} -> [{'a':1,'b':3},{'a':2,'b':3}]
    if not grid:
        return [{}]
    claves = sorted(grid)
    for k in claves:
        if not isinstance(grid[k], list) or not grid[k]:
            raise ErrorConfig(f"en el grid, '{k}' debe ser una lista con valores")
    return [dict(zip(claves, valores)) for valores in itertools.product(*(grid[k] for k in claves))]


def leer_version_datos(dir_datos):
    ruta = os.path.join(dir_datos, "version.txt")
    try:
        with open(ruta) as f:
            return f.read().strip()
    except OSError:
        return "sin-datos"


# retry con backoff
# solo se reintenta si el error es pasajero, un INVALID_ARGUMENT va a fallar igual entonces ese no
REINTENTABLES = {grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED,
                 grpc.StatusCode.RESOURCE_EXHAUSTED}


def con_reintento(fn, *args, intentos=6, base=0.5, maximo=8.0, nombre="llamada", **kwargs):
    # si falla espera 0.5, 1, 2, 4 seg... con un poco de azar (jitter) y lo vuelve a intentar
    for n in range(intentos):
        try:
            return fn(*args, **kwargs)
        except grpc.RpcError as e:
            if e.code() not in REINTENTABLES or n == intentos - 1:
                raise
            espera = min(maximo, base * (2 ** n))
            espera = random.uniform(espera / 2, espera)   # jitter, para que no reintenten todos al mismo tiempo
            print(f"[reintento] {nombre} fallo ({e.code().name}), intento {n + 1}/{intentos}, "
                  f"espero {espera:.1f}s", flush=True)
            time.sleep(espera)


OPCIONES_CANAL = [("grpc.max_send_message_length", 64 * 1024 * 1024),
                  ("grpc.max_receive_message_length", 64 * 1024 * 1024)]
