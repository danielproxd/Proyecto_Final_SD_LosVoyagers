# Ejecucion NO distribuida del conjunto de referencia (T_base).
# Corre los 34 trabajos uno tras otro en un solo contenedor, sin coordinador ni gRPC.
# Uso: python base.py --salida base_r1.json
import os
# un hilo por trabajo en numpy/BLAS (el paralelismo viene de correr varios trabajos a la vez).
# se pone antes de importar numpy y torch para que si haga efecto
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, os.environ.get("HILOS_POR_TRABAJO", "1"))
import argparse
import json
import time

import comun

DIR_DATOS = os.environ.get("DIR_DATOS", "/datos")
DIR_RESULTADOS = os.environ.get("DIR_RESULTADOS", "/resultados")
HILOS = int(os.environ.get("HILOS_POR_TRABAJO", 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--salida", default="base.json")
    a = p.parse_args()
    import torch
    torch.set_num_threads(HILOS)   # mismos hilos por trabajo que en los nodos
    from pipelines import PIPELINES

    version = comun.leer_version_datos(DIR_DATOS)
    trabajos = []
    for modelo, g in comun.GRIDS_REFERENCIA.items():
        for combo in comun.combinaciones(g["grid"]):
            cfg = dict(g["base"])
            cfg.update(combo)
            cfg = comun.normalizar_config(modelo, cfg)
            trabajos.append((modelo, cfg))
    print(f"Ejecucion base: {len(trabajos)} trabajos en secuencia, datos {version}", flush=True)

    t0 = time.time()
    salida = {"trabajos": {}}
    for i, (modelo, cfg) in enumerate(trabajos, 1):
        jid = comun.calcular_job_id(modelo, cfg, version, comun.SEMILLA_REFERENCIA)
        t1 = time.time()
        metricas, _ = PIPELINES[modelo].entrenar(cfg, comun.SEMILLA_REFERENCIA, DIR_DATOS)
        print(f"[{i}/{len(trabajos)}] {jid} {modelo} {json.dumps(cfg)} {time.time() - t1:.1f}s", flush=True)
        salida["trabajos"][jid] = {"modelo": modelo, "config": cfg, "metricas": metricas,
                                   "duracion": time.time() - t1}
    salida["t_proceso"] = time.time() - t0
    print(f"T_base (dentro del proceso): {salida['t_proceso']:.1f} s", flush=True)
    os.makedirs(DIR_RESULTADOS, exist_ok=True)
    with open(os.path.join(DIR_RESULTADOS, a.salida), "w") as f:
        json.dump(salida, f, indent=2)


if __name__ == "__main__":
    main()
