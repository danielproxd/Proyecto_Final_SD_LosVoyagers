# Cliente de linea de comandos (el "usuario" del sistema)
#   python cliente.py enviar --modelo cnn -p filtros=16 -p epocas=8      (o --config '{"filtros":16}')
#   python cliente.py grid --modelo lineal -g tipo=[ridge,lasso] -g alpha=[0.1,1]
#   python cliente.py estado [--grid ID]
#   python cliente.py resultado JOB_ID [--guardar]
#   python cliente.py mejor GRID_ID
#   python cliente.py referencia --salida dist_n2_r1.json     (los 34 trabajos)
#   python cliente.py repetido                                (demo de idempotencia)
#   python cliente.py experimentos                            (bitacora)
#   python cliente.py invalido                                (manda un modelo que no existe)
import argparse
import json
import os
import sys
import time

import grpc

import comun
import entrenamiento_pb2 as pb
import entrenamiento_pb2_grpc as pb_grpc

COORDINADOR = os.environ.get("COORDINADOR", "coordinador:50051")
DIR_RESULTADOS = os.environ.get("DIR_RESULTADOS", "/resultados")
RUTA_EXPERIMENTOS = os.environ.get("EXPERIMENTOS", "/experimentos/experimentos.json")


def conectar():
    canal = grpc.insecure_channel(COORDINADOR, options=comun.OPCIONES_CANAL)
    grpc.channel_ready_future(canal).result(timeout=60)
    return pb_grpc.CoordinadorStub(canal)


def llamar(fn, req, timeout=10):
    """todas las llamadas llevan plazo y reintento con backoff"""
    return comun.con_reintento(fn, req, timeout=timeout, intentos=8, nombre=type(req).__name__)


def resumen_metricas(m):
    if not m:
        return ""
    if "exactitud_val" in m:
        return f"exact_val={m['exactitud_val']:.4f} exact_test={m['exactitud_test']:.4f}"
    return f"rmse_val={m['rmse_val']:.3f} r2_val={m['r2_val']:.4f} rmse_test={m['rmse_test']:.3f}"


def imprimir_estados(trabajos):
    print(f"{'job_id':<13}{'modelo':<8}{'estado':<11}{'nodo':<16}{'reasig':<7}{'avance':<10}metricas")
    for t in trabajos:
        av = json.loads(t.avance_json or "{}")
        av_txt = f"{av.get('epoca', '')}/{av.get('total', '')}" if av else ""
        print(f"{t.job_id:<13}{t.modelo:<8}{t.estado:<11}{t.nodo:<16}{t.reasignaciones:<7}{av_txt:<10}"
              f"{resumen_metricas(json.loads(t.metricas_json or '{}'))}")


def esperar(stub, job_ids, cada=2.0, mostrar=True):
    """espera a que todos los trabajos terminen (o fallen)"""
    ultimo = ""
    while True:
        r = llamar(stub.ConsultarEstado, pb.Consulta(job_ids=job_ids), timeout=15)
        cuenta = {}
        for t in r.trabajos:
            cuenta[t.estado] = cuenta.get(t.estado, 0) + 1
        txt = ", ".join(f"{k}: {v}" for k, v in sorted(cuenta.items()))
        if mostrar and txt != ultimo:
            print(f"[{time.strftime('%H:%M:%S')}] {txt}", flush=True)
            ultimo = txt
        if cuenta.get("terminado", 0) + cuenta.get("fallido", 0) == len(job_ids):
            return list(r.trabajos)
        time.sleep(cada)


def guardar_json(nombre, datos):
    os.makedirs(DIR_RESULTADOS, exist_ok=True)
    ruta = os.path.join(DIR_RESULTADOS, nombre)
    with open(ruta + ".tmp", "w") as f:
        json.dump(datos, f, indent=2)
    os.replace(ruta + ".tmp", ruta)
    print(f"Guardado en {ruta}")


def valor(v):
    """convierte el texto de -p/-g a un valor. Acepta JSON (16, 0.1, true, [64,32]) y tambien
    listas sin comillas como [ridge,lasso], porque en PowerShell las comillas se pierden"""
    v = v.strip()
    try:
        return json.loads(v)
    except ValueError:
        pass
    if v.startswith("[") and v.endswith("]"):
        return [valor(x) for x in v[1:-1].split(",") if x.strip()]
    return v


def juntar(texto_json, pares):
    """junta --config '{...}' con los -p clave=valor"""
    d = json.loads(texto_json or "{}")
    for par in pares or []:
        if "=" not in par:
            raise SystemExit(f"'{par}' debe ser clave=valor")
        k, v = par.split("=", 1)
        d[k.strip()] = valor(v)
    return json.dumps(d)


# ---------------- comandos ----------------
def cmd_enviar(stub, a):
    config = juntar(a.config, a.p)
    r = llamar(stub.EnviarTrabajo, pb.PeticionTrabajo(modelo=a.modelo, config_json=config, semilla=a.semilla))
    print(f"job_id={r.job_id} estado={r.estado} nuevo={r.nuevo}")
    if a.esperar:
        imprimir_estados(esperar(stub, [r.job_id]))


def cmd_grid(stub, a):
    r = llamar(stub.EnviarGrid, pb.PeticionGrid(modelo=a.modelo, grid_json=juntar(a.grid, a.g),
                                               base_json=juntar(a.base, a.p), semilla=a.semilla))
    print(f"grid_id={r.grid_id}: {len(r.job_ids)} trabajos ({r.nuevos} nuevos)")
    if a.esperar:
        imprimir_estados(esperar(stub, list(r.job_ids)))
        m = llamar(stub.MejorDelGrid, pb.IdGrid(grid_id=r.grid_id))
        print(f"\nMejor combinacion: {m.job_id} {m.config_json}\n   {resumen_metricas(json.loads(m.metricas_json))}")


def cmd_estado(stub, a):
    r = llamar(stub.ConsultarEstado, pb.Consulta(grid_id=a.grid or "", job_ids=a.jobs or []))
    imprimir_estados(r.trabajos)


def cmd_resultado(stub, a):
    r = llamar(stub.ObtenerResultado, pb.IdTrabajo(job_id=a.job_id), timeout=30)
    print(f"job_id={r.job_id} modelo={r.modelo_tipo} estado={r.estado} nodo={r.nodo}")
    print(f"config: {r.config_json}")
    print(json.dumps(json.loads(r.metricas_json), indent=2))
    if a.guardar and r.modelo:
        ruta = os.path.join(DIR_RESULTADOS, "modelos", f"{r.job_id}_{r.modelo_tipo}.bin")
        os.makedirs(os.path.dirname(ruta), exist_ok=True)
        with open(ruta, "wb") as f:
            f.write(r.modelo)
        print(f"modelo guardado en {ruta} ({len(r.modelo)} bytes)")


def cmd_mejor(stub, a):
    m = llamar(stub.MejorDelGrid, pb.IdGrid(grid_id=a.grid_id))
    print(f"Mejor: {m.job_id} {m.config_json}\n   {resumen_metricas(json.loads(m.metricas_json))}")


def mandar_referencia(stub):
    grids = {}
    for modelo, g in comun.GRIDS_REFERENCIA.items():
        r = llamar(stub.EnviarGrid, pb.PeticionGrid(modelo=modelo, grid_json=json.dumps(g["grid"]),
                                                   base_json=json.dumps(g["base"]),
                                                   semilla=comun.SEMILLA_REFERENCIA))
        grids[modelo] = r
        print(f"{modelo}: grid {r.grid_id}, {len(r.job_ids)} trabajos ({r.nuevos} nuevos)", flush=True)
    return grids


def cmd_referencia(stub, a):
    t0 = time.time()
    grids = mandar_referencia(stub)
    ids = [j for r in grids.values() for j in r.job_ids]
    print(f"Total: {len(ids)} trabajos\n")
    trabajos = esperar(stub, ids)
    t_total = time.time() - t0
    imprimir_estados(trabajos)
    salida = {"t_cliente": t_total, "trabajos": {}, "mejores": {}, "grids": {}}
    for t in trabajos:
        salida["trabajos"][t.job_id] = {"modelo": t.modelo, "config": json.loads(t.config_json),
                                        "estado": t.estado, "metricas": json.loads(t.metricas_json or "{}"),
                                        "reasignaciones": t.reasignaciones, "duracion": t.duracion}
    print()
    for modelo, r in grids.items():
        salida["grids"][modelo] = r.grid_id
        try:
            m = llamar(stub.MejorDelGrid, pb.IdGrid(grid_id=r.grid_id))
            salida["mejores"][modelo] = {"job_id": m.job_id, "config": json.loads(m.config_json),
                                         "metricas": json.loads(m.metricas_json), "nodo": m.nodo}
            print(f"Mejor {modelo}: {m.job_id} {m.config_json}\n   {resumen_metricas(json.loads(m.metricas_json))}")
        except grpc.RpcError as e:
            print(f"Mejor {modelo}: {e.details()}")
    print(f"\nTiempo desde el envio hasta el ultimo resultado: {t_total:.1f} s")
    if a.salida:
        guardar_json(a.salida, salida)


def cmd_repetido(stub, a):
    """manda el mismo trabajo dos veces: debe dar el mismo job_id y un solo resultado"""
    config = json.dumps({"tipo": "ridge", "alpha": 0.5})
    print("Envio 1:")
    r1 = llamar(stub.EnviarTrabajo, pb.PeticionTrabajo(modelo="lineal", config_json=config, semilla=7))
    print(f"   job_id={r1.job_id} estado={r1.estado} nuevo={r1.nuevo}")
    print("Envio 2 (igualito):")
    r2 = llamar(stub.EnviarTrabajo, pb.PeticionTrabajo(modelo="lineal", config_json=config, semilla=7))
    print(f"   job_id={r2.job_id} estado={r2.estado} nuevo={r2.nuevo}")
    print("Envio 3 (misma config pero con los defaults escritos y en otro orden):")
    config3 = json.dumps({"objetivo": "num_lidar_pts", "normalizar": True, "alpha": 0.5, "tipo": "ridge"})
    r3 = llamar(stub.EnviarTrabajo, pb.PeticionTrabajo(modelo="lineal", config_json=config3, semilla=7))
    print(f"   job_id={r3.job_id} estado={r3.estado} nuevo={r3.nuevo}")
    esperar(stub, [r1.job_id], mostrar=False)
    todos = llamar(stub.ConsultarEstado, pb.Consulta())
    iguales = [t for t in todos.trabajos if t.job_id == r1.job_id]
    print(f"\nTrabajos con ese job_id en el coordinador: {len(iguales)}")
    imprimir_estados(iguales)


def cmd_invalido(stub, a):
    try:
        llamar(stub.EnviarTrabajo, pb.PeticionTrabajo(modelo="xgboost", config_json="{}", semilla=1))
    except grpc.RpcError as e:
        print(f"Rechazado: {e.code().name} - {e.details()}")


def cmd_experimentos(stub, a):
    with open(RUTA_EXPERIMENTOS) as f:
        exps = json.load(f)
    lineas = ["# Bitacora de experimentos (generada por el sistema)\n",
              f"Generada el {time.strftime('%Y-%m-%d %H:%M')}. Todos los trabajos se mandaron por el "
              f"coordinador con `cliente.py experimentos`.\n"]

    # conjunto de referencia (si ya se corrio, regresa los resultados guardados por idempotencia)
    grids = mandar_referencia(stub)
    ids = [j for r in grids.values() for j in r.job_ids]
    esperar(stub, ids)
    lineas.append("## REF - Conjunto de referencia\n")
    lineas.append("| Modelo | grid_id | Trabajos | Mejor job_id | Config | Metricas val | Metricas test | Nodo |")
    lineas.append("|---|---|---|---|---|---|---|---|")
    for modelo, r in grids.items():
        m = llamar(stub.MejorDelGrid, pb.IdGrid(grid_id=r.grid_id))
        met = json.loads(m.metricas_json)
        val, test = metricas_val_test(met)
        lineas.append(f"| {modelo} | {r.grid_id} | {len(r.job_ids)} | {m.job_id} | `{m.config_json}` | "
                      f"{val} | {test} | {m.nodo} |")
    lineas.append("")

    for e in exps:
        print(f"\n== {e['id']}: {e['titulo']}", flush=True)
        enviados = []
        for t in e["trabajos"]:
            r = llamar(stub.EnviarTrabajo, pb.PeticionTrabajo(modelo=t["modelo"], config_json=json.dumps(t["config"]),
                                                             semilla=t.get("semilla", comun.SEMILLA_REFERENCIA)))
            enviados.append((t, r))
            print(f"   {t['nombre']}: {r.job_id} ({'nuevo' if r.nuevo else 'ya existia'})", flush=True)
        esperar(stub, [r.job_id for _, r in enviados])
        lineas.append(f"## {e['id']} - {e['titulo']}\n")
        lineas.append(f"- **ID:** {e['id']}, job_id: " + ", ".join(f"`{r.job_id}`" for _, r in enviados))
        lineas.append(f"- **Hipotesis:** {e['hipotesis']}")
        lineas.append(f"- **Modelo y datos:** {e['datos']}")
        lineas.append("- **Configuracion:**")
        for t, r in enviados:
            lineas.append(f"  - {t['nombre']} ({t['modelo']}): `{json.dumps(t['config'])}`, semilla "
                          f"{t.get('semilla', comun.SEMILLA_REFERENCIA)}")
        lineas.append("- **Resultados:**\n")
        lineas.append("| Variante | job_id | Validacion | Prueba | Tiempo (s) | Nodo |")
        lineas.append("|---|---|---|---|---|---|")
        for t, r in enviados:
            res = llamar(stub.ObtenerResultado, pb.IdTrabajo(job_id=r.job_id), timeout=30)
            met = json.loads(res.metricas_json)
            val, test = metricas_val_test(met)
            lineas.append(f"| {t['nombre']} | {r.job_id} | {val} | {test} | "
                          f"{met.get('tiempo_entrenamiento', '')} | {res.nodo} |")
        lineas.append("\n- **Conclusion:** (escribir aqui si se cumplio la hipotesis y que aprendimos)\n")

    os.makedirs(DIR_RESULTADOS, exist_ok=True)
    ruta = os.path.join(DIR_RESULTADOS, "BITACORA_generada.md")
    with open(ruta, "w") as f:
        f.write("\n".join(lineas))
    print(f"\nBitacora guardada en {ruta}")


def metricas_val_test(m):
    if "exactitud_val" in m:
        return f"exactitud {m['exactitud_val']:.4f}", f"exactitud {m['exactitud_test']:.4f}"
    return (f"RMSE {m['rmse_val']:.3f}, R2 {m['r2_val']:.4f}", f"RMSE {m['rmse_test']:.3f}, R2 {m['r2_test']:.4f}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("enviar")
    s.add_argument("--modelo", required=True)
    s.add_argument("--config", default="{}")
    s.add_argument("-p", action="append", help="clave=valor, ej. -p filtros=16 -p capas=[64,32]")
    s.add_argument("--semilla", type=int, default=comun.SEMILLA_REFERENCIA)
    s.add_argument("--esperar", action="store_true")
    s = sub.add_parser("grid")
    s.add_argument("--modelo", required=True)
    s.add_argument("--grid", default="{}")
    s.add_argument("-g", action="append", help="clave=lista, ej. -g alpha=[0.1,1] -g tipo=[ridge,lasso]")
    s.add_argument("--base", default="{}")
    s.add_argument("-p", action="append", help="valor fijo para todas las combinaciones")
    s.add_argument("--semilla", type=int, default=comun.SEMILLA_REFERENCIA)
    s.add_argument("--esperar", action="store_true")
    s = sub.add_parser("estado")
    s.add_argument("--grid")
    s.add_argument("--jobs", nargs="*")
    s = sub.add_parser("resultado")
    s.add_argument("job_id")
    s.add_argument("--guardar", action="store_true")
    s = sub.add_parser("mejor")
    s.add_argument("grid_id")
    s = sub.add_parser("referencia")
    s.add_argument("--salida", default="")
    sub.add_parser("repetido")
    sub.add_parser("invalido")
    sub.add_parser("experimentos")
    a = p.parse_args()

    stub = conectar()
    try:
        globals()["cmd_" + a.cmd](stub, a)
    except grpc.RpcError as e:
        print(f"Error: {e.code().name} - {e.details()}")
        sys.exit(1)


if __name__ == "__main__":
    main()
