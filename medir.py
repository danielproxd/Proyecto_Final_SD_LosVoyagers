# script para medir la reduccion de tiempo
# se corre en la compu no en un contenedor porque tiene que prender y apagar los contenedores
# python medir.py --nodos 1 2 4 --repeticiones 3
# con 2 compus: python medir.py --nodos 1 2 4 --remotos 0 1 2 --ip 192.168.1.70
#   (--remotos dice cuantos de esos nodos van en la otra compu, el script avisa cuando prenderlos)
# python medir.py --solo-reporte   (solo vuelve a hacer el reporte)
# T_base = los 34 trabajos uno por uno en un contenedor sin el sistema
# T_distribuido = desde el docker compose up hasta que llega el ultimo resultado (cuenta el arranque)
import argparse
import json
import os
import statistics
import subprocess
import time

AQUI = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(AQUI, "resultados")
TIEMPOS = os.path.join(RES, "tiempos.json")
IGNORAR = ("tiempo_entrenamiento", "n_train")
TOLERANCIA = 1e-6      # diferencia relativa maxima permitida en las metricas


def sh(*args):
    print("$ docker compose " + " ".join(args), flush=True)
    subprocess.run(["docker", "compose", *args], cwd=AQUI, check=True)


def cargar_tiempos():
    if os.path.exists(TIEMPOS):
        with open(TIEMPOS) as f:
            return json.load(f)
    return {"base": [], "dist": {}}


def guardar_tiempos(t):
    os.makedirs(RES, exist_ok=True)
    with open(TIEMPOS, "w") as f:
        json.dump(t, f, indent=2)


def ya(lista, r):
    return any(x["rep"] == r for x in lista)


def esperar_enter(texto):
    print("\n" + "=" * 70)
    print(texto)
    print("=" * 70)
    input("cuando este listo presiona Enter aqui... ")


def medir(nodos, reps, remotos, ip):
    # si algo falla a medio camino se vuelve a correr igual y sigue donde se quedo
    t = cargar_tiempos()
    sh("build")
    for r in range(1, reps + 1):
        if ya(t["base"], r):
            print(f"repeticion {r} base ya estaba medida, me la salto", flush=True)
        else:
            print(f"\n--- repeticion {r}, base sin distribuir ---", flush=True)
            sh("down", "-v", "--remove-orphans")
            t0 = time.time()
            sh("run", "--rm", "--no-deps", "base", "python", "base.py", "--salida", f"base_r{r}.json")
            t["base"].append({"rep": r, "t": time.time() - t0})
            guardar_tiempos(t)

        for n, k in zip(nodos, remotos):
            if ya(t["dist"].get(str(n), []), r):
                print(f"repeticion {r} con {n} nodo(s) ya estaba medida, me la salto", flush=True)
                continue
            locales = n - k
            print(f"\n--- repeticion {r}, {n} nodo(s): {locales} en esta compu y {k} en la otra ---", flush=True)
            sh("down", "-v", "--remove-orphans")     # con -v se borra el estado, si no todo saldria guardado por la idempotencia
            if k:
                # los nodos de la otra compu se prenden antes y se quedan esperando a que el coordinador conteste
                esperar_enter(f"En la OTRA compu, dentro de la carpeta del proyecto, corre:\n"
                              f'  $env:IP_COORDINADOR="{ip}"; $env:NOMBRE="pc2"\n'
                              f"  docker compose -f docker-compose.remoto.yml up -d --scale nodo={k}")
            t0 = time.time()
            sh("up", "-d", "--scale", f"nodo={locales}", "coordinador", "nodo")
            sh("run", "--rm", "--no-deps", "cliente", "python", "cliente.py", "referencia",
               "--salida", f"dist_n{n}_r{r}.json")
            t["dist"].setdefault(str(n), []).append({"rep": r, "t": time.time() - t0, "remotos": k})
            guardar_tiempos(t)
            sh("down", "-v", "--remove-orphans")
            if k:
                esperar_enter("En la OTRA compu apaga los nodos con:\n"
                              "  docker compose -f docker-compose.remoto.yml down")


def resumen(valores):
    prom = statistics.mean(valores)
    desv = statistics.stdev(valores) if len(valores) > 1 else 0.0
    return prom, desv, min(valores), max(valores)


def comparar(base, dist):
    # compara las metricas de cada trabajo contra la base
    salida = {}
    for jid, b in base["trabajos"].items():
        modelo = b["modelo"]
        d = dist["trabajos"].get(jid)
        # los archivos de la base no traen estado, ahi todo esta terminado
        dif, ok = 0.0, d is not None and d.get("estado", "terminado") == "terminado"
        if ok:
            for k, vb in b["metricas"].items():
                if k in IGNORAR:
                    continue
                vd = d["metricas"].get(k)
                if isinstance(vb, list):
                    ok = ok and vb == vd
                else:
                    rel = abs(vb - vd) / max(abs(vb), 1e-12)
                    dif = max(dif, rel)
                    ok = ok and rel <= TOLERANCIA
        m = salida.setdefault(modelo, [0.0, 0, 0])
        m[0] = max(m[0], dif)
        m[1] += int(ok)
        m[2] += 1
    return salida


def fmt_met(m):
    if "exactitud_val" in m:
        return f"exactitud val {m['exactitud_val']:.4f} / test {m['exactitud_test']:.4f}"
    return f"RMSE val {m['rmse_val']:.3f}, R2 val {m['r2_val']:.4f} / RMSE test {m['rmse_test']:.3f}, R2 test {m['r2_test']:.4f}"


def mejor(trabajos, modelo):
    hechos = [(j, v) for j, v in trabajos.items() if v["modelo"] == modelo and v["metricas"]]
    if modelo == "cnn":
        return max(hechos, key=lambda x: x[1]["metricas"]["exactitud_val"])
    return min(hechos, key=lambda x: x[1]["metricas"]["rmse_val"])


def leer(nombre):
    with open(os.path.join(RES, nombre)) as f:
        return json.load(f)


def reporte():
    t = cargar_tiempos()
    if not t["base"]:
        print("no hay mediciones todavia")
        return
    L = ["# Reporte de medicion (generado por medir.py)\n",
         "Equipo Los Voyagers: Luis Diego Hernandez Lopez, Diego Azariel Angelo Fausto Hernandez, "
         "Christopher Daniel Banda Hernandez\n",
         f"Generado el {time.strftime('%Y-%m-%d %H:%M')}. Conjunto de referencia: 34 trabajos "
         "(8 lineal, 18 MLP, 8 CNN), semilla 42.\n"]
    base = leer("base_r1.json")
    L.append("Version de datos: ver `datos/version.txt`. Hardware: (llenar: procesador, nucleos, RAM de la PC donde se midio)\n")

    L.append("## Tiempos\n")
    L.append("reduccion(%) = (T_base - T_distribuido) / T_base x 100\n")
    L.append("| Configuracion | Repeticiones | Promedio (s) | Desv. estandar (s) | Min (s) | Max (s) | Reduccion (%) | Aceleracion |")
    L.append("|---|---|---|---|---|---|---|---|")
    tb = [x["t"] for x in t["base"]]
    pb, db, mnb, mxb = resumen(tb)
    L.append(f"| Base (sin distribuir) | {len(tb)} | {pb:.1f} | {db:.1f} | {mnb:.1f} | {mxb:.1f} | - | 1.00x |")
    for n in sorted(t["dist"], key=int):
        v = [x["t"] for x in t["dist"][n]]
        p, d, mn, mx = resumen(v)
        k = t["dist"][n][0].get("remotos", 0)
        donde = f" ({int(n) - k} aqui + {k} en la otra compu)" if k else ""
        L.append(f"| {n} nodo(s){donde} | {len(v)} | {p:.1f} | {d:.1f} | {mn:.1f} | {mx:.1f} | "
                 f"{(pb - p) / pb * 100:.1f} | {pb / p:.2f}x |")
    L.append("\nTiempos de cada corrida:\n")
    L.append("| Configuracion | Repeticion | Tiempo (s) |")
    L.append("|---|---|---|")
    for x in t["base"]:
        L.append(f"| base | {x['rep']} | {x['t']:.1f} |")
    for n in sorted(t["dist"], key=int):
        for x in t["dist"][n]:
            L.append(f"| {n} nodo(s) | {x['rep']} | {x['t']:.1f} |")

    # cuantos trabajos hizo cada nodo (se ve el reparto de los consumidores competidores)
    L.append("\nTrabajos que hizo cada nodo en la repeticion 1:\n")
    L.append("| Configuracion | Nodo | Trabajos | CNN | Tiempo entrenando (s) |")
    L.append("|---|---|---|---|---|")
    for n in sorted(t["dist"], key=int):
        nombre = f"dist_n{n}_r1.json"
        if not os.path.exists(os.path.join(RES, nombre)):
            continue
        por_nodo = {}
        for v in leer(nombre)["trabajos"].values():
            c = por_nodo.setdefault(v.get("nodo", "?"), [0, 0, 0.0])
            c[0] += 1
            c[1] += int(v["modelo"] == "cnn")
            c[2] += v.get("duracion", 0)
        for nodo, (tot, cnn, dur) in sorted(por_nodo.items()):
            L.append(f"| {n} nodo(s) | {nodo} | {tot} | {cnn} | {dur:.0f} |")

    L.append("\n## Metricas contra la referencia\n")
    L.append(f"Cada trabajo distribuido se compara contra el mismo job_id de la corrida base (base_r1). "
             f"Tolerancia: diferencia relativa <= {TOLERANCIA} en cada metrica (sin contar el tiempo); "
             f"la matriz de confusion debe ser identica.\n")
    L.append("| Corrida | Modelo | Trabajos que coinciden | Max. diferencia relativa |")
    L.append("|---|---|---|---|")
    for archivo in sorted(os.listdir(RES)):
        if (archivo.startswith("dist_n") or archivo.startswith("base_r")) and archivo != "base_r1.json":
            otro = leer(archivo)
            for modelo, (dif, iguales, total) in comparar(base, otro).items():
                L.append(f"| {archivo} | {modelo} | {iguales}/{total} | {dif:.2e} |")

    L.append("\n## Mejor configuracion de cada modelo (elegida por validacion)\n")
    L.append("| Modelo | job_id | Configuracion | Metricas |")
    L.append("|---|---|---|---|")
    for modelo in ("lineal", "mlp", "cnn"):
        jid, v = mejor(base["trabajos"], modelo)
        L.append(f"| {modelo} | {jid} | `{json.dumps(v['config'])}` | {fmt_met(v['metricas'])} |")
    jid, v = mejor(base["trabajos"], "cnn")
    mc = v["metricas"].get("matriz_confusion_test")
    if mc:
        L.append("\nMatriz de confusion (prueba) de la mejor CNN. Filas = real, columnas = predicho "
                 "(vehiculo, peaton, otros):\n")
        L.append("| | vehiculo | peaton | otros |")
        L.append("|---|---|---|---|")
        for nombre, fila in zip(("vehiculo", "peaton", "otros"), mc):
            L.append(f"| {nombre} | " + " | ".join(str(x) for x in fila) + " |")

    L.append("\n## Duracion por modelo en la corrida base\n")
    L.append("| Modelo | Trabajos | Promedio por trabajo (s) | Maximo (s) | Suma (s) |")
    L.append("|---|---|---|---|---|")
    for modelo in ("lineal", "mlp", "cnn"):
        d = [v["duracion"] for v in base["trabajos"].values() if v["modelo"] == modelo]
        L.append(f"| {modelo} | {len(d)} | {statistics.mean(d):.1f} | {max(d):.1f} | {sum(d):.1f} |")

    ruta = os.path.join(RES, "REPORTE_MEDICION_generado.md")
    with open(ruta, "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"\nReporte en {ruta}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--nodos", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--repeticiones", type=int, default=3)
    p.add_argument("--remotos", type=int, nargs="+", help="cuantos de los nodos van en la otra compu, uno por cada valor de --nodos")
    p.add_argument("--ip", default="IP_DE_ESTA_COMPU", help="ip de esta compu en la red (la que usan los nodos de la otra)")
    p.add_argument("--solo-reporte", action="store_true")
    p.add_argument("--de-nuevo", action="store_true", help="mueve lo que ya se midio a otra carpeta y empieza de cero")
    a = p.parse_args()
    if a.de_nuevo and os.path.exists(TIEMPOS):
        destino = os.path.join(RES, "anteriores_" + time.strftime("%Y%m%d_%H%M"))
        os.makedirs(destino)
        for f in os.listdir(RES):
            if f.endswith(".json") or f.endswith(".md"):
                os.replace(os.path.join(RES, f), os.path.join(destino, f))
        print(f"lo anterior quedo en {destino}")
    if not a.solo_reporte:
        remotos = a.remotos or [0] * len(a.nodos)
        if len(remotos) != len(a.nodos) or any(k > n for n, k in zip(a.nodos, remotos)):
            raise SystemExit("--remotos tiene que tener un valor por cada valor de --nodos y no ser mayor")
        medir(a.nodos, a.repeticiones, remotos, a.ip)
    reporte()
