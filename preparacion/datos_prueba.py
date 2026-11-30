# Genera datos FALSOS con el mismo formato que preparar_datos.py.
# Solo sirve para probar que el sistema levanta sin tener nuScenes descargado.
# NO usar para el reporte ni la bitacora.
# Uso: python datos_prueba.py --salida ../datos
import argparse
import csv
import json
import os

import numpy as np

ESCENAS = ["scene-0061", "scene-0103", "scene-0553", "scene-0655", "scene-0757",
           "scene-0796", "scene-0916", "scene-1077", "scene-1094", "scene-1100"]
CATEGORIAS = ["vehicle.car", "vehicle.truck", "human.pedestrian.adult", "movable_object.barrier",
              "movable_object.trafficcone"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--salida", default="../datos")
    p.add_argument("--objetos", type=int, default=6000)
    a = p.parse_args()
    os.makedirs(a.salida, exist_ok=True)
    r = np.random.RandomState(0)
    filas, imgs, meta = [], [], []
    for i in range(a.objetos):
        cat = CATEGORIAS[r.randint(len(CATEGORIAS))]
        grupo = "vehiculo" if cat.startswith("vehicle") else "peaton" if cat.startswith("human") else "otros"
        dist = r.uniform(2, 60)
        ancho, largo, alto = r.uniform(0.4, 3), r.uniform(0.4, 8), r.uniform(0.8, 3.5)
        lidar = max(0, int(4000 * ancho * alto / (dist ** 1.6) + r.normal(0, 5)))
        filas.append({"token": f"t{i}", "escena": ESCENAS[i % 10], "categoria": cat, "grupo": grupo,
                      "ancho": ancho, "largo": largo, "alto": alto, "distancia": dist,
                      "visibilidad": r.randint(1, 5), "num_lidar_pts": lidar,
                      "num_radar_pts": r.poisson(2), "velocidad": abs(r.normal(3, 2))})
        etiqueta = {"vehiculo": 0, "peaton": 1, "otros": 2}[grupo]
        img = r.randint(0, 80, (64, 64, 3)).astype(np.uint8)
        img[16:48, 16:48, etiqueta] += 120     # un cuadro de color segun la clase
        imgs.append(img)
        meta.append([f"t{i}", ESCENAS[i % 10], grupo, etiqueta])
    with open(os.path.join(a.salida, "objetos.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    np.save(os.path.join(a.salida, "recortes.npy"), np.stack(imgs))
    with open(os.path.join(a.salida, "recortes_meta.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["token", "escena", "grupo", "etiqueta"])
        w.writerows(meta)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "particion.json")) as f:
        part = json.load(f)
    with open(os.path.join(a.salida, "particion.json"), "w") as f:
        json.dump(part, f, indent=2)
    with open(os.path.join(a.salida, "version.txt"), "w") as f:
        f.write("PRUEBA-falsos")
    print(f"datos de prueba en {a.salida} ({a.objetos} objetos)")


if __name__ == "__main__":
    main()
