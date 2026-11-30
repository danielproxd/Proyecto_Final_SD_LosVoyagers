# Preparacion de datos (se corre UNA sola vez, antes de medir).
# Lee nuScenes con su biblioteca y genera en la carpeta de salida:
#   objetos.csv        una fila por objeto anotado
#   recortes.npy       recorte de cada objeto en la camara, 64x64x3 (uint8)
#   recortes_meta.csv  escena, grupo y etiqueta de cada recorte
#   particion.json     que escenas van a train / val / test
#   version.txt        hash de los archivos (sirve para el job_id)
#
# Uso: python preparar_datos.py --nuscenes /nuscenes --version v1.0-mini --salida /datos
import argparse
import csv
import hashlib
import os
import shutil

import numpy as np
from PIL import Image
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.geometry_utils import BoxVisibility, view_points

CAMARAS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]
TAM = 64
MIN_PIXELES = 16    # recortes mas chicos que esto casi no tienen informacion
GRUPOS = {"vehiculo": 0, "peaton": 1, "otros": 2}


def grupo_de(categoria):
    # agrupacion de categorias para la CNN (la puede cambiar el profe)
    if categoria.startswith("vehicle."):
        return "vehiculo"
    if categoria.startswith("human.pedestrian."):
        return "peaton"
    return "otros"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nuscenes", required=True, help="carpeta donde esta nuScenes (con v1.0-mini adentro)")
    p.add_argument("--version", default="v1.0-mini")
    p.add_argument("--salida", default="../datos")
    p.add_argument("--particion", default=os.path.join(os.path.dirname(__file__), "particion.json"))
    a = p.parse_args()
    os.makedirs(a.salida, exist_ok=True)

    nusc = NuScenes(version=a.version, dataroot=a.nuscenes, verbose=True)
    filas = []
    recortes = {}      # ann_token -> (area, imagen)

    for escena in nusc.scene:
        nombre = escena["name"]
        token = escena["first_sample_token"]
        print(f"Escena {nombre}...", flush=True)
        while token:
            muestra = nusc.get("sample", token)
            # posicion del vehiculo (ego) en este momento, para sacar la distancia
            sd_lidar = nusc.get("sample_data", muestra["data"]["LIDAR_TOP"])
            ego = nusc.get("ego_pose", sd_lidar["ego_pose_token"])
            ego_xy = np.array(ego["translation"][:2])

            for ann_token in muestra["anns"]:
                ann = nusc.get("sample_annotation", ann_token)
                ancho, largo, alto = ann["size"]
                vel = nusc.box_velocity(ann_token)
                velocidad = float(np.hypot(vel[0], vel[1])) if not np.isnan(vel[0]) else ""
                filas.append({
                    "token": ann_token, "escena": nombre, "categoria": ann["category_name"],
                    "grupo": grupo_de(ann["category_name"]), "ancho": ancho, "largo": largo, "alto": alto,
                    "distancia": float(np.linalg.norm(np.array(ann["translation"][:2]) - ego_xy)),
                    "visibilidad": int(ann["visibility_token"] or 0),
                    "num_lidar_pts": ann["num_lidar_pts"], "num_radar_pts": ann["num_radar_pts"],
                    "velocidad": velocidad})

            # recortes: el objeto puede salir en varias camaras, me quedo con el recorte mas grande
            for cam in CAMARAS:
                ruta_img, cajas, K = nusc.get_sample_data(muestra["data"][cam], box_vis_level=BoxVisibility.ANY)
                if not cajas:
                    continue
                img = Image.open(ruta_img).convert("RGB")
                W, H = img.size
                for caja in cajas:
                    esquinas = view_points(caja.corners(), K, normalize=True)[:2]
                    x0, y0 = max(0, esquinas[0].min()), max(0, esquinas[1].min())
                    x1, y1 = min(W, esquinas[0].max()), min(H, esquinas[1].max())
                    if x1 - x0 < MIN_PIXELES or y1 - y0 < MIN_PIXELES:
                        continue
                    area = (x1 - x0) * (y1 - y0)
                    if caja.token in recortes and recortes[caja.token][0] >= area:
                        continue
                    rec = img.crop((int(x0), int(y0), int(x1), int(y1))).resize((TAM, TAM), Image.BILINEAR)
                    recortes[caja.token] = (area, np.asarray(rec, dtype=np.uint8))
            token = muestra["next"]

    # objetos.csv
    campos = list(filas[0].keys())
    with open(os.path.join(a.salida, "objetos.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(filas)

    # recortes en el mismo orden que objetos.csv para que sea reproducible
    por_token = {f["token"]: f for f in filas}
    tokens = [f["token"] for f in filas if f["token"] in recortes]
    imgs = np.stack([recortes[t][1] for t in tokens]) if tokens else np.zeros((0, TAM, TAM, 3), np.uint8)
    np.save(os.path.join(a.salida, "recortes.npy"), imgs)
    with open(os.path.join(a.salida, "recortes_meta.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["token", "escena", "grupo", "etiqueta"])
        for t in tokens:
            g = por_token[t]["grupo"]
            w.writerow([t, por_token[t]["escena"], g, GRUPOS[g]])

    shutil.copy(a.particion, os.path.join(a.salida, "particion.json"))

    # version de los datos = hash del contenido. Si alguien cambia los datos cambian los job_id
    h = hashlib.sha256()
    for archivo in ("objetos.csv", "recortes.npy", "recortes_meta.csv", "particion.json"):
        with open(os.path.join(a.salida, archivo), "rb") as f:
            for bloque in iter(lambda: f.read(1 << 20), b""):
                h.update(bloque)
    version = f"{a.version.replace('v1.0-', '')}-{h.hexdigest()[:10]}"
    with open(os.path.join(a.salida, "version.txt"), "w") as f:
        f.write(version)

    conteo = {g: 0 for g in GRUPOS}
    for t in tokens:
        conteo[por_token[t]["grupo"]] += 1
    print(f"\nListo: {len(filas)} objetos, {len(tokens)} recortes {conteo}")
    print(f"version de datos: {version}")


if __name__ == "__main__":
    main()
