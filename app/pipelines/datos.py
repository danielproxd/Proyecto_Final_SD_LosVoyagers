# carga de los datos ya preparados (objetos.csv, recortes.npy, particion.json)
import json
import os

import numpy as np
import pandas as pd

VARIABLES_NUM = ["distancia", "ancho", "largo", "alto", "visibilidad"]
GRUPOS = ["vehiculo", "peaton", "otros"]


def particion(dir_datos):
    with open(os.path.join(dir_datos, "particion.json")) as f:
        return json.load(f)


def tabla(dir_datos, objetivo):
    """Regresa X, y por cada split (train/val/test) separando por escena"""
    df = pd.read_csv(os.path.join(dir_datos, "objetos.csv"))
    df = df.dropna(subset=[objetivo] + VARIABLES_NUM)
    # categoria en one-hot. La lista de categorias sale del csv completo y ordenada,
    # asi todos los nodos arman las mismas columnas
    categorias = sorted(df["categoria"].unique())
    X_cat = np.stack([(df["categoria"] == c).to_numpy(np.float64) for c in categorias], axis=1)
    X = np.concatenate([df[VARIABLES_NUM].to_numpy(np.float64), X_cat], axis=1)
    y = df[objetivo].to_numpy(np.float64)
    part = particion(dir_datos)
    salida = {}
    for split in ("train", "val", "test"):
        m = df["escena"].isin(part[split]).to_numpy()
        salida[split] = (X[m], y[m])
    return salida


def recortes(dir_datos):
    """Regresa imagenes (N,64,64,3 uint8) y etiquetas por split"""
    imgs = np.load(os.path.join(dir_datos, "recortes.npy"), mmap_mode="r")
    meta = pd.read_csv(os.path.join(dir_datos, "recortes_meta.csv"))
    part = particion(dir_datos)
    salida = {}
    for split in ("train", "val", "test"):
        idx = np.where(meta["escena"].isin(part[split]).to_numpy())[0]
        salida[split] = (np.asarray(imgs[idx]), meta["etiqueta"].to_numpy(np.int64)[idx])
    return salida
