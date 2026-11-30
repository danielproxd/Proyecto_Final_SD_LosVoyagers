# para cargar los datos que ya preparamos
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
    # regresa X y y de train, val y test separados por escena
    df = pd.read_csv(os.path.join(dir_datos, "objetos.csv"))
    df = df.dropna(subset=[objetivo] + VARIABLES_NUM)
    # la categoria va en one hot, la lista sale del csv ordenada para que en todos los nodos sean las mismas columnas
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
    # regresa las imagenes de 64x64 y sus etiquetas por split
    imgs = np.load(os.path.join(dir_datos, "recortes.npy"), mmap_mode="r")
    meta = pd.read_csv(os.path.join(dir_datos, "recortes_meta.csv"))
    part = particion(dir_datos)
    salida = {}
    for split in ("train", "val", "test"):
        idx = np.where(meta["escena"].isin(part[split]).to_numpy())[0]
        salida[split] = (np.asarray(imgs[idx]), meta["etiqueta"].to_numpy(np.int64)[idx])
    return salida
