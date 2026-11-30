# pipeline de regresion lineal (linea base). Es rapido, no necesita checkpoints
import io
import pickle
import time

import numpy as np
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import datos


def entrenar(config, semilla, dir_datos, avance=None, checkpoint=None):
    t0 = time.perf_counter()
    d = datos.tabla(dir_datos, config["objetivo"])
    Xtr, ytr = d["train"]

    if config["tipo"] == "ridge":
        reg = Ridge(alpha=config["alpha"], random_state=semilla)
    elif config["tipo"] == "lasso":
        reg = Lasso(alpha=config["alpha"], random_state=semilla, max_iter=20000)
    else:
        reg = LinearRegression()
    modelo = make_pipeline(StandardScaler(), reg) if config["normalizar"] else make_pipeline(reg)
    modelo.fit(Xtr, ytr)
    if avance:
        avance(1, 1, None, None)

    metricas = {}
    for split in ("train", "val", "test"):
        X, y = d[split]
        p = modelo.predict(X)
        metricas[f"rmse_{split}"] = float(np.sqrt(mean_squared_error(y, p)))
        metricas[f"r2_{split}"] = float(r2_score(y, p))
    metricas["n_train"] = int(len(ytr))
    metricas["tiempo_entrenamiento"] = round(time.perf_counter() - t0, 3)

    buf = io.BytesIO()
    pickle.dump(modelo, buf)
    return metricas, buf.getvalue()
