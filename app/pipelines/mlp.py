# pipeline del MLP con scikit-learn. Se entrena epoca por epoca con partial_fit
# para poder reportar el avance y guardar checkpoints
import io
import pickle
import time

import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from . import datos

CHECKPOINT_CADA = 5   # epocas


def entrenar(config, semilla, dir_datos, avance=None, checkpoint=None):
    t0 = time.perf_counter()
    d = datos.tabla(dir_datos, config["objetivo"])
    Xtr, ytr = d["train"]

    if checkpoint:
        estado = pickle.loads(checkpoint)
        modelo, sx, sy, inicio, perdidas = (estado["modelo"], estado["sx"], estado["sy"],
                                            estado["epoca"], estado["perdidas"])
        print(f"   retomando MLP desde la epoca {inicio}", flush=True)
    else:
        sx = StandardScaler() if config["normalizar"] else None
        if sx:
            sx.fit(Xtr)
        sy = StandardScaler().fit(ytr.reshape(-1, 1))   # la y siempre se escala por dentro
        modelo = MLPRegressor(hidden_layer_sizes=tuple(config["capas"]),
                              learning_rate_init=config["lr"], batch_size=config["lote"],
                              random_state=semilla, solver="adam", shuffle=True)
        inicio, perdidas = 0, []

    def tx(X):
        return sx.transform(X) if sx else X

    Xs = tx(Xtr)
    ys = sy.transform(ytr.reshape(-1, 1)).ravel()
    total = config["epocas"]
    for ep in range(inicio, total):
        modelo.partial_fit(Xs, ys)
        perdidas.append(float(modelo.loss_))
        cp = None
        if (ep + 1) % CHECKPOINT_CADA == 0 and ep + 1 < total:
            cp = pickle.dumps({"modelo": modelo, "sx": sx, "sy": sy, "epoca": ep + 1,
                               "perdidas": perdidas})
        if avance and avance(ep + 1, total, perdidas[-1], cp) is False:
            return None, None

    metricas = {}
    for split in ("train", "val", "test"):
        X, y = d[split]
        p = sy.inverse_transform(modelo.predict(tx(X)).reshape(-1, 1)).ravel()
        metricas[f"rmse_{split}"] = float(np.sqrt(mean_squared_error(y, p)))
        metricas[f"r2_{split}"] = float(r2_score(y, p))
    metricas["perdida_final"] = perdidas[-1]
    metricas["n_train"] = int(len(ytr))
    metricas["tiempo_entrenamiento"] = round(time.perf_counter() - t0, 3)

    buf = io.BytesIO()
    pickle.dump({"modelo": modelo, "sx": sx, "sy": sy}, buf)
    return metricas, buf.getvalue()
