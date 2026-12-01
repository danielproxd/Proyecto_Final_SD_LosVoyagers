# CNN con pytorch (solo cpu), clasifica el recorte en vehiculo, peaton u otros
import io
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import datos

N_CLASES = 3


class RedCNN(nn.Module):
    def __init__(self, filtros, capas):
        super().__init__()
        bloques, entrada = [], 3
        for i in range(capas):
            salida = filtros * (2 ** i)
            bloques += [nn.Conv2d(entrada, salida, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
            entrada = salida
        self.conv = nn.Sequential(*bloques)
        self.pool = nn.AdaptiveAvgPool2d(2)
        self.fc = nn.Linear(entrada * 4, N_CLASES)

    def forward(self, x):
        return self.fc(torch.flatten(self.pool(self.conv(x)), 1))


def _preparar(imgs):
    # las imagenes se quedan en uint8 (1 byte por pixel), si las pasamos todas a float de una vez
    # cada cnn ocupaba como 700 MB y con 4 nodos docker se quedaba sin memoria
    return torch.from_numpy(np.ascontiguousarray(imgs)).permute(0, 3, 1, 2)


def _a_float(x, tam):
    # se pasa a float y se cambia de tamaño solo el lote que se va a usar
    x = x.float() / 255.0
    if tam != x.shape[-1]:
        x = F.interpolate(x, size=(tam, tam), mode="area")
    return x


def _evaluar(red, x, y, tam, lote=256):
    red.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(x), lote):
            preds.append(red(_a_float(x[i:i + lote], tam)).argmax(1))
    p = torch.cat(preds).numpy() if preds else np.array([], dtype=np.int64)
    exactitud = float((p == y).mean()) if len(y) else 0.0
    matriz = np.zeros((N_CLASES, N_CLASES), dtype=int)
    for real, pred in zip(y, p):
        matriz[real, pred] += 1
    return exactitud, matriz.tolist()


def entrenar(config, semilla, dir_datos, avance=None, checkpoint=None):
    t0 = time.perf_counter()
    torch.manual_seed(semilla)
    torch.use_deterministic_algorithms(True)
    d = datos.recortes(dir_datos)
    tam = config["tam_img"]
    xtr = _preparar(d["train"][0])
    ytr = torch.from_numpy(d["train"][1])

    red = RedCNN(config["filtros"], config["capas"])
    opt = torch.optim.Adam(red.parameters(), lr=config["lr"])
    inicio, perdidas = 0, []
    if checkpoint:
        cp = torch.load(io.BytesIO(checkpoint), weights_only=False)
        red.load_state_dict(cp["red"])
        opt.load_state_dict(cp["opt"])
        inicio, perdidas = cp["epoca"], cp["perdidas"]
        print(f"   retomando CNN desde la epoca {inicio}", flush=True)

    total, lote = config["epocas"], config["lote"]
    for ep in range(inicio, total):
        red.train()
        # el orden de los lotes depende de la semilla y la epoca
        # asi si se retoma de un checkpoint sale igual que si nunca se hubiera cortado
        orden = np.random.RandomState(semilla * 1000 + ep).permutation(len(xtr))
        suma, n = 0.0, 0
        for i in range(0, len(orden), lote):
            idx = torch.from_numpy(orden[i:i + lote])
            opt.zero_grad()
            perdida = F.cross_entropy(red(_a_float(xtr[idx], tam)), ytr[idx])
            perdida.backward()
            opt.step()
            suma += perdida.item() * len(idx)
            n += len(idx)
        perdidas.append(suma / max(n, 1))
        cp = None
        if ep + 1 < total:
            buf = io.BytesIO()
            torch.save({"red": red.state_dict(), "opt": opt.state_dict(), "epoca": ep + 1,
                        "perdidas": perdidas}, buf)
            cp = buf.getvalue()
        if avance and avance(ep + 1, total, perdidas[-1], cp) is False:
            return None, None

    metricas = {}
    for split in ("train", "val", "test"):
        x = xtr if split == "train" else _preparar(d[split][0])
        exactitud, matriz = _evaluar(red, x, d[split][1], tam)
        metricas[f"exactitud_{split}"] = exactitud
        if split == "test":
            metricas["matriz_confusion_test"] = matriz
    metricas["perdida_final"] = perdidas[-1]
    metricas["n_train"] = int(len(ytr))
    metricas["tiempo_entrenamiento"] = round(time.perf_counter() - t0, 3)

    buf = io.BytesIO()
    torch.save(red.state_dict(), buf)
    return metricas, buf.getvalue()
