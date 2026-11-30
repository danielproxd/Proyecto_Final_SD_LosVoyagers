# plantillas de pipeline. Las tres tienen la misma interfaz:
#   entrenar(config, semilla, dir_datos, avance=None, checkpoint=None) -> (metricas, modelo_bytes)
# avance(epoca, total, perdida, checkpoint_bytes) regresa False si hay que detenerse
from . import cnn, lineal, mlp

PIPELINES = {"lineal": lineal, "mlp": mlp, "cnn": cnn}
