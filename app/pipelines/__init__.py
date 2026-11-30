# las 3 plantillas tienen la misma funcion entrenar(config, semilla, dir_datos, avance, checkpoint)
# y regresan las metricas y el modelo
# avance se llama cada epoca, si regresa False el entrenamiento se detiene
from . import cnn, lineal, mlp

PIPELINES = {"lineal": lineal, "mlp": mlp, "cnn": cnn}
