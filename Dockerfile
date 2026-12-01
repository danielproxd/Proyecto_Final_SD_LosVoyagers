# imagen para el coordinador, el cliente y el dashboard, no ocupan torch ni sklearn
FROM python:3.11.9-slim

RUN pip install --no-cache-dir grpcio==1.66.1 grpcio-tools==1.66.1 protobuf==5.27.2

ENV PYTHONUNBUFFERED=1
WORKDIR /app
COPY app/entrenamiento.proto app/comun.py app/coordinador.py app/cliente.py app/dashboard.py app/healthcheck.py ./
COPY app/static ./static
RUN python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. entrenamiento.proto

CMD ["python", "coordinador.py"]
