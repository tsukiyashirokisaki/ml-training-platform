FROM python:3.10-slim
WORKDIR /app
# build tools: gevent has no prebuilt wheel on some platforms (e.g. arm64)
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ make \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend.py utils.py train.log ./
COPY upload/coco128.yaml upload/
COPY model/ model/
EXPOSE 5000
CMD ["python", "backend.py"]
