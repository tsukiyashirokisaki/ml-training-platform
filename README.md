# imgServer: a web platform for ML training data and jobs

A Flask + Vue.js platform for preparing image datasets and running containerized deep-learning training jobs. You upload labeled images in the browser. The server validates them, splits them into train and validation sets, and draws the bounding boxes so you can check the labels. Training logs stream to the page live, and finished models can be downloaded. A set of Dockerized training pipelines (YOLOv5 object detection, Keras image classification, keras-ocr text recognition) tracks experiments with MLflow.

Built July–November 2021. Alongside the code I researched how to run ML training as network services (Docker networking, Kubernetes service discovery, GPU memory allocation, NFV/O-RAN). Those notes are linked [below](#development-log).

## Features

| Feature | How it works |
|---|---|
| **Dataset upload with validation** | Accepts YOLO-format `.jpg` + `.txt` pairs. Rejects the upload if the counts differ or any file has no partner with the same name. Then uses scikit-learn to split the pairs 90/10 into `images/{train,val}` and `labels/{train,val}`, creating the folders if needed. |
| **Label preview** | `/addBox` samples images from each split. `/addBox/<path>` draws the YOLO boxes and class names on the image with OpenCV and returns a PNG. The Vue frontend loads these through Vuex and axios. |
| **Live training log** | A Socket.IO channel checks the training log once a second and sends it to the browser whenever it changes. |
| **Model download** | `/file/<name>` serves trained weights from `model/`. |
| **Embedded docs** | Markdown guides (classification, keras-ocr) are bundled into the frontend with `markdown-loader` and `html-loader`. |
| **Containerized training** | Dockerfiles for GPU training jobs that read data from a mounted volume and write MLflow runs back to it. A Kubernetes manifest shows pods talking to each other through a Service. |

## Architecture

```mermaid
flowchart LR
  subgraph Browser["Vue 2 frontend"]
    U[UploadImg] --> |POST /uploadImg| B
    V[ViewImg + Vuex] --> |GET /addBox| B
    W[WebSocket log view] <--> |Socket.IO 'log'| B
    D[Download] --> |GET /file/:name| B
  end
  B[Flask + Flask-SocketIO backend] --> FS[(upload/ images + labels)]
  B --> L[(train.log)]
  B --> M[(model/)]
  subgraph Jobs["Dockerized training jobs (GPU)"]
    Y[YOLOv5] & C[Keras classifier] & O[keras-ocr]
  end
  Jobs --> |logs / MLflow runs / weights| L & M
```

## Tech stack

- **Backend:** Python, Flask, Flask-SocketIO (gevent), OpenCV, NumPy, scikit-learn
- **Frontend:** Vue 2, Vuex, axios, vue-socket.io, markdown-loader
- **ML:** YOLOv5 (PyTorch), TensorFlow/Keras (26 ImageNet backbones), keras-ocr, MLflow
- **Infra:** Docker (bridge networks, volumes, GPU runtime), Kubernetes (Deployments, Services, Downward API)

## Quick start

### Backend

```bash
pip install -r requirements.txt
python backend.py            # serves on :5000
# On macOS, AirPlay Receiver already uses port 5000:
PORT=5050 python backend.py
```

Or with Docker:

```bash
docker build -t imgserver .
docker run -p 5000:5000 imgserver
```

Class names for the label preview come from `upload/coco128.yaml`. Edit it to match your dataset.

### Frontend

```bash
cd frontend
yarn install
yarn serve                   # http://localhost:8080, proxies API calls to :5000
```

The frontend expects the backend on port 5000: see `frontend/vue.config.js` and `frontend/src/main.js`.

### Try it

1. Select some matching pairs such as `001.jpg` + `001.txt` (YOLO format: `class cx cy w h`, normalized) and click **Upload**.
2. Reload the page to see the train and validation samples with their boxes drawn.
3. Append to `train.log` and the **Log** panel updates within a second.

## API

| Method | Route | Description |
|---|---|---|
| `POST` | `/uploadImg` | multipart `images[]`; returns `{"result": "ok" \| "error"}` |
| `GET` | `/addBox` | `{"boxList": {"train": {root, imgs}, "val": {root, imgs}}}` |
| `GET` | `/addBox/<path>` | PNG with the bounding boxes drawn |
| `GET` | `/file/<name>` | download a file from `model/` |
| Socket.IO | `log` | client sends `log` to subscribe; server sends `{data: <log text>}` |

## Repository layout

```
backend.py            Flask + Socket.IO server
utils.py              YOLO label parsing, box conversion, drawing
train.log             sample YOLOv5 training log for the live-log demo
model/yolov5s.pt      placeholder file for the download demo (not real weights)
upload/coco128.yaml   class-name map
frontend/             Vue 2 app (components: UploadImg, ViewImg, WebSocket, Download, Markdown)
supplement/
  classify.py         Keras transfer-learning classifier, any of 26 backbones, MLflow autolog
  Dockerfile          GPU image that runs classify.py on a mounted /data volume
  ocr/                keras-ocr detector + recognizer training, prediction, sample data
  track_client.py     read MLflow run status
  track_server.py     create a minimal MLflow run
  extract.py          get a peer container's IP on a Docker bridge network
  kubernetes.yaml     Deployment + Service example for pod-to-pod communication
```

### Training jobs

**Image classification** (`supplement/classify.py`). Data goes in `/data/images/` (images with ordered names) and `/data/label.txt` (one integer class per line).

```bash
docker build -t classify supplement/
docker run -itd --gpus all -v ~/data:/data classify
```

Options include `--model_name` (ResNet50, EfficientNetB0, ...), `--optimizer`, `--lr`, `--batch_size`, `--epoch` and `--val_frac`. MLflow runs must be written under `/data` (e.g. `/data/mlruns`) to persist after the container exits.

**OCR** (`supplement/ocr/`). Trains the keras-ocr detector and recognizer. Each `data/images/NNN.png` has a matching `data/labels/NNN.csv` with rows of `group_id, char, x1,y1, x2,y2, x3,y3, x4,y4` (corners clockwise from top-left). Setting `--alphabet` lets it learn digits or other scripts, but a custom alphabet can't use the pretrained recognizer. See [keras_ocr_doc.md](frontend/src/components/keras_ocr_doc.md).

## Development log

| Date (2021) | Work |
|---|---|
| Jul 11 | Studied MLflow for experiment tracking |
| Jul 18 | Upload endpoint: jpg/txt pair validation, automatic train/val split |
| Jul 19 | Found where YOLOv5 keeps its losses, metrics and hyperparameters, to log them to MLflow |
| Jul 25 | Docker bridge networks; sharing data between containers (`docker cp`, host volumes) |
| Aug 1 | Dockerfile for the backend; script to find a peer container's IP |
| Aug 7 | Backend → frontend bounding-box preview (Vuex + axios) |
| Aug 15–16 | MLflow run-status tracking; model download endpoint |
| Aug 22–23 | GPU Docker image for Keras classification training |
| Aug 30–Sep 13 | keras-ocr detector and recognizer training, data format, custom alphabets |
| Sep 14 | Live log streaming over WebSocket (Flask-SocketIO + vue-socket.io) |
| Sep 20–27 | Research: queueing training jobs and GPU memory limits (TensorFlow / PyTorch) on a shared ML server |
| Oct 3–16 | Markdown docs embedded in the Vue app; classification and OCR guides |
| Oct 24 | Kubernetes: pod-to-pod communication through Services, exposing a pod's IP via the Downward API |
| Oct 31–Nov 7 | Surveyed Hadoop, Kafka, Spark and Pig for the data pipeline |

Research notes (HackMD): [O-RAN](https://hackmd.io/D3iBY0zYRT-Vv_t9kPDvog) · [NFV basics](https://hackmd.io/rMjJ-H_LRsKwe_9RgEU2Tg) · [5G Open APIs](https://hackmd.io/MmCODkH9RaCrQN4irW5S6g) · [Kubernetes](https://hackmd.io/wfTkdA4RRBC9mlAoq5ys4g) · [Kafka](https://hackmd.io/m1PtSA3wQPGG34BPqOV5Qg) · [Spark](https://hackmd.io/VfPu2aAAQTCgAhSFsfLW3w) · [Pig](https://hackmd.io/ftPM1b3hRiyEbiR6_Q22Wg)

## Known limitations

This is a prototype, not a production service.

- No authentication, and `/addBox/<path>` opens any image path the client sends.
- The log watcher reads one fixed file (`train.log`) instead of a per-job log.
- Training jobs are started by hand with `docker run`, not from the UI.
