# Roundnet Vision

A computer vision tool for Spikeball coaching. Upload a match video and get a bird's-eye view of player positions in real time, powered by a YOLOv8 object detection model trained on a custom Roboflow dataset.

## Features

- Detects players and the net in Spikeball footage
- Renders a top-down court view showing player positions relative to the net
- Frame-by-frame scrubbing with play/pause controls
- Streamlit web UI — runs locally in your browser

## Project Structure

```
roundnet-vision/
├── src/
│   ├── app.py               # Streamlit coaching app
│   ├── download_dataset.py  # Download dataset from Roboflow
│   ├── train.py             # Fine-tune YOLOv8n on the dataset
│   └── upload_weights.py    # Deploy trained weights back to Roboflow
├── data/
│   └── dataset/             # Downloaded dataset (gitignored)
├── models/
│   └── weights/             # Trained model outputs (gitignored)
├── .env.example             # Environment variable template
└── requirements.txt
```

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/your-username/roundnet-vision.git
cd roundnet-vision
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment

Copy `.env.example` to `.env` and fill in your Roboflow API key:

```bash
cp .env.example .env
```

```env
ROBOFLOW_API_KEY=your_roboflow_api_key_here
```

You can find your API key at [app.roboflow.com](https://app.roboflow.com) under your account settings.

## Usage

### Run the coaching app

```bash
streamlit run src/app.py
```

Upload a `.mp4`, `.mov`, or `.avi` video file and use the controls to scrub through frames.

### Download the dataset (for training)

```bash
python src/download_dataset.py
```

Downloads the Roboflow dataset into `data/dataset/`.

### Train the model

```bash
python src/train.py
```

Fine-tunes YOLOv8n for 50 epochs. Outputs weights to `models/weights/roundnet_v2/`. Change `device="cpu"` to `device=0` in `train.py` if you have a GPU.

### Deploy weights to Roboflow

```bash
python src/upload_weights.py
```

Uploads the trained weights from `models/weights/roundnet_v2/` to your Roboflow project.

## Model

- **Architecture**: YOLOv8n (nano)
- **Classes**: `net`, `player`
- **Dataset**: [roundnet-vision on Roboflow Universe](https://universe.roboflow.com/spikeball-guy/roundnet-vision)
- **Training**: 50 epochs, 640px input, CPU-compatible
