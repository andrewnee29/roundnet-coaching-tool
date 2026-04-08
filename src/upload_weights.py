import os
import roboflow
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

rf = roboflow.Roboflow(api_key=os.getenv("ROBOFLOW_API_KEY"))

PROJECT_ROOT = Path(__file__).parent.parent

project = rf.project("roundnet-vision")   # e.g. "roundnet-abc123"
version = project.version(5)              # whichever version number your dataset is on

version.deploy(
    model_type  = "yolov8",
    model_path  = str(PROJECT_ROOT / "models/weights/roundnet_v2/")
    # note: pass the FOLDER, not the .pt file directly
)