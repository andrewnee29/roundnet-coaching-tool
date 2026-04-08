import os
from dotenv import load_dotenv
from roboflow import Roboflow

load_dotenv()

rf = Roboflow(api_key=os.getenv("ROBOFLOW_API_KEY"))
project = rf.workspace("spikeball-guy").project("roundnet-vision")
version = project.version(5)
dataset = version.download("yolov8")
