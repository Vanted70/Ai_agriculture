from roboflow import Roboflow

rf = Roboflow(api_key="aXECSWNl8LkOGugUS2Pa")
project = rf.workspace("project1-dmiv2").project("weed-crop-d3rit")
version = project.version(5)
dataset = version.download("yolov8")
