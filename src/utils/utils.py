
import os
import sys
import torch

sys.path.append('/opt/project/capsules/Yolov5/src/lib/yolov5')

from sdks.novavision.src.base.download import Download
from sdks.novavision.src.base.logger import LoggerManager
from sdks.novavision.src.base.application import Application
from capsules.Yolov5.src.lib.yolov5.models.common import DetectMultiBackend
from capsules.Yolov5.src.lib.yolov5.utils.torch_utils import select_device

logger = LoggerManager()
application = Application()
vehicle_weight_url = "https://drive.google.com/file/d/165MpEtG5qAwk7h0DE4K4tzAXAUoZ8RuI/view?usp=sharing"


def download_weights(url, weight_name):
    if not os.path.exists(f"/storage/{weight_name}"):
        if Download.download_from_drive(url, f"/storage/{weight_name}") is None:
            logger.error(f"FaceMaskDetection - Model ({weight_name}) download failed!!")

    weight_path = f"/storage/{weight_name}"
    return weight_path

def load_models(config):
    models = {}
    weight = application.get_param(config=config, name="Weights")
    weight_path = download_weights(url=vehicle_weight_url, weight_name=weight)
    config_device = application.get_param(config=config, name="ConfigDevice")
    device = select_device('cuda:0' if config_device == "GPU" and torch.cuda.is_available() else 'cpu')

    if config_device == "GPU" and torch.cuda.is_available():
        if application.get_param(config=config, name="Half"):
            model = DetectMultiBackend(weight_path, device=device, fp16=True)
        else:
            model = DetectMultiBackend(weight_path, device=device, fp16=False)
    else:
        model = DetectMultiBackend(weight_path, device=device, fp16=False)

    models["model"] = model
    models["device"] = device
    return models
