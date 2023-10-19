import sys

sys.path.append('/opt/project/capsules/YoloV5/src/lib/yolov5')

from capsules.YoloV5.src.lib.yolov5.models.common import DetectMultiBackend

from capsules.YoloV5.src.lib.yolov5.utils.torch_utils import select_device

weight_mask_path = '/opt/project/capsules/FaceMaskDetection/src/weights/yolov5m.pt'
device = 'cpu'
device = select_device(device)
dnn = False
half = False


def load_models():
    models = {}

    models['yolov5m.pt'] = DetectMultiBackend(weight_mask_path, device=device, dnn=dnn, fp16=half)

    return models
