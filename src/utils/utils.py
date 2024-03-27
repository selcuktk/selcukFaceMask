import sys
import os
import torch

sys.path.append('/opt/project/capsules/Yolov5/src/lib/yolov5')

from capsules.Yolov5.src.lib.yolov5.models.common import DetectMultiBackend

from capsules.Yolov5.src.lib.yolov5.utils.torch_utils import select_device
from sdks.novavision.src.base.app import App
from sdks.novavision.src.base.downloads import Downloads

weight_mask_path = '/storage/FaceMaskWeights-yolov5m.pt'
drive_mask_path = "https://drive.google.com/file/d/165MpEtG5qAwk7h0DE4K4tzAXAUoZ8RuI/view?usp=sharing"
output_directory_mask = '/storage/'


def load_models():
    models = {}
    mode = App.get_app_mode()

    if mode == 'runtime':
        model = {}
        app_param_task = App.get_app_param("FaceMaskDetection", "ConfigExecutor")

        for i in app_param_task:
            key = str(list(i.keys())[0])
            weights = i[key]['configs']['configWeights']['value']['value']
            config_device = i[key]['configs']['configDevice']['value']['value']
            device = select_device('cuda:0' if torch.cuda.is_available() else 'cpu')

            if weights == "FaceMaskWeights-yolov5m.pt":
                if not os.path.exists(weight_mask_path):
                    if Downloads.download_from_drive(drive_mask_path, output_directory_mask) is not None:
                        print(f"{'FaceMaskWeights-yolov5m.pt'} model download failed")

                weight_path = f"/storage/{weights}"

            if config_device == "GPU" and device.type == 'cuda:0':
                half = i[key]['configs']['configDevice']['value']['configHalf']['value']['value']
                if half:
                    model[weights] = DetectMultiBackend(weight_path, device=device, fp16=True)
                    models['ModelGPUHalf'] = model
                else:
                    model[weights] = DetectMultiBackend(weight_path, device=device, fp16=False)
                    models['ModelGPU'] = model
            else:
                model[weights] = DetectMultiBackend(weight_path, device=select_device('cpu'), fp16=False)
                models['ModelCPU'] = model

    elif mode == 'api':
        deviceCPU = select_device('cpu')
        deviceGPU = select_device('cuda:0' if torch.cuda.is_available() else 'cpu')

        modelCPU = {}
        modelGPU = {}
        modelGPUHalf = {}

        if not os.path.exists(weight_mask_path):
            if Downloads.download_from_drive(drive_mask_path, output_directory_mask) is not None:
                print(f"{'FaceMaskWeights-yolov5m.pt'} model download failed")

        if deviceGPU.type == 'cpu':
            modelCPU['FaceMaskWeights-yolov5m.pt'] = DetectMultiBackend(weight_mask_path, device=deviceCPU,
                                                                       fp16=False)
            models['ModelGPU'] = modelCPU
            models['ModelCPU'] = modelCPU
            models['ModelGPUHalf'] = modelCPU

        else:
            modelCPU['FaceMaskWeights-yolov5m.pt'] = DetectMultiBackend(weight_mask_path, device=deviceCPU,
                                                                       fp16=False)
            modelGPU['FaceMaskWeights-yolov5m.pt'] = DetectMultiBackend(weight_mask_path, device=deviceGPU,
                                                                       fp16=False)
            modelGPUHalf['FaceMaskWeights-yolov5m.pt'] = DetectMultiBackend(weight_mask_path, device=deviceCPU,
                                                                           fp16=True)

            models['ModelGPU'] = modelGPU
            models['ModelCPU'] = modelCPU
            models['ModelGPUHalf'] = modelGPUHalf

    return models