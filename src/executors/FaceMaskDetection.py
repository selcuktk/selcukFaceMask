import json

import numpy as np
import sys
import os
from datetime import datetime
import torch

sys.path.append(os.path.join(os.path.dirname(__file__), '../../../../'))

from sdks.novavision.src.base.response import Response
from pydantic import ValidationError
from sdks.novavision.src.media.image import Image
from sdks.novavision.src.base.model import Image as ImageModel
from sdks.novavision.src.base.capsule import Capsule
from capsules.Yolov5.src.executors.Detect import Detect
from sdks.novavision.src.base.request import Request
from capsules.FaceMaskDetection.src.models.PackageModel import PackageConfigs, ConfigExecutor, PackageModel, \
    OutputImage, OutputDetections, FaceMaskOutputs, FaceMaskExecutor, FaceMaskResponse

from capsules.Yolov5.src.lib.yolov5.utils.torch_utils import select_device
from capsules.FaceMaskDetection.src.utils.utils import load_models
from sdks.novavision.src.base.redis import RedisWrapper
from sdks.novavision.src.base.app import App


class FaceMaskDetection(Capsule):
    def __init__(self, request, bootstrap={}):
        self.error_list = []
        super().__init__(request)
        self.start_time = datetime.now()
        self.mode_debug = self.request.data.get("debug", False)
        if App.get_app_mode() == 'runtime' and App.get_type_engine() == 'nv-mqtt':
            if self.mode_debug == False:
                self.r = RedisWrapper()
            else:
                self.r = None
        else:
            self.r = None
        self.request.model = PackageModel(**(self.request.data))
        self.images = self.request.get_param("inputImage")
        self.is_list = Image.is_list(self.images)
        self.device = self.request.get_param("ConfigDevice")
        self.weight_name = self.request.get_param("Weights")
        self.weightpath = "/storage/" + self.weight_name
        device = select_device('cuda:0' if torch.cuda.is_available() else 'cpu')

        if self.device == "GPU" and device.type == 'cuda:0':
            self.half = self.request.get_param("Half")
            if self.half:
                self.weight = bootstrap["ModelGPUHalf"][self.weight_name]
            else:
                self.weight = bootstrap["ModelGPU"][self.weight_name]
        else:
            self.weight = bootstrap["ModelCPU"][self.weight_name]

        self.classes = self.request.get_param("Classes")
        self.draw_bbox = self.request.get_object("DrawBBox")
        self.conf_thres = self.request.get_param("ConfidentThreshold")
        self.iou_thres = self.request.get_param("IOUThreshold")

    @staticmethod
    def bootstrap():
        model = load_models()
        return model

    def inferYolo(self, img):
        if self.device == "GPU":
            request = {'type': 'capsule',
                       'name': 'Yolov5',
                       'configs': {
                           'executor': {
                               'name': 'ConfigExecutor',
                               'value': {
                                   'name': 'Detect',
                                   'value': {
                                       'inputs': {
                                           'inputImage': {
                                               'name': 'inputImage',
                                               'value': {
                                                   'name': img.name,
                                                   'uID': img.uID,
                                                   'mimeType': img.mimeType,
                                                   'encoding': img.encoding,
                                                   'value': img.value,
                                                   'r_key': img.r_key,
                                                   'type': img.type},
                                               'type': 'object'}
                                       },
                                       'configs': {
                                           'configWeights': {
                                               'name': 'Weights',
                                               'value': {
                                                   'name': 'ConfigCustom',
                                                   'value': 'ConfigCustom',
                                                   'type': 'string',
                                                   'field': 'option',
                                                   'restart': False,
                                                   'customFieldStorage': {
                                                       'name': 'storageid',
                                                       'value': 'storageid',
                                                       'type': 'object',
                                                       'field': 'option',
                                                       'restart': False,
                                                       'storageID': {
                                                           'name': 'Id',
                                                           'value': '252',
                                                           'type': 'string',
                                                           'field': 'filePicker',
                                                           'restart': False
                                                       },
                                                       'storageAccess': {
                                                           'name': 'Access',
                                                           'value': 'k40SygDWcgPaS3vtij3d8cRRsz8uQyhf',
                                                           'type': 'string',
                                                           'field': 'textInput',
                                                           'restart': False
                                                       }
                                                   },
                                                   'configLibrary': {
                                                       'name': 'ConfigLibrary',
                                                       'value': self.weightpath,
                                                       'type': 'string',
                                                       'field': 'hiddenInput',
                                                       'restart': False
                                                   }
                                               },
                                               'type': 'object',
                                               'field': 'dependentDropdownlist',
                                               'restart': True
                                           },
                                           'configClasses': {
                                               'name': 'Classes',
                                               'value': self.classes,
                                               'type': 'object',
                                               'field': 'selectBox',
                                               'restart': False
                                           },
                                           'configDevice': {
                                               'name': 'ConfigDevice',
                                               'value': {
                                                   'name': 'ConfigDeviceGPU',
                                                   'value': self.device,
                                                   'type': 'string',
                                                   'field': 'option',
                                                   'restart': False,
                                                   'configHalf': {
                                                       'name': 'Half',
                                                       'value': {
                                                           'name': 'True',
                                                           'value': self.request.get_param("Half"),
                                                           'type': 'bool',
                                                           'field': 'option',
                                                           'restart': False
                                                       },
                                                       'type': 'object',
                                                       'field': 'dropdownlist',
                                                       'restart': True
                                                   }
                                               },
                                               'type': 'object',
                                               'field': 'dependentDropdownlist',
                                               'restart': True
                                           },
                                           'configDrawBBox': {
                                               'name': 'DrawBBox',
                                               'value': self.draw_bbox,
                                               'type': 'object',
                                               'field': 'dropdownlist',
                                               'restart': False
                                           },
                                           'configConfidentThreshold': {
                                               'name': 'ConfidentThreshold',
                                               'value': self.conf_thres,
                                               'type': 'number',
                                               'field': 'textInput',
                                               'restart': False
                                           },
                                           'configIOUThreshold': {
                                               'name': 'IOUThreshold',
                                               'value': self.iou_thres,
                                               'type': 'number',
                                               'field': 'textInput',
                                               'restart': False
                                           }
                                       }
                                   },
                                   'type': 'object',
                                   'field': 'option',
                                   'restart': False},
                               'type': 'executor',
                               'field': 'dependentDropdownlist',
                               'restart': True}
                       },
                       'uID': '1331112'}

        else:
            request = {'type': 'capsule',
                       'name': 'Yolov5',
                       'configs': {
                           'executor': {
                               'name': 'ConfigExecutor',
                               'value': {
                                   'name': 'Detect',
                                   'value': {
                                       'inputs': {
                                           'inputImage': {
                                               'name': 'inputImage',
                                               'value': {
                                                   'name': img.name,
                                                   'uID': img.uID,
                                                   'mimeType': img.mimeType,
                                                   'encoding': img.encoding,
                                                   'value': img.value,
                                                   'r_key': img.r_key,
                                                   'type': img.type},
                                               'type': 'object'}
                                       },
                                       'configs': {
                                           'configWeights': {
                                               'name': 'Weights',
                                               'value': {
                                                   'name': 'ConfigCustom',
                                                   'value': 'ConfigCustom',
                                                   'type': 'string',
                                                   'field': 'option',
                                                   'restart': False,
                                                   'customFieldStorage': {
                                                       'name': 'storageid',
                                                       'value': 'storageid',
                                                       'type': 'object',
                                                       'field': 'option',
                                                       'restart': False,
                                                       'storageID': {
                                                           'name': 'Id',
                                                           'value': '252',
                                                           'type': 'string',
                                                           'field': 'filePicker',
                                                           'restart': False
                                                       },
                                                       'storageAccess': {
                                                           'name': 'Access',
                                                           'value': 'k40SygDWcgPaS3vtij3d8cRRsz8uQyhf',
                                                           'type': 'string',
                                                           'field': 'textInput',
                                                           'restart': False
                                                       }
                                                   },
                                                   'configLibrary': {
                                                       'name': 'ConfigLibrary',
                                                       'value': self.weightpath,
                                                       'type': 'string',
                                                       'field': 'hiddenInput',
                                                       'restart': False
                                                   }
                                               },
                                               'type': 'object',
                                               'field': 'dependentDropdownlist',
                                               'restart': True
                                           },
                                           'configClasses': {
                                               'name': 'Classes',
                                               'value': self.classes,
                                               'type': 'object',
                                               'field': 'selectBox',
                                               'restart': False
                                           },
                                           'configDevice': {
                                               'name': 'ConfigDevice',
                                               'value': {
                                                   'name': 'ConfigDeviceCPU',
                                                   'value': self.device,
                                                   'type': 'string',
                                                   'field': 'option',
                                                   'restart': False
                                               },
                                               'type': 'object',
                                               'field': 'dependentDropdownlist',
                                               'restart': True
                                           },
                                           'configDrawBBox': {
                                               'name': 'DrawBBox',
                                               'value': self.draw_bbox,
                                               'type': 'object',
                                               'field': 'dropdownlist',
                                               'restart': False
                                           },
                                           'configConfidentThreshold': {
                                               'name': 'ConfidentThreshold',
                                               'value': self.conf_thres,
                                               'type': 'number',
                                               'field': 'textInput',
                                               'restart': False
                                           },
                                           'configIOUThreshold': {
                                               'name': 'IOUThreshold',
                                               'value': self.iou_thres,
                                               'type': 'number',
                                               'field': 'textInput',
                                               'restart': False
                                           }
                                       }
                                   },
                                   'type': 'object',
                                   'field': 'option',
                                   'restart': False},
                               'type': 'executor',
                               'field': 'dependentDropdownlist',
                               'restart': True}
                       },
                       'uID': '1331112'}

        return Detect(Request(request), self.weight).run()

    def facemask_inference(self, img):
        img.value = Image.encode64(img.value, img.mimeType)
        output = self.inferYolo(img)
        image_value = (output['configs']['executor']['value']['value']['outputs']['outputImage']['value']['value'])
        detect_value = (output['configs']['executor']['value']['value']['outputs']['outputDetections']['value'])
        img = ImageModel(name=img.name, uID=img.uID, mimeType=img.mimeType, encoding=img.encoding,
                                    value=image_value, type=img.type)
        return img, detect_value

    def run(self):
        if (self.is_list):
            data_imgs = []
            output_detection = []
            for img in self.images:
                img = Image.get_image(img)
                img, detects = self.facemask_inference(img)
                output_detection.extend(detects)
                data_imgs.append(img)

        else:
            img = Image.get_image(img=self.images, redis_PubSub=self.r, mode_debug=self.mode_debug)
            img, detects = self.facemask_inference(img)
            output_detection = detects
            data_imgs = Image.set_image(img=img, redis_PubSub=self.r, package_uID=self.request.model.uID, mode_debug=self.mode_debug)

        output_detection_list = output_detection
        imageList = data_imgs
        output_image = OutputImage(value=imageList)
        outputDetections = OutputDetections(value=output_detection_list)
        faceMaskOutputs = FaceMaskOutputs(outputImage=output_image, outputDetections=outputDetections)
        faceMaskResponse = FaceMaskResponse(outputs=faceMaskOutputs)
        faceMaskExecutor = FaceMaskExecutor(value=faceMaskResponse)
        executor = ConfigExecutor(value=faceMaskExecutor)
        packageConfigs = PackageConfigs(executor=executor)
        packageModel = PackageModel(configs=packageConfigs)

        if App.get_app_mode() == 'runtime' and App.get_type_engine() == 'nv-mqtt':
            if self.mode_debug == True:
                return Response(model=packageModel, mode_debug=self.mode_debug).response()
            else:
                Response(model=packageModel, redis_PubSub=self.r, mode_debug=self.mode_debug).response()
        elif App.get_app_mode() == 'api' or (App.get_app_mode() == 'runtime' and App.get_type_engine() == 'nv-thrd'):
            return Response(model=packageModel, mode_debug=self.mode_debug).response()
        else:
            print("App mode not supported")


if "__main__" == __name__:
    r = RedisWrapper()._subscribe(room_id=sys.argv[1])
