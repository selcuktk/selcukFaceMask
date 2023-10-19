import json

import numpy as np
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '../'))

from sdks.novavision.src.base.response import Response
from pydantic import ValidationError
from sdks.novavision.src.media.image import Image
from sdks.novavision.src.base.model import Image as ImageModel
from sdks.novavision.src.base.capsule import Capsule
from capsules.YoloV5.src.executors.Detect import Detect
from sdks.novavision.src.base.request import Request
from sdks.novavision.src.base.model import Images
from capsules.FaceMaskDetection.src.models.PackageModel import PackageConfigs, ConfigExecutor, PackageModel, \
    OutputImage, OutputDetections, FaceMaskOutputs, FaceMaskExecutor, FaceMaskResponse, Detections

from capsules.FaceMaskDetection.src.utils.utils import load_models


class FaceMaskDetection(Capsule):
    def __init__(self, request, bootstrap={}):
        self.error_list = []
        super().__init__(request)
        self.request.model = PackageModel(**(self.request.data))

        self.weight_name = self.request.get_param("Weights")
        self.weight = bootstrap[self.weight_name]
        self.weightpath = "/opt/project/capsules/FaceMaskDetection/src/weights/" + self.weight_name

        self.classes = self.request.get_param("Classes")
        self.draw_bbox = self.request.get_object("DrawBBox")
        self.conf_thres = self.request.get_param("ConfidentThreshold")
        self.iou_threes = self.request.get_param("IOUThreshold")
        self.dnn = self.request.get_object("Dnn")
        self.half = self.request.get_object("Half")
        self.images = self.request.get_param("Images")

    @staticmethod
    def bootstrap():
        model = load_models()
        return model

    def inferYolo(self, image_base64):
        request = {'type': 'capsule',
                   'name': 'YoloV5',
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
                                               'name': 'Images',
                                               'value': [
                                                   {
                                                       'name': 'image',
                                                       'value': image_base64,
                                                       'type': 'Image',
                                                       'uID': '21212',
                                                       'mimeType': 'image/jpg',
                                                       'encoding': 'base64'}
                                               ],
                                               'type': 'Images'},
                                           'type': 'Images'}
                                   },
                                   'configs': {
                                       'configWeights': {
                                           'name': 'Weights',
                                           'value': {
                                               'name': 'ConfigCustom',
                                               'value': 'ConfigCustom',
                                               'type': 'string',
                                               'field': 'option',
                                               'customWeight': {
                                                   'name': 'CustomWeight',
                                                   'value': self.weightpath,
                                                   'type': 'string',
                                                   'field': 'textInput'}},
                                           'type': 'object',
                                           'field': 'dependentDropdownlist'
                                       },
                                       'configClasses': {
                                           'name': 'Classes',
                                           'value': self.classes,
                                           'type': 'object',
                                           'field': 'selectBox'
                                       },
                                       'configDrawBBox': {
                                           'name': 'DrawBBox',
                                           'value': self.draw_bbox,
                                           'type': 'object',
                                           'field': 'dropdownlist'
                                       },
                                       'configConfidentThreshold': {
                                           'name': 'ConfidentThreshold',
                                           'value': self.conf_thres,
                                           'type': 'number',
                                           'field': 'textInput'
                                       },
                                       'configIOUThreshold': {
                                           'name': 'IOUThreshold',
                                           'value': self.iou_threes,
                                           'type': 'number',
                                           'field': 'textInput'
                                       },
                                       'configDnn': {
                                           'name': 'Dnn',
                                           'value': self.dnn,
                                           'type': 'object',
                                           'field': 'dropdownlist'
                                       }
                                   }
                               },
                               'type': 'object',
                               'field': 'option'},
                           'type': 'executor',
                           'field': 'dependentDropdownlist'}
                   },
                   'uID': '1331112'}

        return Detect(Request(request), self.weight).run()

    def run(self):
        data_imgs = []
        detection_list = []
        for img in self.images:
            output = self.inferYolo(Image.encode64(img.value, img.mimeType))

            image_value = (
                output['configs']['executor']['value']['value']['outputs']['outputImage']['value']['value'][0]['value'])
            detect_value = (
                output['configs']['executor']['value']['value']['outputs']['outputDetections']['value']['value'])
            data_imgs.append(ImageModel(name=img.name, uID=img.uID, mimeType=img.mimeType, encoding=img.encoding,
                                        value=image_value, type=img.type))
            detection_list.extend(detect_value)

        output_detection_list = Detections(name="Detections", value=detection_list, type="Detections")
        imageList = Images(name="Images", value=data_imgs, type="Images")
        output_image = OutputImage(value=imageList)
        outputDetections = OutputDetections(value=output_detection_list)
        faceMaskOutputs = FaceMaskOutputs(outputImage=output_image, outputDetections=outputDetections)
        faceMaskResponse = FaceMaskResponse(outputs=faceMaskOutputs)
        faceMaskExecutor = FaceMaskExecutor(value=faceMaskResponse)
        executor = ConfigExecutor(value=faceMaskExecutor)
        packageConfigs = PackageConfigs(executor=executor)
        packageModel = PackageModel(configs=packageConfigs)
        return Response(model=packageModel).response()
