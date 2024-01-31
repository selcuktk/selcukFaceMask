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
from capsules.FaceMaskDetection.src.models.PackageModel import PackageConfigs, ConfigExecutor, PackageModel, \
    OutputImage, OutputDetections, FaceMaskOutputs, FaceMaskExecutor, FaceMaskResponse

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
        self.images = self.request.get_param("inputImage")
        self.is_list = Image.is_list(self.images)

    @staticmethod
    def bootstrap():
        model = load_models()
        return model

    def inferYolo(self, img):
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
                                               'name': img.name,
                                               'uID': img.uID,
                                               'mimeType': img.mimeType,
                                               'encoding': img.encoding,
                                               'value': img.value,
                                               'type': img.type },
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

    def facemask_inference(self, img):
        img.value = Image.encode64(img.value, img.mimeType)
        output = self.inferYolo(img)
        image_value = (
            output['configs']['executor']['value']['value']['outputs']['outputImage']['value']['value'])
        detect_value = (
            output['configs']['executor']['value']['value']['outputs']['outputDetections']['value'])
        img = ImageModel(name=img.name, uID=img.uID, mimeType=img.mimeType, encoding=img.encoding,
                                    value=image_value, type=img.type)
        return img,detect_value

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
            img = Image.get_image(self.images)
            img, detects = self.facemask_inference(img)
            output_detection = detects
            data_imgs = img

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
        return Response(model=packageModel).response()
