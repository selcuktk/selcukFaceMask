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
from sdks.novavision.src.base.model import ImageList
from capsules.FaceMaskDetection.src.models.PackageModel import PackageExecutor, PackageModel, OutputImage, OutputHint,FaceMaskOutputs, FaceMaskExecutor, FaceMaskResponse, HintList



class FaceMaskDetection(Capsule):
    def __init__(self, request, bootstrap={}):
        self.error_list = []
        super().__init__(request)
        self.request.model = PackageModel(**(self.request.data))
        self.weights = "/opt/project/capsules/FaceMaskDetection/src/weights/" + self.request.get_param("Weights")
        self.classes = self.request.get_object("Classes")
        self.DrawBBox = self.request.get_object("DrawBBox")
        self.conf_thres = self.request.get_param("ConfidentThreshold")
        self.iou_threes = self.request.get_param("IOUThreshold")
        self.dnn = self.request.get_object("Dnn")
        self.half = self.request.get_object("Half")
        self.images = self.request.get_param("ImageList")

    @staticmethod
    def bootstrap():
        model = {"models": " "}
        return model

    def inferYolo(self, image_base64):
        request = {'type': 'capsule',
                   'name': 'YoloV5',
                   'executor': {
                       'name': 'executor',
                       'value': {
                           'name': 'Detect',
                           'value': {'inputs': {
                               'name': 'Inputs',
                               'value': 'Inputs',
                               'type': 'object',
                               'field': 'input',
                               'InputImage': {
                                   'name': 'InputImage',
                                   'value': {
                                       'name': 'ImageList',
                                       'value': [
                                           {
                                               'name': 'image',
                                               'value': image_base64,
                                               'type': 'imageList',
                                               'field': 'img',
                                               'uID': '21212',
                                               'mime_type': 'image/jpg',
                                               'encoding': 'base64'}],
                                       'type': 'imageList',
                                       'field': 'img'},
                                   'type': 'imageList',
                                   'field': 'img'}},
                               'configs': {
                                   'name': 'Configs',
                                   'value': 'Configs',
                                   'type': 'object',
                                   'field': 'config',
                                   'configWeights': {
                                       'name': 'Weights',
                                       'value': {
                                           'name': 'ConfigCustom',
                                           'value': {
                                               'name': 'CustomWeight',
                                               'value': self.weights,
                                               'type': 'string',
                                               'field': 'textInput'},
                                           'type': 'string',
                                           'field': 'option'},
                                       'type': 'object',
                                       'field': 'dependentDropdownlist'},
                                   'configClasses': {
                                       'name': 'Classes',
                                       'value': {
                                           'name': 'Classes',
                                           'value': int(self.classes),
                                           'type': 'object',
                                           'field': 'option'},
                                       'type': 'object',
                                       'field': 'dropdownlist'},
                                   'configDrawBBox': {
                                       'name': 'DrawBBox',
                                       'value': {
                                           'name': 'True',
                                           'value': self.DrawBBox,
                                           'type': 'object',
                                           'field': 'option'},
                                       'type': 'object',
                                       'field': 'dropdownlist'},
                                   'configConfidentThreshold': {
                                       'name': 'ConfidentThreshold',
                                       'value': self.conf_thres,
                                       'type': 'number',
                                       'field': 'textInput'},
                                   'configIOUThreshold': {
                                       'name': 'IOUThreshold',
                                       'value': self.iou_threes,
                                       'type': 'number',
                                       'field': 'textInput'},
                                   'configDnn': {
                                       'name': 'Dnn',
                                       'value': {
                                           'name': 'True',
                                           'value': self.dnn,
                                           'type': 'object',
                                           'field': 'option'},
                                       'type': 'object',
                                       'field': 'dropdownlist'},
                                   'configHalf': {
                                       'name': 'Half',
                                       'value': {
                                           'name': 'False',
                                           'value': self.half,
                                           'type': 'object',
                                           'field': 'option'},
                                       'type': 'object',
                                       'field': 'dropdownlist'}}},
                           'type': 'Detect',
                           'field': 'executor'},
                       'type': 'executor',
                       'field': 'dependentDropdownlist'},
                   'uID': '1331112', 'field': 'executor'}

        return Detect(Request(request)).run()

    def run(self):
        data_imgs = []
        data = []
        for img in self.images:
            output = self.inferYolo(Image.encode64(img.value, img.mime_type))

            #image bilgisinin alınması(name,value,type,field,uID,mime_type,encoding)
            image_value = (output['executor']['value']['value']['outputs']['OutputImage']['value']['value'][0]['value'])
            hint_value = (output['executor']['value']['value']['outputs']['OutputHint']['value'][0]['value'])
            hintList = HintList(name="HintList", value=hint_value, type="HintModel", field="data", imgUID=img.uID)
            data_imgs.append(ImageModel(name=img.name, uID=img.uID, mime_type=img.mime_type, encoding=img.encoding,
                                        value=image_value, type=img.type, field=img.field))
            data.append(hintList)

        imageList = ImageList(name="ImageList", value=data_imgs, type="imageList", field="img")
        output_image = OutputImage(value=imageList)
        outputHint = OutputHint(value=data)
        faceMaskOutputs = FaceMaskOutputs(OutputImage=output_image, OutputHint=outputHint, name="Outputs",
                                        value="Outputs", type="object", field="output")
        faceMaskResponse = FaceMaskResponse(outputs=faceMaskOutputs)
        faceMaskExecutor = FaceMaskExecutor(value=faceMaskResponse)
        executor = PackageExecutor(value=faceMaskExecutor)
        packageModel = PackageModel(executor=executor)
        return Response(model=packageModel).response()