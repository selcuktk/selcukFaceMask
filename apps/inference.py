import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__),'../../../'))
import requests
import cv2
import numpy as np
import base64
import json

from sdks.novavision.src.media.image import Image as image
from sdks.novavision.src.base.model import Image

from capsules.FaceMaskDetection.src.models.PackageModel import PackageConfigs,ConfigDeviceCPU,ConfigDevice,ConfigExecutor,ConfigClasses0,ConfigClasses1,ConfigClasses2,InputImage,PackageModel,ConfigFaceMaskWeights,ConfigWeights,ConfigClasses,ConfigDrawBBoxTrue,ConfigDrawBBox,ConfigConfidentThreshold,ConfigIOUThreshold,ConfigHalfFalse,ConfigHalf,FaceMaskConfigs,FaceMaskInputs,FaceMaskRequest,FaceMaskExecutor


ENDPOINT_URL = "http://127.0.0.1:8000/api"


def inference():
    image = cv2.imread("/opt/project/capsules/FaceMaskDetection/resources/mask7.jpg")
    mimeType = "image/jpg"
    mimeType = mimeType.split("/")
    bin = cv2.imencode("." + str(mimeType[1]), image)[1]
    data = str(base64.b64encode(bin), "utf-8")
    image_data = Image(name="image", uID="Oeh5oF", mimeType="image/jpg", encoding="base64", value=data, type="Image")

    param_weights = ConfigFaceMaskWeights(value="FaceMaskWeights-yolov5m.pt")
    configWeights = ConfigWeights(value=param_weights)
    c0=ConfigClasses0(value="0")
    c1=ConfigClasses1(value="1")
    c2=ConfigClasses2(value="2")
    configClasses = ConfigClasses(value=[c0, c1, c2])
    param_ConfigDrawBBox = ConfigDrawBBoxTrue(value=True)
    configDrawBBox = ConfigDrawBBox(value=param_ConfigDrawBBox)
    configConfidentThreshold = ConfigConfidentThreshold(value=0.25)
    configIOUThreshold = ConfigIOUThreshold(value=0.45)
    param_half = ConfigHalfFalse(value=False)
    configDeviceCPU = ConfigDeviceCPU(value="CPU")
    configDevice = ConfigDevice(value=configDeviceCPU)
    faceMaskConfigs = FaceMaskConfigs(configWeights=configWeights, configDrawBBox=configDrawBBox, configDevice=configDevice, configClasses=configClasses,configConfidentThreshold=configConfidentThreshold,configIOUThreshold=configIOUThreshold)
    imageList = image_data
    inputImage = InputImage(value=imageList)
    faceMaskInputs = FaceMaskInputs(inputImage=inputImage, name="Inputs", value="Inputs")
    faceMaskRequest = FaceMaskRequest(inputs=faceMaskInputs, configs=faceMaskConfigs)
    faceMaskExecutor =FaceMaskExecutor(value=faceMaskRequest)
    executor = ConfigExecutor(value=faceMaskExecutor)
    packageConfigs = PackageConfigs(executor=executor)
    request = PackageModel(configs=packageConfigs, name="FaceMaskDetection")
    request_json = json.loads(request.json())
    response = requests.post(ENDPOINT_URL, json=request_json)
    print(response.raise_for_status())
    print(response.json())


if __name__ =="__main__":
    inference()