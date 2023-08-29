import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__),'../../../'))
import requests
import cv2
import numpy as np
import json

from sdks.novavision.src.media.image import Image as image
from sdks.novavision.src.base.model import Image, ImageList

from capsules.FaceMaskDetection.src.models.PackageModel import ConfigClasses0,ConfigClasses1,ConfigClasses2,InputImage,PackageExecutor,PackageModel,ConfigFaceMaskWeights,ConfigWeights,ConfigClasses,ConfigDrawBBoxTrue,ConfigDrawBBox,ConfigConfidentThreshold,ConfigIOUThreshold,ConfigDnnFalse,ConfigDnn,ConfigDnnTrue,ConfigHalfFalse,ConfigHalf,FaceMaskConfigs,FaceMaskInputs,FaceMaskRequest,FaceMaskExecutor


ENDPOINT_URL = "http://127.0.0.1:8000/api"


def inference():
    image_data = Image(name="image", uID="21212", mime_type="image/jpg", encoding="base64", value=image.encode64(np.asarray(cv2.imread('/opt/project/capsules/FaceMaskDetection/resources/mask8.jpg')).astype(np.float32), 'image/jpg'), type="imageList", field="img")
    param_weights = ConfigFaceMaskWeights(value="yolov5m.pt")
    configWeights = ConfigWeights(value=param_weights)
    c0=ConfigClasses0(value="0")
    c1=ConfigClasses1(value="1")
    c2=ConfigClasses2(value="2")
    configClasses = ConfigClasses(value=[c0,c1,c2])
    param_ConfigDrawBBox = ConfigDrawBBoxTrue(value=True)
    configDrawBBox = ConfigDrawBBox(value=param_ConfigDrawBBox)
    configConfidentThreshold = ConfigConfidentThreshold(value=0.25)
    configIOUThreshold = ConfigIOUThreshold(value=0.45)
    param_dnn = ConfigDnnTrue(value=True)
    configDnn = ConfigDnn(value=param_dnn)
    param_half = ConfigHalfFalse(value=False)
    configHalf = ConfigHalf(value=param_half)
    faceMaskConfigs = FaceMaskConfigs(configWeights=configWeights, configDrawBBox=configDrawBBox, configClasses=configClasses,configConfidentThreshold=configConfidentThreshold,configIOUThreshold=configIOUThreshold,configDnn=configDnn,configHalf=configHalf,name="Configs")
    imageList = ImageList(name="ImageList", value=[image_data], type="imageList", field="img")
    inputImage = InputImage(value=imageList)
    faceMaskInputs = FaceMaskInputs(InputImage=inputImage, name="Inputs", value="Inputs")
    faceMaskRequest = FaceMaskRequest(inputs=faceMaskInputs, configs=faceMaskConfigs)
    faceMaskExecutor =FaceMaskExecutor(value=faceMaskRequest)
    executor = PackageExecutor(value=faceMaskExecutor)
    request = PackageModel(executor=executor, name="FaceMaskDetection")
    request_json = json.loads(request.json())
    response = requests.post(ENDPOINT_URL, json=request_json)
    print(response.raise_for_status())
    print(response.json())





if __name__ =="__main__":
    inference()