
import numpy as np
import sys
import os
from datetime import datetime
import torch
sys.path.append('/opt/project/capsules/Yolov5/src/lib/yolov5')
sys.path.append(os.path.join(os.path.dirname(__file__), '../../../../'))
from capsules.FaceMaskDetection.src.models.PackageModel import PackageConfigs, ConfigExecutor, PackageModel, \
    OutputImage, OutputDetections, FaceMaskOutputs, FaceMaskExecutor, FaceMaskResponse, Detection
from sdks.novavision.src.base.response import Response
from sdks.novavision.src.media.image import Image
from sdks.novavision.src.base.model import Image as ImageModel
from sdks.novavision.src.base.capsule import Capsule
from sdks.novavision.src.base.model import BoundingBox
from capsules.Yolov5.src.classes.yolov5_detect import Yolov5Detect
from capsules.FaceMaskDetection.src.utils.utils import load_models
from capsules.Yolov5.src.lib.yolov5.utils.torch_utils import select_device



class FaceMaskDetection(Capsule):
    def __init__(self, request, bootstrap):
        self.error_list = []
        super().__init__(request)
        self.start_time = datetime.now()
        self.debug = self.request.data.get("debug", False)
        self.flowUID = self.request.data.get("flowUID", None)
        self.request.model = PackageModel(**(self.request.data))
        self.device = self.request.get_param("ConfigDevice")
        self.select_device = bootstrap["device"]
        self.bootstrap = bootstrap
        self.load_parameters(bootstrap)
        self.images = self.request.get_param("inputImage")
        self.conf_thres = self.request.get_param("ConfidentThreshold")
        self.iou_thres = self.request.get_param("IOUThreshold")
        self.is_list = Image.is_list(self.images)


    def load_parameters(self, bootstrap):
        self.weight_name = self.request.get_param("Weights")
        self.weight_path = "/storage/" + self.weight_name

        if self.device == "GPU" and self.select_device.type == 'cuda:0':
            self.half = self.request.get_param("Half")
            if self.half:
                self.weight = bootstrap["ModelGPUHalf"][self.weight_name]
            else:
                self.weight = bootstrap["ModelGPU"][self.weight_name]
        else:
            self.weight = bootstrap["ModelCPU"][self.weight_name]


    @staticmethod
    def bootstrap() -> dict:
        model = load_models()
        return model

    def infer(self, img):
        if self.device == "GPU" and self.select_device.type == 'cuda:0':
            yolo_v5 = Yolov5Detect(weights=self.weight_path,
                                   source=None,
                                   device=str(self.select_device),
                                   conf_thres=self.conf_thres,
                                   iou_thres=self.iou_thres,
                                   half=self.half)
        else:
            yolo_v5 = Yolov5Detect(weights=self.weight_path,
                                   source=None,
                                   device=str(select_device('cpu')),
                                   conf_thres=float(self.conf_thres),
                                   iou_thres=float(self.iou_thres))

        yolo_v5.load_weights(self)
        yolo_v5.source = img
        output, names, im = yolo_v5.run()

        return output, names, im

    def output_result(self, output, names, img_uid):
        output = output[0].numpy()
        detection_list = []
        for i in range(0, len(output)):
            bbox = BoundingBox(
                left=output[i][0],
                top=output[i][1],
                width=output[i][2] - output[i][0],
                height=output[i][3] - output[i][1]
            )
            newdetect = Detection(
                boundingBox=bbox,
                confidence=output[i][4],
                classLabel=names[(int(output[i][5]))],
                classId=int(output[i][5]),
                imgUID=img_uid
            )
            detection_list.append(newdetect)
        return detection_list

    def facemask_inference(self, img):
        output, names, im = self.infer(np.array(img.value))
        output_detection_list = self.output_result(output, names, img.uID)
        image = ImageModel(name=img.name, uID=img.uID, mimeType=img.mimeType, encoding=img.encoding, value=img.value,
                           type=img.type)
        return image, output_detection_list

    def run(self):
        if (self.is_list):
            data_imgs = []
            output_detection = []
            for img in self.images:
                img = Image.get_frame(img=img, bootstrap=self.bootstrap)
                if not img: return None
                img, detects = self.facemask_inference(img)
                output_detection.extend(detects)
                data_imgs.append(img)
        else:
            img = Image.get_frame(img=self.images, bootstrap=self.bootstrap)
            if not img: return None
            img, detects = self.facemask_inference(img)
            output_detection = detects
            data_imgs = Image.set_frame(img=img, package_uID=self.request.model.uID, bootstrap=self.bootstrap)

        output_image = OutputImage(value=data_imgs)
        outputDetections = OutputDetections(value=output_detection)
        faceMaskOutputs = FaceMaskOutputs(outputImage=output_image, outputDetections=outputDetections)
        faceMaskResponse = FaceMaskResponse(outputs=faceMaskOutputs)
        faceMaskExecutor = FaceMaskExecutor(value=faceMaskResponse)
        executor = ConfigExecutor(value=faceMaskExecutor)
        packageConfigs = PackageConfigs(executor=executor)
        packageModel = PackageModel(configs=packageConfigs, flowUID=self.flowUID)

        print(f"Start :", self.start_time.strftime("%Y-%m-%d %H:%M:%S:%f")[:-3])
        self.now = datetime.now()
        print(f"Stop :", self.now.strftime("%Y-%m-%d %H:%M:%S:%f")[:-3], '\n\n')

        return Response(model=packageModel, bootstrap=self.bootstrap, debug=self.debug).response()


if "__main__" == __name__:
    from sdks.novavision.src.base.application import Application
    from sdks.novavision.src.base.environment import Environment
    from sdks.novavision.src.base.redis import MqttClient

    application = Application()
    environment = Environment()
    mqtt_client = MqttClient(application=application, environment=environment)
    mqtt_client._subscribe(sys.argv[1])