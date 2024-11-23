
import os
import sys
import numpy as np

sys.path.append('/opt/project/capsules/Yolov5/src/lib/yolov5')
sys.path.append(os.path.join(os.path.dirname(__file__), '../../../../'))

from sdks.novavision.src.media.image import Image
from sdks.novavision.src.base.capsule import Capsule
from sdks.novavision.src.base.response import Response
from sdks.novavision.src.base.model import BoundingBox
from sdks.novavision.src.helper.executor import Executor
from sdks.novavision.src.base.model import Image as ImageModel
from capsules.Yolov5.src.classes.yolov5_detect import Yolov5Detect
from capsules.FaceMaskDetection.src.utils.utils import load_models
from capsules.Yolov5.src.lib.yolov5.utils.torch_utils import select_device
from capsules.FaceMaskDetection.src.models.PackageModel import PackageModel,Detection
from capsules.FaceMaskDetection.src.utils.response import build_response_detector


class FaceMaskDetection(Capsule):
    def __init__(self, request, bootstrap):
        super().__init__(request)
        self.request.model = PackageModel(**(self.request.data))
        self.select_device = bootstrap["device"]
        self.initialize_request_data(request=request, bootstrap=bootstrap)
        self.device = self.request.get_param("ConfigDevice")
        self.images = self.request.get_param("inputImage")
        self.conf_thres = self.request.get_param("ConfidentThreshold")
        self.iou_thres = self.request.get_param("IOUThreshold")
        self.load_parameters(bootstrap)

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
        img = Image.get_frame(img=self.images,redis_db=self.redis_db)
        if not img: return None
        self.image, self.detection = self.facemask_inference(img)
        self.image = Image.set_frame(img=self.image, package_uID=self.uID, redis_db=self.redis_db)
        packageModel = build_response_detector(context=self)
        return Response(model=packageModel, bootstrap=self.bootstrap).response()


if "__main__" == __name__:
    Executor(sys.argv[1]).run()