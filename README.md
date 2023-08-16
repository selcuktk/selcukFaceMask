
# FaceMaskDetection Capsule for NovaVision

## Requirements

To use this capsule, first, you need to clone the Novavision PyTorch image. The README file in the following repository explains how to use the PyTorch image:

[Novavision PyTorch Image Repository](https://github.com/novavision-ai/image-pytorch)

- PyTorch Image
- FastApi Service  
- Docker
- Novavision YoloV5 Capsule
- GitSCM


After obtaining the image succesfully, follow these steps:

1. Pull the Novavision SDK files and necessary capsules into the directories, Capsules should be under capsules directory

```
git submodule add "components github address" component
git submodule add "sdk github address" sdk
git submodule add "https://github.com/novavision-ai/cap-face-mask-detection" FaceMaskDetection
git submodule add "https://github.com/novavision-ai/cap-yolov5" YoloV5
```
3. After this step, modify the "executor" information in the "service.py" file inside the image. Change the "Executor" key value to "FaceMaskDetection" and set the value of the "FaceMaskDetection" key to "FaceMaskDetection":
```
executors ={"FaceMaskDetection":FaceMaskDetection}
```
4. In the project directory, open a terminal and navigate to the "apps" directory under the "TrafficSignRecognition" capsule. Use the following command to perform inference:
```
python inference.py
```
The output should be in JSON format, printed on the terminal screen, and the json must include the class of the given input image.

## Directory Structure

```
apps
   |-- inference.py
resources
   |-- mask10.jpg
   |-- mask7.jpg
   |-- mask8.jpg
setup.py
src
   |-- __init__.py
   |-- executors
   |   |-- FaceMaskDetection.py
   |-- models
   |   |-- PackageModel.py
   |-- weights
       |-- yolov5m.pt
   
```
## Functionality of the Used Files in the Capsule:

* Apps:
  * inference.py: Used to create a JSON request using classes defined in PackageModel.
* Resources: The directory for input images used while creating a request within the inference file.
* src:
  * Executors:
    * FaceMaskDetection.py: Used to create a JSON response using classes defined in PackageModel. It processes the incoming request and connects with the YOLO capsule, capturing Yolo Capsule's output.
  * Models:
    * PackageModel.py: Contains class definitions for creating JSON requests and responses using the pydantic module.
  * Weights:
    * FaceMaskDetection:
      * yolov5m.pt: Exported model weight file in a format understandable by YOLOv5. The path of this file is also given to the YOLO capsule for use.

     
## Capsule Workflow

The YoloV5 weight file used in the TrafficSign capsule is trained with 3.6K images of different sizes. In inference, the JSON request is created using the PackageModel, with parameters and their values defined (BoundingBox, input image, DNN, ConfigThreshold, etc.). This request is then sent to the FaceMaskDetection executor. Request data is captured by the generator and processed in the InferYolo function. A new JSON request is manually created with the request data captured by the renderer and sent to the YoloV5 pod using the Detect(Request(request)).run() script. The response from YoloV5 is then parsed in the run function, formatted using class definitions from the PackageModel, and returned as the output of the FaceMaskDetection capsule.


## FaceMaskDetection Capsules File Connections
FaceMaskDetection Inference -> FaceMaskDetection Executor -> YoloV5 Executor -> YoloV5 library -> YoloV5 Executor -> FaceMaskDetection Executor -> FaceMaskDetection Inference

