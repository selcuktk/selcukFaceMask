from pydantic import Field, validator
from typing import List, Optional, Union, Any, Dict, Literal
from sdks.novavision.src.base.model import Detection, Package, Param, Inputs, Configs, Outputs, Response, \
    Request, Output, Input, Config, Image


class InputImage(Input):
    name: Literal["inputImage"] = "inputImage"
    value: Union[List[Image],Image]
    type = "object"

    @validator("type", pre=True, always=True)
    def set_type_based_on_value(cls, value, values):
        value = values.get('value')
        if isinstance(value, Image):
            return "object"
        elif isinstance(value, list):
            return "list"

    class Config:
        title = "Images"


class OutputImage(Output):
    name: Literal["outputImage"] = "outputImage"
    value: Union[List[Image],Image]
    type = "object"

    @validator("type", pre=True, always=True)
    def set_type_based_on_value(cls, value, values):
        value = values.get('value')
        if isinstance(value, Image):
            return "object"
        elif isinstance(value, list):
            return "list"

    class Config:
        title = "Images"


class Detection(Detection):
    imgUID: str


class OutputDetections(Output):
    name: Literal["outputDetections"] = "outputDetections"
    value: List[Detection]
    type: Literal["list"] = "list"

    class Config:
        title = "Detections"


class ConfigFaceMaskWeights(Config):
    name: Literal["FaceMaskWeights"] = "FaceMaskWeights"
    value: Literal["FaceMaskWeights-yolov5m.pt"] = "FaceMaskWeights-yolov5m.pt"
    type: Literal["string"] = "string"
    field: Literal["option"] = "option"

    class Config:
        title = "FaceMaskWeights-yolov5m.pt"


class ConfigWeights(Config):
    name: Literal["Weights"] = "Weights"
    value: Union[ConfigFaceMaskWeights]
    type: Literal["object"] = "object"
    field: Literal["dropdownlist"] = "dropdownlist"

    class Config:
        title = "Weights"


class ConfigConfidentThreshold(Config):
    """
    (0.0-1.0) Represents the confidence threshold used for faceMask detection.
    """
    name: Literal["ConfidentThreshold"] = "ConfidentThreshold"
    value: float = Field(default=0.3, ge=0, le=1)
    type: Literal["number"] = "number"
    field: Literal["textInput"] = "textInput"

    class Config:
        title = "Confident Threshold"


class ConfigIOUThreshold(Config):
    """
    (0.0-1.0) Represents the overlap threshold value.
    """
    name: Literal["IOUThreshold"] = "IOUThreshold"
    value: float = Field(default=0.3, ge=0, le=1)
    type: Literal["number"] = "number"
    field: Literal["textInput"] = "textInput"

    class Config:
        title = "IOU Threshold"


class ConfigHalfTrue(Config):
    name: Literal["True"] = "True"
    value: Literal[True] = True
    type: Literal["bool"] = "bool"
    field: Literal["option"] = "option"

    class Config:
        title = "Enable"


class ConfigHalfFalse(Config):
    name: Literal["False"] = "False"
    value: Literal[False] = False
    type: Literal["bool"] = "bool"
    field: Literal["option"] = "option"

    class Config:
        title = "Disable"


class ConfigHalf(Config):
    name: Literal["Half"] = "Half"
    value: Union[ConfigHalfTrue, ConfigHalfFalse]
    type: Literal["object"] = "object"
    field: Literal["dropdownlist"] = "dropdownlist"
    restart: Literal[True] = True

    class Config:
        title = "Half"


class ConfigDeviceGPU(Config):
    name: Literal["ConfigDeviceGPU"] = "ConfigDeviceGPU"
    configHalf: ConfigHalf
    value: Literal["GPU"] = "GPU"
    type: Literal["string"] = "string"
    field: Literal["option"] = "option"

    class Config:
        title = "GPU"


class ConfigDeviceCPU(Config):
    name: Literal["ConfigDeviceCPU"] = "ConfigDeviceCPU"
    value: Literal["CPU"] = "CPU"
    type: Literal["string"] = "string"
    field: Literal["option"] = "option"

    class Config:
        title = "CPU"


class ConfigDevice(Config):
    """
        It refers to whether the model should run on a CPU or a GPU.
        You can select the device type for inference or training process.
    """
    name: Literal["ConfigDevice"] = "ConfigDevice"
    value: Union[ConfigDeviceCPU, ConfigDeviceGPU]
    type: Literal["object"] = "object"
    field: Literal["dependentDropdownlist"] = "dependentDropdownlist"
    restart: Literal[True] = True

    class Config:
        title = "Device"


class FaceMaskInputs(Inputs):
    inputImage: InputImage


class FaceMaskConfigs(Configs):
    configWeights: ConfigWeights
    configDevice: ConfigDevice
    configConfidentThreshold: ConfigConfidentThreshold
    configIOUThreshold: ConfigIOUThreshold


class FaceMaskOutputs(Outputs):
    outputImage: OutputImage
    outputDetections: OutputDetections


class FaceMaskRequest(Request):
    inputs: Optional[FaceMaskInputs]
    configs: FaceMaskConfigs

    class Config:
        schema_extra = {
            "target": "configs"
        }


class FaceMaskResponse(Response):
    outputs: FaceMaskOutputs


class FaceMaskExecutor(Config):
    name: Literal["FaceMaskDetection"] = "FaceMaskDetection"
    value: Union[FaceMaskRequest, FaceMaskResponse]
    type: Literal["object"] = "object"
    field: Literal["option"] = "option"

    class Config:
        title = "Face Mask"
        schema_extra = {
            "target": {
                "value": 0
            }
        }


class ConfigExecutor(Config):
    name: Literal["ConfigExecutor"] = "ConfigExecutor"
    value: Union[FaceMaskExecutor]
    type: Literal["executor"] = "executor"
    field: Literal["dependentDropdownlist"] = "dependentDropdownlist"

    class Config:
        title = "Task"
        schema_extra = {
            "target": "value"
        }


class PackageConfigs(Configs):
    executor: ConfigExecutor


class PackageModel(Package):
    configs: PackageConfigs
    type: Literal["capsule"] = "capsule"
    name: Literal["FaceMaskDetection"] = "FaceMaskDetection"
    uID = "1331112"
