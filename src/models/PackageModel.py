from pydantic import Field, validator
from typing import List, Optional, Union, Any, Dict,Literal
from sdks.novavision.src.base.model import HintModel, Package, Executor, ImageList, Param, Inputs, Configs, Outputs, Response, Request


class InputImage(Param):
    name: Literal["InputImage"] = "InputImage"
    value: ImageList
    type: Literal["imageList"] = "imageList"
    field: Literal["img"] = "img"


class OutputImage(Param):
    name: Literal["OutputImage"] = "OutputImage"
    value: ImageList
    type: Literal["imageList"] = "imageList"
    field: Literal["img"] = "img"


class HintList(Param):
    value: list
    imgUID: str


class OutputHint(Param):
    name: Literal["OutputHint"] = "OutputHint"
    value: List[HintList]
    type: Literal["HintList"] = "HintList"
    field: Literal["data"] = "data"


class ConfigDrawBBoxTrue(Param):
    name: Literal["True"] = "True"
    value: Literal[True] = True
    type: Literal["string"] = "string"
    field: Literal["option"] = "option"

    class Config:
        title="Enable"


class ConfigDrawBBoxFalse(Param):
    name: Literal["False"] = "False"
    value: Literal[False] = False
    type: Literal["string"] = "string"
    field: Literal["option"] = "option"

    class Config:
        title="Disable"


class ConfigDrawBBox(Param):
    name: Literal["DrawBBox"] = "DrawBBox"
    value:Union[ConfigDrawBBoxTrue,ConfigDrawBBoxFalse]
    type: Literal["object"] = "object"
    field: Literal["dropdownlist"] = "dropdownlist"

    class Config:
        title="DrawBBox"


class ConfigWeightsYoloV5m(Param):
    name: Literal["YoloV5m"] = "YoloV5m"
    value: Literal["yolo_v5_faceMask.pt"]= "yolo_v5_faceMask.pt"
    type: Literal["string"] = "string"
    field: Literal["option"] = "option"

    class Config:
        title="yolo_v5_faceMask.pt"


class ConfigFaceMaskWeights(Param):
    name: Literal["FaceMaskWeights"] = "FaceMaskWeights"
    value: Literal["yolov5m.pt"]= "yolov5m.pt"
    type: Literal["string"] = "string"
    field: Literal["option"] = "option"

    class Config:
        title="FaceMaskWeights-yolov5m.pt"


class ConfigWeights(Param):
    name: Literal["Weights"] = "Weights"
    value:Union[ConfigWeightsYoloV5m,ConfigFaceMaskWeights]
    type: Literal["object"] = "object"
    field: Literal["dropdownlist"] = "dropdownlist"

    class Config:
        title="Weights"


class ConfigClasses2(Param):
    name: Literal["2"] = "2"
    value: Literal[2] = 2
    type: Literal["number"] = "number"
    field: Literal["option"] = "option"

    class Config:
        title = "improper_mask"


class ConfigClasses1(Param):
    name: Literal["1"] = "1"
    value: Literal[1] = 1
    type: Literal["number"] = "number"
    field: Literal["option"] = "option"

    class Config:
        title = "no_mask"

class ConfigClasses0(Param):
    name: Literal["0"] = "0"
    value: Literal[0] = 0
    type: Literal["number"] = "number"
    field: Literal["option"] = "option"

    class Config:
        title = "proper_mask"


class ConfigClassesAll(Param):
    name: Literal["-1"] = "-1"
    value: Literal[-1] = -1
    type: Literal["number"] = "number"
    field: Literal["option"] = "option"

    class Config:
        title = "All"

class ConfigClasses(Param):
    name: Literal["Classes"] = "Classes"
    value: Union[ConfigClasses0, ConfigClasses1,ConfigClasses2,ConfigClassesAll]
    type: Literal["object"] = "object"
    field: Literal["dropdownlist"] = "dropdownlist"

    class Config:
        title = "Classes"


class ConfigConfidentThreshold(Param):
    """
    (0.0-1.0) Represents the confidence threshold used for faceMask detection.
    """
    name: Literal["ConfidentThreshold"] = "ConfidentThreshold"
    value: float = Field(ge=0, le=1)
    type: Literal["number"] = "number"
    field: Literal["textInput"] = "textInput"

    class Config:
        title = "Confident Threshold"


class ConfigIOUThreshold(Param):
    """
    (0.0-1.0) Represents the overlap threshold value.
    """
    name: Literal["IOUThreshold"] = "IOUThreshold"
    value: float = Field(ge=0, le=1)
    type: Literal["number"] = "number"
    field: Literal["textInput"] = "textInput"

    class Config:
        title = "IOU Threshold"


class ConfigDnnTrue(Param):
    name: Literal["True"] = "True"
    value: Literal[True] = True
    type: Literal["string"] = "string"
    field: Literal["option"] = "option"

    class Config:
        title = "Enable"


class ConfigDnnFalse(Param):
    name: Literal["False"] = "False"
    value: Literal[False] = False
    type: Literal["string"] = "string"
    field: Literal["option"] = "option"

    class Config:
        title = "Disable"


class ConfigDnn(Param):
    name: Literal["Dnn"] = "Dnn"
    value:Union[ConfigDnnTrue,ConfigDnnFalse]
    type: Literal["object"] = "object"
    field: Literal["dropdownlist"] = "dropdownlist"

    class Config:
        title = "Dnn"


class ConfigHalfTrue(Param):
    name: Literal["True"] = "True"
    value: Literal[True] = True
    type: Literal["string"] = "string"
    field: Literal["option"] = "option"

    class Config:
        title = "Enable"


class ConfigHalfFalse(Param):
    name: Literal["False"] = "False"
    value: Literal[False] = False
    type: Literal["string"] = "string"
    field: Literal["option"] = "option"

    class Config:
        title = "Disable"


class ConfigHalf(Param):
    name: Literal["Half"] = "Half"
    value:Union[ConfigHalfTrue,ConfigHalfFalse]
    type: Literal["object"] = "object"
    field: Literal["dropdownlist"] = "dropdownlist"

    class Config:
        title = "Half"


class FaceMaskInputs(Inputs):
    InputImage: InputImage
    value: str
    type: Literal["object"] = "object"
    field: Literal["input"] = "input"


class FaceMaskConfigs(Configs):
    configWeights: ConfigWeights
    configDrawBBox: ConfigDrawBBox
    configClasses: ConfigClasses
    configConfidentThreshold: ConfigConfidentThreshold
    configIOUThreshold: ConfigIOUThreshold
    configDnn: ConfigDnn
    configHalf: ConfigHalf
    value: str = "Configs"
    type: Literal["object"] = "object"
    field: Literal["config"] = "config"


class FaceMaskOutputs(Outputs):
    OutputImage: OutputImage
    OutputHint: OutputHint
    type: Literal["object"] = "object"
    field: Literal["output"] = "output"


class FaceMaskRequest(Request):
    inputs: Optional[FaceMaskInputs]
    configs: FaceMaskConfigs
    class Config:
        schema_extra = {
            "target": "configs"
        }


class FaceMaskResponse(Response):
    outputs: FaceMaskOutputs


class FaceMaskExecutor(Executor):
    name: Literal["FaceMask"] = "FaceMask"
    value: Union[FaceMaskRequest, FaceMaskResponse]
    type: Literal["FaceMask"] = "FaceMask"
    field: Literal["executor"] = "executor"

    class Config:
        title = "Face Mask"
        schema_extra = {
            "target": {
                "value": 0
            }
        }


class PackageExecutor(Executor):
    name:Literal["executor"] = "executor"
    value: Union[FaceMaskExecutor]
    type:Literal["executor"] = "executor"
    field: Literal["dependentDropdownlist"] = "dependentDropdownlist"

    class Config:
        title = "Task"
        schema_extra = {
            "target": "value"
        }


class PackageModel(Package):
    type : Literal["capsule"] = "capsule"
    name: Literal["FaceMaskDetection"] = "FaceMaskDetection"
    uID = "1331112"
    executor: PackageExecutor
    field: Literal["executor"] = "executor"

    class Config:
        schema_extra = {
            "target": "executor"
        }