
from sdks.novavision.src.helper.package import PackageHelper
from capsules.FaceMaskDetection.src.models.PackageModel import PackageConfigs, ConfigExecutor, PackageModel, OutputDetections, FaceMaskOutputs, FaceMaskExecutor, FaceMaskResponse


def build_response_detector(context):
    outputInfer = OutputDetections(value=context.detection)
    objectDetectionOutputs = FaceMaskOutputs(outputDetections=outputInfer)
    objectDetectionResponse = FaceMaskResponse(outputs=objectDetectionOutputs)
    objectDetectionExecutor = FaceMaskExecutor(value=objectDetectionResponse)
    executor = ConfigExecutor(value=objectDetectionExecutor)
    packageConfigs = PackageConfigs(executor=executor)
    package = PackageHelper(packageModel=PackageModel, packageConfigs=packageConfigs)
    packageModel = package.build_model(context)
    return packageModel

