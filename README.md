本设计提供了两种眼控方案，一种是基于穿戴式设备+高速瞳孔相机的方案，使用PCR向量法进行视线估计。
第二种是基于单目RGB摄像头的方案，通过yunet.onnx识别人脸作为ROI区域，再调用resnet34_gaze.onnx进行视线估计。
实测，单眼动追踪算法的情况下，yunet.onnx经过SpaceMITExecutionProvider加速以及本项目的软件加速方案之后推理速度大约在80ms左右。
而resnet34_gaze.onnx大约在220ms左右（以上的onnx模型都是经过INT8量化过后的）。

eeg/: 心电数据采集、训练、测试

emg/: 脑电数据采集、训练、测试

eye/: 眼动测试

scripts/: 脸部识别

models/: yunet人脸识别 onnx 、resnet34_gaze 视线估计onnx以及其轻量化的版本mobilenet_gaze.onnx

widgets/: UI控件
