import PySHDeployInfer as SHD
import numpy as np

def main():
    # 创建推理句柄
    infer = SHD.CreateHandle()
    
    # 设置模型和硬件设备
    model_dir = "path/to/your/model"
    hw_device = SHD.HWDevice.GPU
    
    # 创建输入数据结构
    input_data = SHD.PredictorInput()
    input_data.image = np.random.rand(1, 3, 640, 640).astype(np.float32)
    input_data.scale_factor = np.array([1.0, 1.0], dtype=np.float32)
    
    # 设置模型
    if not infer.SetUp(model_dir, hw_device):
        print("模型设置失败")
        return
    
    # 执行推理
    if not infer.Process(input_data):
        print("推理失败")
        return
    
    # 获取检测结果
    det_result = SHD.DetPredictorOutput()
    if infer.GetRes(det_result):
        print("检测结果:")
        print("- boxes:", det_result.boxes)
        print("- scores:", det_result.scores)
        print("- labels:", det_result.labels)
    
    # 获取分类结果
    cls_result = SHD.ClsPredictorOutput()
    if infer.GetRes(cls_result):
        print("分类结果:")
        print("- scores:", cls_result.scores)
        print("- labels:", cls_result.labels)

if __name__ == "__main__":
    main() 