import PySHDeploy as SHD
import numpy as np
from enum import Enum
import sys
import os
import cv2
sys.path.append("/home/workspace/env/TensorRT-8.6.1.6/lib")
print(sys.path)
def main():
    print(SHD.version())
    model_handle = SHD.CreateHandle()
    model_handle.SetUp("test_model/det/", SHD.NVIDIA_GPU)
    img = cv2.imread("test_model/det/test.bmp")
    import time
    #warm up
    for i in range(10):
        input = SHD.PredictorInput()
        input.set_image(img)
        input.set_threshold(0.5)
        output = SHD.DetPredictorOutput()
        model_handle.Process(input)
        res = model_handle.GetRes(output)
    start = time.time()
    for i in range(100):
        input = SHD.PredictorInput()
        input.set_image(img)
        input.set_threshold(0.5)
        output = SHD.DetPredictorOutput()
        model_handle.Process(input)
        res = model_handle.GetRes(output)
    end = time.time()
    print(f"time: {(end - start) / 100 * 1000} ms")
    for i in range(len(output.instances)):
        print(output.instances[i].x, output.instances[i].y, output.instances[i].w, output.instances[i].h)
    for i in range(len(output.instances)):
        cv2.rectangle(img, (output.instances[i].x, output.instances[i].y), (output.instances[i].x + output.instances[i].w, output.instances[i].y + output.instances[i].h), (0, 0, 255), 2)
    cv2.imwrite("result.jpg", img)
if __name__ == "__main__":
    main()