#include "SHDeploy/common/shd_tensor.h"
#include "opencv2/opencv.hpp"

int main() {
    cv::Mat mat = cv::imread("D:/workspace/project/shdeploy/example/cpp/test4.png");
    
    std::cout << "mat.size(): " << mat.size() << std::endl;
    SHDeploy::SHDTensor tensor;
    tensor.CopyFromMat(mat, SHDeploy::Device::GPU,true,nullptr,0);
    void *data_host = nullptr;
    cudaMallocHost(&data_host, mat.total() * mat.elemSize());
    cv::Mat mat_cpu = cv::Mat::zeros(mat.size(), CV_8UC3);
    std::cout << "mat_cpu.step: " << mat_cpu.step << std::endl;
    cudaMemcpy2DAsync(
        mat_cpu.data,
        mat_cpu.step,
        tensor.ExternData(),
        tensor.Pitch(),
        mat.cols * mat_cpu.elemSize(),
        mat.rows,
        cudaMemcpyDeviceToHost,
        nullptr
    );
    cudaMemcpy2DAsync(
        data_host,
        mat.cols * mat_cpu.elemSize(),
        tensor.ExternData(),
        tensor.Pitch(),
        mat.cols * mat_cpu.elemSize(),
        mat.rows,
        cudaMemcpyDeviceToHost,
        nullptr
    );
    

    // tensor.To(SHDeploy::Device::CPU);
    // unsigned char* data = (unsigned char*)tensor.HostData();
    size_t mat_pix_sum = 0;
    size_t mat2_pix_sum = 0;
    size_t tensor_pix_sum = 0;
    auto tensor_shape = tensor.Shape();
    for(auto shape_item : tensor_shape){
        std::cout << "shape_item: " << shape_item << std::endl;
    }
    // int offset = 0;
    for(int i = 0; i < mat.rows; i++){
        for(int j = 0; j < mat.cols; j++){
            for(int k = 0; k < 3; k++){
                mat_pix_sum += mat.at<cv::Vec3b>(i, j)[k];
                mat2_pix_sum += mat_cpu.at<cv::Vec3b>(i, j)[k];
            }
        }
    }
    int tensor_len = std::accumulate(tensor_shape.begin(), tensor_shape.end(), 1, std::multiplies<int>());
    std::cout << "tensor_len: " << tensor_len << std::endl;
    for(int i =0 ; i < tensor_len; i++){
        tensor_pix_sum += ((unsigned char*)data_host)[i];
    }
    printf("mat_pix_sum: %d\n", mat_pix_sum);
    printf("mat2_pix_sum: %d\n", mat2_pix_sum);
    printf("tensor_pix_sum: %d\n", tensor_pix_sum);
    return 0;
}