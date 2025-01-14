#include "SHDeploy/common/shd_tensor.h"
#include "opencv2/opencv.hpp"

int main() {
    cv::Mat mat = cv::imread("D:/workspace/project/shdeploy/example/cpp/test4.png");
    
    std::cout << "mat.size(): " << mat.size() << std::endl;
    SHDeploy::SHDTensor tensor;
    tensor.CopyFromMat(mat, SHDeploy::Device::GPU,true,nullptr,0);
    tensor.To(SHDeploy::Device::CPU);
    unsigned char* data_host = (unsigned char*)tensor.HostData();
    size_t mat_pix_sum = 0;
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
            }
        }
    }
    int tensor_len = std::accumulate(tensor_shape.begin(), tensor_shape.end(), 1, std::multiplies<int>());
    std::cout << "tensor_len: " << tensor_len << std::endl;
    for(int i =0 ; i < tensor_len; i++){
        tensor_pix_sum += ((unsigned char*)data_host)[i];
    }
    printf("mat_pix_sum: %lld\n", mat_pix_sum);
    printf("tensor_pix_sum: %lld\n", tensor_pix_sum);
    return 0;
}