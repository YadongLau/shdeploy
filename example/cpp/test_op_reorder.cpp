#include "SHDeploy/op/core/OpFusedReorder_BGR2RGB_Normalization_LetterBox.h"
#include "SHDeploy/op/core/OpLetterBox.h"


#define TIMERSTART(tag) \
  auto tag##_start = std::chrono::steady_clock::now(), tag##_end = tag##_start
#define TIMEREND(tag) tag##_end = std::chrono::steady_clock::now()
#define DURATION_s(tag)                                                \
  printf("%s costs %d s\n", #tag,                                      \
         std::chrono::duration_cast<std::chrono::seconds>(tag##_end -  \
                                                          tag##_start) \
             .count())
#define DURATION_ms(tag, num)                                               \
  printf("%s costs %d ms\n", #tag,                                          \
         std::chrono::duration_cast<std::chrono::milliseconds>(tag##_end -  \
                                                               tag##_start) \
                 .count() /                                                 \
             num);

int main() {
    SHDeploy::SHDTensor x;
    cv::Mat img = cv::imread("D:/workspace/project/shdeploy/build/Release/test_model/det/test.bmp");
    x.SetData({1,2048,2048,3},SHDeploy::DataType::INT8,SHDeploy::LayoutType::BHWC,SHDeploy::Device::CUDA,true,-1);
    x.CopyFromMat(img, SHDeploy::Device::CUDA,true,nullptr,-1);


    // 声明
    SHDeploy::SHDTensor y;
    y.SetData({1,1440,1440,3},SHDeploy::DataType::FP32,SHDeploy::LayoutType::BHWC,SHDeploy::Device::CUDA,true,-1);
    // y.CopyFromMat(img, SHDeploy::Device::CUDA,true,nullptr,-1);

    SHDeploy::Op::OpFusedReorderBGR2RGBNormalizationLetterBox op;
    SHDeploy::Op::OpFusedReorderBGR2RGBNormalizationLetterBoxParam param;
    param.dst_height = 1440;
    param.dst_width = 1440;
    param.pad_value = 114;
    param.means = {0.f,0.f,0.f};
    param.stds = {1.f,1.f,1.f};

    op.SetParam(std::make_shared<SHDeploy::Op::OpFusedReorderBGR2RGBNormalizationLetterBoxParam>(param));
    TIMERSTART(op);
    for(int i =0; i < 1; ++i){

    op.Run(x,y);
    // std::cout << "X.To(SHDeploy::Device::CPU,nullptr,-1);" << std::endl;
    // x.To(SHDeploy::Device::CPU,nullptr,-1);
    // std::cout << "Y.To(SHDeploy::Device::CPU,nullptr,-1);" << std::endl;
    y.To(SHDeploy::Device::CPU,nullptr,-1);
    // cudaMemcpy(y_host,y.ExternData(),20 * 60 * 3 * sizeof(float),cudaMemcpyDeviceToHost);
    cv::Mat img_y = cv::Mat(1440,1440,CV_32FC3,y.HostData());
    img_y.convertTo(img_y,CV_8UC3,1.0f);
    cv::cvtColor(img_y,img_y,cv::COLOR_RGB2BGR);
    cv::imwrite("D:/workspace/project/shdeploy/example/cpp/test_op_reorder1.jpg",img_y);

    }
    TIMEREND(op);
    DURATION_ms(op,1000);
    // int elem_size = x.Numele();
    // int total_sum = 0;
    // int mat_total_sum = 0;
    // for(int i = 0; i < elem_size; i++){
    //     size_t b = i / (img.rows * img.cols * img.channels());
    //     size_t remain = i % (img.rows * img.cols * img.channels());
    //     size_t h = remain / (img.cols * img.channels());
    //     size_t remain2 = remain % (img.cols * img.channels());
    //     size_t w = remain2 / img.channels();
    //     size_t c = remain2 % img.channels();

    //     size_t src_idx = i; // 在BHWC布局中，线性索引就是正确的源索引
        
    //     size_t dst_idx =  b * img.channels() * img.rows * img.cols + c * img.rows * img.cols + h * img.cols + w;

    //     auto x_val = ((unsigned char*)y.HostData())[dst_idx];
    //     auto img_val = ((unsigned char*)img.data)[src_idx];
    //     total_sum += x_val;
    //     mat_total_sum += img_val;
    //     if( x_val != img_val){
    //         printf("x.HostData()[%d]: %u != img.data[%d]: %u \n", dst_idx, x_val, src_idx, img_val);
    //     }
    // }
    // std::cout << "total_sum: " << total_sum << std::endl;
    // std::cout << "mat_total_sum: " << mat_total_sum << std::endl;


    return 0;
}