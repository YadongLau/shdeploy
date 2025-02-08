#include "SHDeploy/op/core/OpLetterBox.h"

namespace SHDeploy {
namespace Op {
__global__ void LetterboxKernelNHWC(
    const uint8_t* src,      // [N, H, W, C]
    uint8_t* dst,           // [N, H, W, C]
    int src_height,
    int src_width,
    int dst_height,
    int dst_width,
    int channels,
    float scale,
    int offset_x,
    int offset_y,
    uint8_t pad_value) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = dst_height * dst_width;
    
    if (idx >= total_elements) return;
    
    // 计算目标图像的坐标
    int dst_y = idx / dst_width;
    int dst_x = idx % dst_width;
    
    // 对每个通道进行处理
    for (int c = 0; c < channels; c++) {
        // NHWC格式的内存索引计算
        int dst_idx = (dst_y * dst_width + dst_x) * channels + c;
        
        if (dst_y < offset_y || dst_y >= (dst_height - offset_y) ||
            dst_x < offset_x || dst_x >= (dst_width - offset_x)) {
            dst[dst_idx] = pad_value;
            continue;
        }
        
        float src_x = (dst_x - offset_x) / scale;
        float src_y = (dst_y - offset_y) / scale;
        
        int src_x0 = __float2int_rd(src_x);
        int src_y0 = __float2int_rd(src_y);
        int src_x1 = min(src_x0 + 1, src_width - 1);
        int src_y1 = min(src_y0 + 1, src_height - 1);
        
        // NHWC格式的源图像索引计算
        uint8_t v00 = src[(src_y0 * src_width + src_x0) * channels + c];
        uint8_t v01 = src[(src_y0 * src_width + src_x1) * channels + c];
        uint8_t v10 = src[(src_y1 * src_width + src_x0) * channels + c];
        uint8_t v11 = src[(src_y1 * src_width + src_x1) * channels + c];
        
        float wx1 = src_x - src_x0;
        float wx0 = 1.0f - wx1;
        float wy1 = src_y - src_y0;
        float wy0 = 1.0f - wy1;
        
        // 双线性插值计算
        float val = wy0 * (wx0 * v00 + wx1 * v01) +
                   wy1 * (wx0 * v10 + wx1 * v11);

        dst[dst_idx] = static_cast<uint8_t>(val + 0.5f);
    }
}

__global__ void LetterboxKernelNCHW(
    const uint8_t* src,      // [N, C, H, W]
    uint8_t* dst,           // [N, C, H, W]
    int src_height,
    int src_width,
    int dst_height,
    int dst_width,
    int channels,
    float scale,
    int offset_x,
    int offset_y,
    uint8_t pad_value) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = dst_height * dst_width;
    
    if (idx >= total_elements) return;
    
    // 计算目标图像的坐标
    int dst_y = idx / dst_width;
    int dst_x = idx % dst_width;
    
    // 对每个通道进行处理
    for (int c = 0; c < channels; c++) {
        // NCHW格式的内存索引计算
        int dst_idx = c * dst_height * dst_width + dst_y * dst_width + dst_x;
        
        if (dst_y < offset_y || dst_y >= (dst_height - offset_y) ||
            dst_x < offset_x || dst_x >= (dst_width - offset_x)) {
            dst[dst_idx] = pad_value;
            printf("dst[%d,%d,%d] = %d\n",dst_y,dst_x,c,dst[dst_idx]);
            continue;
        }
        
        float src_x = (dst_x - offset_x) / scale;
        float src_y = (dst_y - offset_y) / scale;
        
        int src_x0 = __float2int_rd(src_x);
        int src_y0 = __float2int_rd(src_y);
        // 边界处理
        int src_x1 = min(src_x0 + 1, src_width - 1);
        int src_y1 = min(src_y0 + 1, src_height - 1);
        
        // NCHW格式的源图像索引计算
        uint8_t v00 = src[c * src_height * src_width + src_y0 * src_width + src_x0];
        uint8_t v01 = src[c * src_height * src_width + src_y0 * src_width + src_x1];
        uint8_t v10 = src[c * src_height * src_width + src_y1 * src_width + src_x0];
        uint8_t v11 = src[c * src_height * src_width + src_y1 * src_width + src_x1];
        
        // 双线性插值计算
        float wx1 = src_x - src_x0;
        float wx0 = 1.0f - wx1;
        float wy1 = src_y - src_y0;
        float wy0 = 1.0f - wy1;
        
        float val = wy0 * (wx0 * v00 + wx1 * v01) +
                   wy1 * (wx0 * v10 + wx1 * v11);
        dst[dst_idx] = static_cast<uint8_t>(val + 0.5f);
    }
}

bool OpLetterBox_cuda(const SHDTensor& input, SHDTensor& output, OpLetterBoxParam& param) {
    std::cout << "OpLetterBox_cuda" << std::endl;
    const size_t batch = input.Batch();
    const size_t height = input.Height();
    const size_t width = input.Width();
    const size_t channels = input.Channels();
    const size_t elem_size = input.DtypeSize();
    const int dst_height = param.dst_height;
    const int dst_width = param.dst_width;
    std::cout << "dst_height: " << dst_height << " dst_width: " << dst_width << std::endl;
    float scale_x = static_cast<float>(dst_width) / static_cast<float>(width);
    float scale_y = static_cast<float>(dst_height) / static_cast<float>(height);
    std::cout << "scale_x: " << scale_x << " scale_y: " << scale_y << std::endl;
    float scale = min(scale_x, scale_y);
    std::cout << "scale: " << scale << std::endl;
    int new_width = static_cast<int>(width * scale);
    int new_height = static_cast<int>(height * scale);
    std::cout << "new_width: " << new_width << " new_height: " << new_height << std::endl;
    int offset_x = (dst_width - new_width) / 2;
    int offset_y = (dst_height - new_height) / 2;
    std::cout << "offset_x: " << offset_x << " offset_y: " << offset_y << std::endl;

    const uint8_t pad_value = param.pad_value;
    assert(input.Numele() == output.Numele());

    const void* src_data = input.ExternData();
    void* dst_data = output.ExternData();
    size_t block_size = 256;
    size_t grid_size = (dst_height * dst_width + block_size - 1) / block_size;
    LetterboxKernelNHWC<<<grid_size, block_size>>>(
        static_cast<const uint8_t*>(src_data),
        static_cast<uint8_t*>(dst_data),
        height,
        width,
        dst_height,
        dst_width,
        channels,
        scale,
        offset_x,
        offset_y,
        pad_value
    );
    return true;
}

REGISTER_DEVICE_IMPL(OpLetterBox_impl, CUDA, OpLetterBox_cuda);

}
}
