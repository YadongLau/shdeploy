#include "SHDeploy/op/core/OpReorder.h"

namespace SHDeploy {
namespace Op {

// CUDA Kernel 函数：BHWC -> BCHW
__global__ void ReorderBHWCtoBCHW(void* src, void* dst, size_t batch, size_t height, size_t width, size_t channels, size_t elem_size) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_elements = batch * height * width * channels;

    if (idx < total_elements) {
        size_t b = idx / (height * width * channels);
        size_t hw = idx % (height * width * channels);
        size_t h = hw / (width * channels);
        size_t wc = hw % (width * channels);
        size_t w = wc / channels;
        size_t c = wc % channels;

        size_t src_idx = (b * height * width * channels) + (h * width * channels) + (w * channels) + c;
        size_t dst_idx = (b * channels * height * width) + (c * height * width) + (h * width) + w;

        memcpy((char*)dst + dst_idx * elem_size, (const char*)src + src_idx * elem_size, elem_size);
    }
}

// CUDA Kernel 函数：BCHW -> BHWC
__global__ void ReorderBCHWtoBHWC(const void* src, void* dst, size_t batch, size_t height, size_t width, size_t channels, size_t elem_size) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_elements = batch * height * width * channels;

    if (idx < total_elements) {
        size_t b = idx / (channels * height * width);
        size_t chw = idx % (channels * height * width);
        size_t c = chw / (height * width);
        size_t hw = chw % (height * width);
        size_t h = hw / width;
        size_t w = hw % width;

        size_t src_idx = (b * channels * height * width) + (c * height * width) + (h * width) + w;
        size_t dst_idx = (b * height * width * channels) + (h * width * channels) + (w * channels) + c;

        memcpy((char*)dst + dst_idx * elem_size, (const char*)src + src_idx * elem_size, elem_size);
    }
}

// ReorderDataCUDA 函数
bool OpReorder_cuda(SHDTensor* input, SHDTensor* output, const OpReorderParam& param) {
    // 获取输入的维度
    const size_t batch = input->Batch();
    const size_t height = input->Height();
    const size_t width = input->Width();
    const size_t channels = input->Channels();
    const size_t elem_size = input->DtypeSize();

    // 检查输入和输出的元素数量是否匹配
    assert(input->Numele() == output->Numele());

    // 获取输入和输出的数据指针
    void* src_data = input->ExternData();
    void* dst_data = output->ExternData();

    // 计算总元素数量和线程块大小
    size_t total_elements = batch * height * width * channels;
    size_t block_size = 256;
    size_t grid_size = (total_elements + block_size - 1) / block_size;

    // 根据布局类型调用不同的 Kernel
    if (param.src_layout == LayoutType::BHWC && param.dst_layout == LayoutType::BCHW) {
        ReorderBHWCtoBCHW<<<grid_size, block_size>>>(src_data, dst_data, batch, height, width, channels, elem_size);
    } else if (param.src_layout == LayoutType::BCHW && param.dst_layout == LayoutType::BHWC) {
        ReorderBCHWtoBHWC<<<grid_size, block_size>>>(src_data, dst_data, batch, height, width, channels, elem_size);
    } else {
        return false;
    }

    // 检查 CUDA 错误
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cerr << "CUDA error: " << cudaGetErrorString(err) << std::endl;
        return false;
    }

    return true;
}

REGISTER_DEVICE_IMPL(OpReorder_impl, CUDA, OpReorder_cuda);

}//namespace Op
}//namespace SHDeploy