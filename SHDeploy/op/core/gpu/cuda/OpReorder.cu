#include "SHDeploy/op/core/OpReorder.h"

namespace SHDeploy {
namespace Op {

// CUDA Kernel func：BHWC -> BCHW
__global__ void ReorderBHWCtoBCHW( 
    const char* src,
    char* dst, 
    size_t batch,
    size_t height,
    size_t width,
    size_t channels,
    size_t elem_size
    ) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_elements = batch * height * width * channels;
    if (idx < total_elements) {
        // 从线性索引计算BHWC布局的坐标
        size_t b = idx / (height * width * channels);
        size_t remain = idx % (height * width * channels);
        size_t h = remain / (width * channels);
        size_t remain2 = remain % (width * channels);
        size_t w = remain2 / channels;
        size_t c = remain2 % channels;

        size_t src_idx = idx; // 在BHWC布局中，线性索引就是正确的源索引
        
        size_t dst_idx =  b * channels * height * width + c * height * width + h * width + w;

        dst[dst_idx] = src[src_idx];
        #pragma unroll
        for (size_t i = 0; i < elem_size; ++i) {
            dst[dst_idx * elem_size + i] = src[src_idx * elem_size + i];
        }
    

    }
}


// CUDA Kernel func：BCHW -> BHWC
__global__ void ReorderBCHWtoBHWC(const char* src, char* dst, 
    size_t batch, size_t height, size_t width, size_t channels, size_t elem_size) {
    extern __shared__ char smem[]; 
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_elements = batch * height * width * channels;
    if (idx < total_elements) {
        // 从线性索引计算BCHW布局的坐标
        size_t b = idx / (height * width * channels);
        size_t remain = idx % (height * width * channels);
        size_t h = remain / (width * channels);
        size_t remain2 = remain % (width * channels);
        size_t w = remain2 / channels;
        size_t c = remain2 % channels;

        // 直接计算源和目标索引
        size_t src_idx = ((b * channels + c) * height + h) * width + w;
        size_t dst_idx = idx;

        dst[dst_idx] = src[src_idx];
        #pragma unroll
        for (size_t i = 0; i < elem_size; ++i) {
            dst[dst_idx * elem_size + i] = src[src_idx * elem_size + i];
        }
    }
}

// ReorderDataCUDA func
bool OpReorder_cuda(const SHDTensor& input, SHDTensor& output, const OpReorderParam& param) {
    const size_t batch = input.Batch();
    const size_t height = input.Height();
    const size_t width = input.Width();
    const size_t channels = input.Channels();
    const size_t elem_size = input.DtypeSize();
    assert(input.Numele() == output.Numele());

    const void* src_data = input.ExternData();
    void* dst_data = output.ExternData();

    size_t total_elements = batch * height * width * channels;
    size_t block_size = 256;
    size_t grid_size = (total_elements + block_size - 1) / block_size;

    std::cout << "total_elements: " << total_elements << ", block_size: " << block_size << ", grid_size: " << grid_size << std::endl;

    // call different kernel func according to param
    if (param.src_layout == LayoutType::BHWC && param.dst_layout == LayoutType::BCHW) {
        std::cout << "ReorderBHWCtoBCHW" << std::endl;
        ReorderBHWCtoBCHW<<<grid_size, block_size>>>(static_cast<const char*>(src_data), static_cast<char*>(dst_data), 
            batch, height, width, channels, elem_size);
        output.SetLayout(LayoutType::BCHW);
    } else if (param.src_layout == LayoutType::BCHW && param.dst_layout == LayoutType::BHWC) {
        std::cout << "ReorderBCHWtoBHWC" << std::endl;
        ReorderBCHWtoBHWC<<<grid_size, block_size>>>(static_cast<const char*>(src_data), static_cast<char*>(dst_data), 
            batch, height, width, channels, elem_size);
        output.SetLayout(LayoutType::BHWC);
    } else {
        return false;
    }
    // check cuda error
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