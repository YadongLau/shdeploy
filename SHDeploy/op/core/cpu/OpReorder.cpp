#include "SHDeploy/op/core/OpReorder.h"

namespace SHDeploy {
namespace Op {


bool ReorderDataCPU(SHDTensor* input, const LayoutType src_layout, const LayoutType dst_layout, SHDTensor* output) {
    // get shape and dtype
    const int batch = static_cast<int>(input->Batch());
    const int height = static_cast<int>(input->Height());
    const int width = static_cast<int>(input->Width());
    const int channels = static_cast<int>(input->Channels());
    const int elem_size = static_cast<int>(input->DtypeSize());

    // check input and output numele
    assert(input->Numele() == output->Numele());

    // get data pointer
    void* src_data = input->HostData();
    void* dst_data = output->HostData();

    // inplace
    if (&output == &input) {
        dst_data = src_data;
    }

    // reorder
    if (src_layout == LayoutType::BHWC && dst_layout == LayoutType::BCHW) {
        #pragma omp parallel for collapse(2)
        for (int b = 0; b < batch; ++b) {
            for (int c = 0; c < channels; ++c) {
                for (int h = 0; h < height; ++h) {
                    for (int w = 0; w < width; ++w) {
                        size_t src_idx = (b * height * width * channels) + (h * width * channels) + (w * channels) + c;
                        size_t dst_idx = (b * channels * height * width) + (c * height * width) + (h * width) + w;
                        memcpy(static_cast<char*>(dst_data) + dst_idx * elem_size,
                               static_cast<const char*>(src_data) + src_idx * elem_size,
                               elem_size);
                    }
                }
            }
        }
        return true;
    } else if (src_layout == LayoutType::BCHW && dst_layout == LayoutType::BHWC) {
        #pragma omp parallel for collapse(2)
        for (int b = 0; b < batch; ++b) {
            for (int h = 0; h < height; ++h) {
                for (int w = 0; w < width; ++w) {
                    for (int c = 0; c < channels; ++c) {
                        size_t src_idx = (b * channels * height * width) + (c * height * width) + (h * width) + w;
                        size_t dst_idx = (b * height * width * channels) + (h * width * channels) + (w * channels) + c;
                        memcpy(static_cast<char*>(dst_data) + dst_idx * elem_size,
                               static_cast<const char*>(src_data) + src_idx * elem_size,
                               elem_size);
                    }
                }
            }
        }
        return true;
    }else{
        SHDASSERT(false, "src_layout and dst_layout not match");
        return false;
    }

    return false;
}

bool OpReorder_cpu( SHDTensor* input, SHDTensor* output, const OpReorderParam& param) {
    // inplace
    return ReorderDataCPU(input, param.src_layout, param.dst_layout, output);
}

REGISTER_DEVICE_IMPL(OpReorder_impl, CPU, OpReorder_cpu);

}//namespace Op
}//namespace SHDeploy
