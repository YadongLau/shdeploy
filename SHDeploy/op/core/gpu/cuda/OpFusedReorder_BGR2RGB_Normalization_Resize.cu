#include "SHDeploy/op/core/OpFusedReorder_BGR2RGB_Normalization_Resize.h"
#include "SHDeploy/op/core/gpu/cuda/utils/saturate_cast.h"

namespace SHDeploy {
namespace Op {

__global__ void Fused_BHWCtoBCHW_BGR2RGBNormalization_Resize_Kernel(
    const uint8_t* src, float* dst, int batch, int src_height, int src_width,
    int dst_height, int dst_width, float fx, float fy, const float* means,
    const float* stds) {
  // use 2D grid and 2D block
  const int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
  const int dst_y = blockIdx.y * blockDim.y + threadIdx.y;

  if (dst_x >= dst_width || dst_y >= dst_height) return;

  // cache means and stds in shared memory
  __shared__ float s_means[3];
  __shared__ float s_stds[3];
  if (threadIdx.x == 0 && threadIdx.y == 0) {
    s_means[0] = means[0];
    s_means[1] = means[1];
    s_means[2] = means[2];
    s_stds[0] = stds[0];
    s_stds[1] = stds[1];
    s_stds[2] = stds[2];
  }
  __syncthreads();

  float src_val[3];  // temp value for rgb

  // calculate the source coordinate
  const float src_x = dst_x / fx;
  const float src_y = dst_y / fy;

  // bilinear interpolation
  const int x1 = __float2int_rd(src_x);
  const int y1 = __float2int_rd(src_y);
  const int x2 = min(x1 + 1, src_width - 1);
  const int y2 = min(y1 + 1, src_height - 1);

  const float w00 = (x2 - src_x) * (y2 - src_y);
  const float w01 = (src_x - x1) * (y2 - src_y);
  const float w10 = (x2 - src_x) * (src_y - y1);
  const float w11 = (src_x - x1) * (src_y - y1);

  const int offset00 = (y1 * src_width + x1) * 3;
  const int offset01 = (y1 * src_width + x2) * 3;
  const int offset10 = (y2 * src_width + x1) * 3;
  const int offset11 = (y2 * src_width + x2) * 3;

#pragma unroll
  for (int c = 0; c < 3; c++) {
    const int c_bgr = 2 - c;  // bgr to rgb

    src_val[c] = static_cast<float>(src[offset00 + c_bgr]) * w00 +
                 static_cast<float>(src[offset01 + c_bgr]) * w01 +
                 static_cast<float>(src[offset10 + c_bgr]) * w10 +
                 static_cast<float>(src[offset11 + c_bgr]) * w11;

    src_val[c] = static_cast<float>(saturate_cast<uchar>(src_val[c]));
  }

  // calculate the destination coordinate
  const size_t dst_base = dst_y * dst_width + dst_x;

// normalization and reorder
#pragma unroll
  for (int c = 0; c < 3; c++) {
    dst[c * dst_height * dst_width + dst_base] =
        (src_val[c] - means[c]) / stds[c];
  }
}
bool OpFusedReorderBGR2RGBNormalizationResize_cuda(
    const SHDTensor& input, SHDTensor& output,
    OpFusedReorderBGR2RGBNormalizationResizeParam& param, cudaStream_t stream) {
  if (!param.cuda_alloced) {
    SHDeploy::Allocator<Device::CUDA>()(&param.dev_means,
                                        param.means.size() * sizeof(float));
    SHDeploy::Allocator<Device::CUDA>()(&param.dev_stds,
                                        param.stds.size() * sizeof(float));
    SHDeploy::Memcpy<Device::CUDA>()(param.dev_means, param.means.data(),
                                     param.means.size() * sizeof(float),
                                     cudaMemcpyHostToDevice, stream);
    SHDeploy::Memcpy<Device::CUDA>()(param.dev_stds, param.stds.data(),
                                     param.stds.size() * sizeof(float),
                                     cudaMemcpyHostToDevice, stream);
    param.cuda_alloced = true;
  }
  const size_t batch = input.Batch();
  const size_t height = input.Height();
  const size_t width = input.Width();
  const size_t channels = input.Channels();
  const size_t elem_size = input.DtypeSize();
  const int dst_height = param.dst_height;
  const int dst_width = param.dst_width;
  float fx = static_cast<float>(dst_width) / width;
  float fy = static_cast<float>(dst_height) / height;
  assert(input.Numele() == output.Numele());

  const void* src_data = input.ExternData();
  void* dst_data = output.ExternData();

  dim3 block(16, 16);
  dim3 grid((dst_width + block.x - 1) / block.x,
            (dst_height + block.y - 1) / block.y);
  if (param.src_layout == LayoutType::BHWC &&
      param.dst_layout == LayoutType::BCHW) {
    Fused_BHWCtoBCHW_BGR2RGBNormalization_Resize_Kernel<<<grid, block, 0,
                                                          stream>>>(
        static_cast<const uint8_t*>(src_data), static_cast<float*>(dst_data),
        batch, height, width, dst_height, dst_width, fx, fy,
        (const float*)param.dev_means, (const float*)param.dev_stds);
    output.SetLayout(LayoutType::BCHW);
  }
  return true;
}

REGISTER_DEVICE_IMPL(OpFusedReorderBGR2RGBNormalizationResize_cuda_impl, CUDA,
                     OpFusedReorderBGR2RGBNormalizationResize_cuda);

}  // namespace Op
}  // namespace SHDeploy