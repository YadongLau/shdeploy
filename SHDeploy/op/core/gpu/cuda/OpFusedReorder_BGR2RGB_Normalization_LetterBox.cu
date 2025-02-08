#include "SHDeploy/op/core/OpFusedReorder_BGR2RGB_Normalization_LetterBox.h"
#include "SHDeploy/op/core/gpu/cuda/utils/saturate_cast.h"
namespace SHDeploy {
namespace Op {

__global__ void Fused_BHWCtoBCHW_BGR2RGBNormalization_Letterbox_Kernel(
    const uint8_t* src, float* dst, int batch, int src_height, int src_width,
    int dst_height, int dst_width, float scale, float offset_x, float offset_y,
    const float* means, const float* stds, uint8_t pad_value) {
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

  if (dst_y < offset_y || dst_y >= (dst_height - offset_y) ||
      dst_x < offset_x || dst_x >= (dst_width - offset_x)) {
#pragma unroll
    for (int i = 0; i < 3; i++) {
      src_val[i] = static_cast<float>(pad_value);
    }
  } else {
    // calculate the source coordinate
    const float src_x = (dst_x - offset_x) / scale;
    const float src_y = (dst_y - offset_y) / scale;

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

bool OpFusedReorderBGR2RGBNormalizationLetterBox_cuda(
    const SHDTensor& input, SHDTensor& output,
    OpFusedReorderBGR2RGBNormalizationLetterBoxParam& param,
    cudaStream_t stream) {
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
  // std::cout << "input:" << input.Numele() << std::endl;
  // std::cout << "input:" << input.Dtype() << std::endl;
  // std::cout << "output:" << output.Numele() << std::endl;
  // std::cout << "output:" << output.Dtype() << std::endl;

  const size_t batch = input.Batch();
  const size_t height = input.Height();
  const size_t width = input.Width();
  const size_t channels = input.Channels();
  const size_t elem_size = input.DtypeSize();
  // std::cout << "batch:" << batch << std::endl;
  // std::cout << "height:" << height << std::endl;
  // std::cout << "width:" << width << std::endl;
  // std::cout << "channels:" << channels << std::endl;
  // std::cout << "elem_size:" << elem_size << std::endl;
  const int dst_height = param.dst_height;
  const int dst_width = param.dst_width;
  // std::cout << "dst_height:" << dst_height << std::endl;
  // std::cout << "dst_width:" << dst_width << std::endl;
  float scale_x = static_cast<float>(dst_width) / static_cast<float>(width);
  float scale_y = static_cast<float>(dst_height) / static_cast<float>(height);
  // std::cout << "scale_x:" << scale_x << std::endl;
  // std::cout << "scale_y:" << scale_y << std::endl;
  float scale = min(scale_x, scale_y);
  // std::cout << "scale:" << scale << std::endl;
  param.scale = 1.f / scale;
  float new_width = width * scale;
  float new_height = height * scale;
  float offset_x = (dst_width - new_width) / 2.f;
  float offset_y = (dst_height - new_height) / 2.f;
  // std::cout << "new_width:" << new_width << std::endl;
  // std::cout << "new_height:" << new_height << std::endl;
  // std::cout << "offset_x:" << offset_x << std::endl;
  // std::cout << "offset_y:" << offset_y << std::endl;

  const uint8_t pad_value = param.pad_value;
  assert(input.Numele() == output.Numele());

  const void* src_data = input.ExternData();
  void* dst_data = output.ExternData();

  dim3 block(16, 16);
  dim3 grid((dst_width + block.x - 1) / block.x,
            (dst_height + block.y - 1) / block.y);
  Fused_BHWCtoBCHW_BGR2RGBNormalization_Letterbox_Kernel<<<grid, block, 0,
                                                           stream>>>(
      static_cast<const uint8_t*>(src_data), static_cast<float*>(dst_data),
      batch, height, width, dst_height, dst_width, scale, offset_x, offset_y,
      (const float*)param.dev_means, (const float*)param.dev_stds, pad_value);
  output.SetLayout(LayoutType::BCHW);

  return true;
}

REGISTER_DEVICE_IMPL(OpFusedReorderBGR2RGBNormalizationLetterBox_cuda_impl,
                     CUDA, OpFusedReorderBGR2RGBNormalizationLetterBox_cuda);

}  // namespace Op
}  // namespace SHDeploy