#ifndef TRT_COMMON_H
#define TRT_COMMON_H
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <NvOnnxParser.h>
#include <cuda.h>
#include <cuda_device_runtime_api.h>
#include <cuda_runtime_api.h>
#include <device_launch_parameters.h>

#include "SHDeploy/common/common.h"
#include "SHDeploy/common/config.h"
#include "SHDeploy/common/error_handle.h"
#include "SHDeploy/common/log.h"
#include "SHDeploy/common/shd_tensor.h"
namespace SHDeploy {

DataType TrtType2DataType(const nvinfer1::DataType& dtype);

class TrtTensor {
 public:
  TrtTensor() {};
  TrtTensor(const std::string& name, const nvinfer1::Dims& dim,
            const nvinfer1::DataType& dtype);
  void Reshape(const std::vector<size_t>& shape);
  void To(const Device& device, cudaStream_t stream = nullptr);
  void* HostData();
  void* DeviceData();
  int GetEleNum();
  int GetNbytes();
  int GetMinBatchSize();
  int GetOptBatchSize();
  int GetMaxBatchSize();
  SHDTensor& GetSHDTensor();
  std::string GetName();
  nvinfer1::Dims GetDims();
  std::string String();
  ~TrtTensor() {};
  TrtTensor(TrtTensor&& other);
  TrtTensor& operator=(TrtTensor&& other);

 private:
  SHDTensor tensor_;
  nvinfer1::DataType dtype_;
  nvinfer1::Dims dims_;
  int min_batch_size_ = 1;
  int opt_batch_size_ = 1;
  int max_batch_size_ = 1;
};

}  // namespace SHDeploy

#endif
