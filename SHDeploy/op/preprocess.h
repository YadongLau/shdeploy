#ifndef SHDEPLOY_OP_PREPROCESS_H
#define SHDEPLOY_OP_PREPROCESS_H
#include "SHDeploy/op/op.h"
namespace SHDeploy {
namespace Op {

class PreprocessOp {
 public:
  virtual ~PreprocessOp() = default;
  virtual bool Run(const SHDTensor& input, SHDTensor& output) { return false; };
  virtual bool Run(const SHDTensor& input, SHDTensor& output,
                   cudaStream_t stream = nullptr) {
    return false;
  };
  virtual void SetParam(std::shared_ptr<OpParam> param) {};
  virtual std::shared_ptr<OpParam> GetParam() { return nullptr; };
};

}  // namespace Op
}  // namespace SHDeploy
#endif