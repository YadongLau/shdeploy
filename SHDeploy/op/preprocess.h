#ifndef SHDEPLOY_OP_PREPROCESS_H
#define SHDEPLOY_OP_PREPROCESS_H
#include "SHDeploy/op/op.h"
namespace SHDeploy {
namespace Op {

class PreprocessOp {
public:
    virtual ~PreprocessOp() = default;
    virtual bool Run(SHDTensor* input, SHDTensor* output) = 0;
    virtual void SetParam(std::shared_ptr<OpParam> param) = 0;
};


}//namespace Op
}//namespace SHDeploy
#endif