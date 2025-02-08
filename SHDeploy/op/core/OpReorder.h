#ifndef SHDEPLOY_OP_CORE_OPBHWC2BCHW_H
#define SHDEPLOY_OP_CORE_OPBHWC2BCHW_H

#include "SHDeploy/op/preprocess.h"

namespace SHDeploy {
namespace Op {



struct OpReorderParam : public OpParam {
    LayoutType src_layout;
    LayoutType dst_layout;
};

using OpReorderImpl = bool (*)(const SHDTensor& input, SHDTensor& output, const OpReorderParam& param);
bool OpReorder_impl(const SHDTensor& input, SHDTensor& output, const OpReorderParam& param);

class OpReorder : public PreprocessOp {
public:
    bool Run(const SHDTensor& input, SHDTensor& output) override {
        return DISPATCH_DEVICE_IMPL(OpReorder_impl, input, output, *param_);
    }
    void SetParam(std::shared_ptr<OpParam> param) override {
        param_ = std::dynamic_pointer_cast<OpReorderParam>(param);
    }
private:
    std::shared_ptr<OpReorderParam> param_;
};

}//namespace Op
}//namespace SHDeploy

#endif