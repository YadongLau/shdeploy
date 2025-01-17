#ifndef SHDEPLOY_OP_CORE_OPBHWC2BCHW_H
#define SHDEPLOY_OP_CORE_OPBHWC2BCHW_H

#include "SHDeploy/op/preprocess.h"

namespace SHDeploy {
namespace Op {



struct OpReorderParam : public OpParam {
    LayoutType src_layout;
    LayoutType dst_layout;
};

using OpReorderImpl = bool (*)(SHDTensor* input, SHDTensor* output, const OpReorderParam& param);
bool OpReorder_impl(SHDTensor* input, SHDTensor* output, const OpReorderParam& param);

class OpReorder : public PreprocessOp {
public:
    bool Run(SHDTensor* input, SHDTensor* output) override {
        return OpReorder_impl(input, output, *static_cast<OpReorderParam*>(param_.get()));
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