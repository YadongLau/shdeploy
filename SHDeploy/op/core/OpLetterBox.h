#ifndef SHDEPLOY_OP_CORE_OPLETTERBOX_H
#define SHDEPLOY_OP_CORE_OPLETTERBOX_H

#include "SHDeploy/op/preprocess.h"

namespace SHDeploy {
namespace Op {



struct OpLetterBoxParam : public OpParam {
    int dst_height;
    int dst_width;
    int pad_value;
};

using OpLetterBoxImpl = bool (*)(const SHDTensor& input, SHDTensor& output, OpLetterBoxParam& param);
bool OpLetterBox_impl(const SHDTensor& input, SHDTensor& output, OpLetterBoxParam& param);

class OpLetterBox : public PreprocessOp {
public:
    bool Run(const SHDTensor& input, SHDTensor& output) override {
        return DISPATCH_DEVICE_IMPL(OpLetterBox_impl, input, output, *param_);
    }
    void SetParam(std::shared_ptr<OpParam> param) override {
        param_ = std::dynamic_pointer_cast<OpLetterBoxParam>(param);
    }
private:
    std::shared_ptr<OpLetterBoxParam> param_;
};

}//namespace Op
}//namespace SHDeploy

#endif