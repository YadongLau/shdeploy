#ifndef SOLUTION_INFER_H
#define SOLUTION_INFER_H
#include "SHDeploy/shdeploy_infer_impl.h"
#include <memory>
namespace SHDeploy {
namespace Solution {

class SolutionInfer : public SHDeployInferImpl {
 public:
  SolutionInfer();
  SolutionInfer(const std::string& modelName);
  ~SolutionInfer();
  bool SetUp(const PredictorParam& param);
  bool Process(const PredictorInput input);
  bool Process(const BatchPredictorInput batch_input);
  bool GetRes(CustomPredictorOutput& res);
  bool GetBatchRes(std::vector<CustomPredictorOutput>& res);
 private:
  class SolutionInferImpl_;
  std::unique_ptr<SolutionInferImpl_> impl_;
  mutable std::mutex mutex_;
};


}
}

#endif

