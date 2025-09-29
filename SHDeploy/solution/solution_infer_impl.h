#ifndef SOLUTION_INFER_IMPL_H
#define SOLUTION_INFER_IMPL_H
#include "SHDeploy/common/common.h"

namespace SHDeploy {
namespace Solution { 

class SolutionInferImpl  {
 public:
  SolutionInferImpl();
  ~SolutionInferImpl();
  virtual bool SetUp(const PredictorParam& param);
  virtual bool Process(const PredictorInput input);
  virtual bool Process(const BatchPredictorInput batch_input);
  virtual bool GetRes(CustomPredictorOutput& res);
  virtual bool GetBatchRes(std::vector<CustomPredictorOutput>& res);
};

class SolutionModelFactory {
 public:
  static SolutionModelFactory* GetInstance() {
    static SolutionModelFactory instance;
    return &instance;
  }
  int RegisterSolutionModel(std::string name,
                       std::function<SolutionInferImpl*()> func) {
    m_models_[name] = func;
    return 0;
  }
  SolutionInferImpl* CreateSolutionModel(std::string name) {
    if (m_models_.find(name) != m_models_.end()) {
      auto func = m_models_[name];
      if (func) {
        return func();
      }
    }
    return nullptr;
  }

 private:
  SolutionModelFactory() = default;
  SolutionModelFactory(const SolutionModelFactory&) = delete;
  SolutionModelFactory(SolutionModelFactory&&) = delete;
  std::unordered_map<std::string, std::function<SolutionInferImpl*()>> m_models_;
};
#define REGISTER_SOLUTIONMODEL(NAME, CLASS)                             \
  SolutionInferImpl* Create##CLASS##Product() { return new CLASS(); } \
  int CLASS##SolutionModelRegistered =                                  \
      (SolutionModelFactory::GetInstance())                             \
          ->RegisterSolutionModel(NAME, Create##CLASS##Product)
}// namespace Solution
}// namespace SHDeploy







#endif

