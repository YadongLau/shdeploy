#ifndef OV_BACKEND_IMPL_H
#define OV_BACKEND_IMPL_H
#include "common/common.h"
#include "common/ov_option.h"
namespace SHDeploy {
class OVBackendImpl {
 public:
  static ov::Core core_;
  virtual bool LoadONNX(const std::string& model_path);
  virtual bool InitPreprocess(const std::vector<float>& means,
                              const std::vector<float>& stds);
  virtual bool InitProperties();
  virtual bool InitIO();
  virtual bool SetUp(const PredictorParam& param);
  virtual bool Process(const PredictorInput input);
  virtual bool Process(const BatchPredictorInput batch_input);
  virtual bool GetRes(ClsPredictorOutput& res);
  virtual bool GetRes(SegPredictorOutput& res);
  virtual bool GetRes(DetPredictorOutput& res);
  virtual bool GetRes(InsSegPredictiorOutput& res);
  virtual bool GetRes(OBBPredictorOutput& res);
  virtual bool GetBatchRes(std::vector<ClsPredictorOutput>& res);
  virtual bool GetBatchRes(std::vector<SegPredictorOutput>& res);
  virtual bool GetBatchRes(std::vector<DetPredictorOutput>& res);
  virtual bool GetBatchRes(std::vector<InsSegPredictiorOutput>& res);

  virtual ~OVBackendImpl();

 protected:
  OVOption ov_opt_;
  ov::AnyMap properties_;
  std::shared_ptr<ov::Model> raw_model_;
  ov::CompiledModel compiled_model_;
  ov::InferRequest request_;
  std::vector<OVTensor> input_tensors_;
  std::vector<OVTensor> output_tensors_;
};
class OVModelFactory {
 public:
  static OVModelFactory* GetInstance() {
    static OVModelFactory instance;
    return &instance;
  }
  int RegisterOVModel(std::string name, std::function<OVBackendImpl*()> func) {
    m_models_[name] = func;
    return 0;
  }
  OVBackendImpl* CreateOVModel(std::string name) {
    if (m_models_.find(name) != m_models_.end()) {
      auto func = m_models_[name];
      if (func) {
        return func();
      }
    }
    return nullptr;
  }

 private:
  OVModelFactory() = default;
  OVModelFactory(const OVModelFactory&) = delete;
  OVModelFactory(OVModelFactory&&) = delete;
  std::unordered_map<std::string, std::function<OVBackendImpl*()>> m_models_;
};
#define REGISTER_OVMODEL(NAME, CLASS)                             \
  OVBackendImpl* Create##CLASS##Product() { return new CLASS(); } \
  int CLASS##OVModelRegistered =                                  \
      (OVModelFactory::GetInstance())                             \
          ->RegisterOVModel(NAME, Create##CLASS##Product)
}  // namespace SHDeploy
#endif  // SHDEPLOY_OV_BACKEND_IMPL_H