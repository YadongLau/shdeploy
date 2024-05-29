#ifndef SHDEPLOY_TRT_BACKEND_IMPL_H
#define SHDEPLOY_TRT_BACKEND_IMPL_H
#include "common/common.h"

namespace SHDeploy {

class Logger : public nvinfer1::ILogger {
  void log(nvinfer1::ILogger::Severity severity,
           const char* msg) noexcept override {
    if (severity == nvinfer1::ILogger::Severity::kINTERNAL_ERROR) {
      SHDERROR << msg;
    } else if (severity == nvinfer1::ILogger::Severity::kWARNING) {
      SHDWARNING << msg;
    }
  };
};
extern Logger pxNvLogger;

class TrtBackendImpl {
 public:
  virtual bool LoadRaw(const std::string& model_path);
  virtual bool LoadEff(const std::string& model_path);
  virtual bool BuildEngine(const int workspace_size, bool fp16);
  virtual bool SaveTrtSerialized(const std::string& model_path);
  virtual bool SetUp(const PredictorParam& param);
  virtual bool Process(const PredictorInput input);
  virtual bool Process(const BatchPredictorInput batch_input);
  virtual bool GetRes(ClsPredictorOutput& res);
  virtual bool GetRes(SegPredictorOutput& res);
  virtual bool GetRes(DetPredictorOutput& res);
  virtual bool GetRes(InsSegPredictiorOutput& res);
  virtual bool GetBatchRes(std::vector<ClsPredictorOutput>& res);
  virtual bool GetBatchRes(std::vector<SegPredictorOutput>& res);
  virtual bool GetBatchRes(std::vector<DetPredictorOutput>& res);
  virtual bool GetBatchRes(std::vector<InsSegPredictiorOutput>& res);

  virtual ~TrtBackendImpl();

 protected:
  PredictorParam predictor_param_;
  std::vector<nvinfer1::IRuntime*> runtime_;
  std::vector<nvinfer1::IBuilder*> builder_;
  std::vector<nvinfer1::INetworkDefinition*> network_;
  std::vector<nvonnxparser::IParser*> parser_;
  std::vector<nvinfer1::IBuilderConfig*> config_;
  std::vector<nvinfer1::ICudaEngine*> engine_;
  std::vector<nvinfer1::IHostMemory*> serialize_model_;
};

class TrtModelFactory {
 public:
  static TrtModelFactory* GetInstance() {
    static TrtModelFactory instance;
    return &instance;
  }
  int RegisterTrtModel(std::string name,
                       std::function<TrtBackendImpl*()> func) {
    SHDINFO << "REGISTER : " << name;
    m_models_[name] = func;
    return 0;
  }
  TrtBackendImpl* CreateTrtModel(std::string name) {
    if (m_models_.find(name) != m_models_.end()) {
      auto func = m_models_[name];
      if (func) {
        return func();
      }
    }
    return NULL;
  }

 private:
  TrtModelFactory() = default;
  TrtModelFactory(const TrtModelFactory&) = delete;
  TrtModelFactory(TrtModelFactory&&) = delete;
  std::unordered_map<std::string, std::function<TrtBackendImpl*()>> m_models_;
};
#define REGISTER_TRTMODEL(NAME, CLASS)                             \
  TrtBackendImpl* Create##CLASS##Product() { return new CLASS(); } \
  int CLASS##TrtModelRegistered =                                  \
      (TrtModelFactory::GetInstance())                             \
          ->RegisterTrtModel(NAME, Create##CLASS##Product)

}  // namespace SHDeploy
#endif  // SHDEPLOY_TRT_BACKEND_IMPL_H