#ifndef TRT_BACKEND_IMPL_H
#define TRT_BACKEND_IMPL_H
#include "common/common.h"
#include "common/trt_option.h"
namespace SHDeploy {

class Logger : public nvinfer1::ILogger {
  void log(nvinfer1::ILogger::Severity severity,
           const char* msg) noexcept override {
    if (severity == nvinfer1::ILogger::Severity::kERROR ||
        severity == nvinfer1::ILogger::Severity::kINTERNAL_ERROR) {
      SHDERROR << msg << std::endl;
    }
  };
};

// static auto StreamDeleter = [](cudaStream_t* pStream) {
//   if (pStream) {
//     static_cast<void>(cudaStreamDestroy(*pStream));
//     delete pStream;
//   }
// };
extern Logger TrtLogger;

class TrtBackendImpl {
 public:
  virtual ~TrtBackendImpl();
  virtual bool StreamInit();
  virtual bool LoadONNX(const std::string& model_path);
  virtual bool LoadTrt(const std::string& model_path);
  virtual bool LoadModel(const std::string& model_path);
  virtual bool BuildEngine();
  virtual bool SaveTrtSerialized(const std::string& model_path);
  virtual bool InitIO();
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

 protected:
  TrtOption trt_opt_;
  std::vector<TrtTensor> input_tensors_;
  std::vector<TrtTensor> output_tensors_;
  std::unique_ptr<nvonnxparser::IParser> parser_;
  std::unique_ptr<nvinfer1::IBuilder> builder_;
  std::unique_ptr<nvinfer1::INetworkDefinition> network_;
  std::unique_ptr<nvinfer1::IBuilderConfig> config_;
  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::shared_ptr<nvinfer1::ICudaEngine> engine_;
  std::shared_ptr<nvinfer1::IExecutionContext> context_;
  std::unique_ptr<cudaStream_t, std::function<void(cudaStream_t*)>> stream_;
};

class TrtModelFactory {
 public:
  static TrtModelFactory* GetInstance() {
    static TrtModelFactory instance;
    return &instance;
  }
  int RegisterTrtModel(std::string name,
                       std::function<TrtBackendImpl*()> func) {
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
    return nullptr;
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