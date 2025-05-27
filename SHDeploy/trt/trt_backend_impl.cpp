#include "trt_backend_impl.h"
#ifdef ENABLE_ENCRYPTION
#include "SHDeploy/common/encryption/include/decrypt.h"
#include "SHDeploy/common/encryption/include/encrypt.h"
#endif

namespace SHDeploy {

Logger TrtLogger = Logger();
bool TrtBackendImpl::StreamInit() {
  return HandleException([&]() {
    stream_ = std::unique_ptr<cudaStream_t, std::function<void(cudaStream_t*)>>(
        new cudaStream_t(), [](cudaStream_t* stream) {
          if (stream) {
            cudaStreamDestroy(*stream);
            delete stream;
          }
        });
    cudaStreamCreate(stream_.get());
    return true;
  });
}
bool TrtBackendImpl::LoadONNX(const std::string& model_path) {
  return HandleException([&]() {
    if(!initLibNvInferPlugins(&TrtLogger, "")){
      SHDERROR << "initLibNvInferPlugins failed" << std::endl;
      return false;
    }
    const auto explicitBatch =
        1U << static_cast<uint32_t>(
            nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    builder_ = std::unique_ptr<nvinfer1::IBuilder>(
        nvinfer1::createInferBuilder(TrtLogger));
    network_ = std::unique_ptr<nvinfer1::INetworkDefinition>(
        builder_->createNetworkV2(1U));
    parser_ = std::unique_ptr<nvonnxparser::IParser>(
        nvonnxparser::createParser(*network_, TrtLogger));
#ifdef ENABLE_ENCRYPTION
    // version compatibility
    if (FILE_POSTFIX(model_path) == ".onnx") {
      parser_->parseFromFile(model_path.c_str(), 2);
    } else {
      std::string decrypted_model_str = encryption::DecryptFromFile(model_path);
      parser_->parse(decrypted_model_str.data(), decrypted_model_str.size());
    }
#else
#endif
    return true;
  });
}

bool TrtBackendImpl::LoadTrt(const std::string& model_path) {
  return HandleException([&]() {
    runtime_ = std::unique_ptr<nvinfer1::IRuntime>(
        nvinfer1::createInferRuntime(TrtLogger));
    initLibNvInferPlugins(&TrtLogger, "");
    // version compatibility
    if (FILE_POSTFIX(model_path) == ".trt") {
      std::ifstream ifile(model_path, std::ios::in | std::ios::binary);
      if (!ifile) {
        SHDASSERT(false, "read serialzed file failed : %s", model_path);
        return false;
      }
      ifile.seekg(0, std::ios::end);
      const int kMdsize = ifile.tellg();
      ifile.clear();
      ifile.seekg(0, std::ios::beg);
      std::vector<char> buf(kMdsize);
      ifile.read(&buf[0], kMdsize);
      ifile.close();
      engine_ = std::shared_ptr<nvinfer1::ICudaEngine>(
          runtime_->deserializeCudaEngine((void*)&buf[0], kMdsize, nullptr));
    } else {
      std::string buf = encryption::DecryptFromFile(model_path);
      size_t kMdsize = buf.size();
      engine_ = std::shared_ptr<nvinfer1::ICudaEngine>(
          runtime_->deserializeCudaEngine((void*)&buf[0], kMdsize, nullptr));
    }
    if (engine_ == nullptr) {
      SHDINFO << "engine deserialize failed, engine_ is nullptr" << std::endl;
      return false; 
    }
    context_ = std::unique_ptr<nvinfer1::IExecutionContext>(
        engine_->createExecutionContext());
    return true;
  });
}

bool TrtBackendImpl::LoadModel(const std::string& model_path) {
  return HandleException([&]() {
    if (FILE_POSTFIX(model_path) == TO_STRING(SHDEPLOY_RAW_MODEL_POSTFIX) ||
        FILE_POSTFIX(model_path) == ".onnx") {
      LoadONNX(model_path);
      BuildEngine();
      SaveTrtSerialized(model_path);
    } else if (FILE_POSTFIX(model_path) ==
                   TO_STRING(SHDEPLOY_T_MODEL_POSTFIX) ||
               FILE_POSTFIX(model_path) == ".trt") {
      if (!LoadTrt(model_path)) {
        SHDWARNING << "load t model failed, will try regenerating t file again"
                   << std::endl;
        std::string base_path = model_path.substr(0, model_path.size() - FILE_POSTFIX(model_path).length());
        std::string model_path;
        if (std::filesystem::exists(base_path +
                                    TO_STRING(SHDEPLOY_RAW_MODEL_POSTFIX))) {
          model_path = base_path + TO_STRING(SHDEPLOY_RAW_MODEL_POSTFIX);
        } else if (std::filesystem::exists(base_path + ".onnx")) {
          model_path = base_path + ".onnx";
        } else {
          SHDERROR << "Can't find model: " << base_path << std::endl;
          return false;
        }
        LoadONNX(model_path);
        BuildEngine();
        SaveTrtSerialized(model_path);
      }
    }
  });
}
bool TrtBackendImpl::BuildEngine() {
  return HandleException([&]() {
    auto config = std::unique_ptr<nvinfer1::IBuilderConfig>(
        builder_->createBuilderConfig());
    config->setPreviewFeature(
        nvinfer1::PreviewFeature::
            kDISABLE_EXTERNAL_TACTIC_SOURCES_FOR_CORE_0805,
        0);
    if (trt_opt_.quant == TrtQuantType::FP16 &&
        !builder_->platformHasFastFp16()) {
      SHDWARNING << "WARN: your platform has no fastFP16, will try to turn to "
                    "TF32 Mode"
                 << std::endl;
      trt_opt_.quant = TrtQuantType::FP32;
    }
    if (trt_opt_.quant == TrtQuantType::FP16) {
      SHDINFO << "Build with FP16 Mode" << std::endl;
      config->setFlag(nvinfer1::BuilderFlag::kFP16);
    } else {
      if (!builder_->platformHasTf32()) {
        SHDWARNING
            << "WARN: your platform has no TF32, will turn to Normal Mode"
            << std::endl;
      } else {
        SHDINFO << "Build with TF32 Mode" << std::endl;
        config->setFlag(nvinfer1::BuilderFlag::kTF32);
      }
    }
    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE,
                                1U << trt_opt_.workspace_size);
    // if (context_) {
    //   context_.reset();
    //   engine_.reset();
    // }
    // // TODO: dynamic batch
    // if (trt_opt_.max_batch_size >= 1) {
    //   builder_->setMaxBatchSize(trt_opt_.max_batch_size);
    // }
    // auto profile = builder_->createOptimizationProfile();
    engine_ = std::shared_ptr<nvinfer1::ICudaEngine>(
        builder_->buildEngineWithConfig(*network_, *config));
    context_ = std::unique_ptr<nvinfer1::IExecutionContext>(
        engine_->createExecutionContext());
    return true;
  });
}

bool TrtBackendImpl::SaveTrtSerialized(const std::string& model_path) {
  return HandleException([&]() {
    auto serialize_model_ = engine_->serialize();
    std::string save_path = model_path;
    const std::string out_trt_file = save_path.replace(
        save_path.size() - FILE_POSTFIX(model_path).size(),
        FILE_POSTFIX(model_path).size(), TO_STRING(SHDEPLOY_T_MODEL_POSTFIX));
    CHMOD_777(out_trt_file.c_str());
    // serialize_model_->data() 转 std::string
    std::string serialize_model_str = std::string(
        (const char*)serialize_model_->data(), serialize_model_->size());
    encryption::EncryptToFile(serialize_model_str, out_trt_file);
    return true;
  });
}

bool TrtBackendImpl::InitIO() {
  return HandleException([&]() {
    input_tensors_.clear();
    output_tensors_.clear();
    auto num_binds = engine_->getNbBindings();
    for (auto i = 0; i < num_binds; i++) {
      std::string name = std::string(engine_->getBindingName(i));
      auto t_dtype = engine_->getBindingDataType(i);
      auto t_dim = engine_->getBindingDimensions(i);
      if (engine_->bindingIsInput(i)) {
        input_tensors_.emplace_back(std::move(TrtTensor(name, t_dim, t_dtype)));
        context_->setInputShape(input_tensors_.back().GetName().c_str(), input_tensors_.back().GetDims());
        context_->setTensorAddress(input_tensors_.back().GetName().c_str(),
        input_tensors_.back().DeviceData());
        SHDINFO << input_tensors_.back().String() << std::endl;
        SHDINFO << engine_->getBindingFormatDesc(i) << std::endl;
      } else {
        output_tensors_.emplace_back(
            std::move(TrtTensor(name, t_dim, t_dtype)));
        context_->setTensorAddress(output_tensors_.back().GetName().c_str(),
        output_tensors_.back().DeviceData());
        SHDINFO << output_tensors_.back().String() << std::endl;
        SHDINFO << engine_->getBindingFormatDesc(i) << std::endl;
      }
    }
    return true;
  });
}

bool TrtBackendImpl::SetUp(const PredictorParam& param) { return false; }

bool TrtBackendImpl::Process(const PredictorInput input) { return false; }

bool TrtBackendImpl::Process(const BatchPredictorInput batch_input) {
  return false;
}

bool TrtBackendImpl::GetRes(ClsPredictorOutput& res) { return false; }

bool TrtBackendImpl::GetRes(SegPredictorOutput& res) { return false; }

bool TrtBackendImpl::GetRes(DetPredictorOutput& res) { return false; }

bool TrtBackendImpl::GetRes(InsSegPredictiorOutput& res) { return false; }

bool TrtBackendImpl::GetRes(OBBPredictorOutput& res) {
  return false;
}

bool TrtBackendImpl::GetBatchRes(std::vector<ClsPredictorOutput>& res) {
  return false;
}
bool TrtBackendImpl::GetBatchRes(std::vector<SegPredictorOutput>& res) {
  return false;
}
bool TrtBackendImpl::GetBatchRes(std::vector<DetPredictorOutput>& res) {
  return false;
}
bool TrtBackendImpl::GetBatchRes(std::vector<InsSegPredictiorOutput>& res) {
  return false;
}
TrtBackendImpl::~TrtBackendImpl() = default;
}  // namespace SHDeploy