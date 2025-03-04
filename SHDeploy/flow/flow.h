#ifndef SHDEPLOY_FLOW_H
#define SHDEPLOY_FLOW_H
#include <taskflow/taskflow.hpp>
#include <vector>
#include <unordered_map>
#include <map>
#include <memory>
#include <yaml-cpp/yaml.h>
#include <any>
#include <variant>
#include <typeindex>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <mutex>
namespace SHDeploy {
std::unordered_map<std::string, std::type_index> TYPEMAPPING = {
    {"class std::basic_string<char,struct std::char_traits<char>,class std::allocator<char> >", std::type_index(typeid(std::string))},
    {"class cv::Mat", std::type_index(typeid(cv::Mat))},
    {"int", std::type_index(typeid(int))},
    {"float", std::type_index(typeid(float))},
    {"double", std::type_index(typeid(double))},
    {"bool", std::type_index(typeid(bool))},
    {"const std::string", std::type_index(typeid(const std::string))},
    {"const int", std::type_index(typeid(const int))},
    {"const float", std::type_index(typeid(const float))},
    {"const double", std::type_index(typeid(const double))},
    {"const bool", std::type_index(typeid(const bool))},

};

class DataBoard {
public:
    DataBoard(){
        type_map_ = std::unordered_map<std::string, std::type_index>();
        data_map_ = std::unordered_map<std::string, std::any>();
        binding_map_ = std::unordered_map<std::string, std::string>();
        const_keys_ = std::vector<std::string>();
    }
    template <typename T>
    void Set(const std::string& key, T&value) {
        data_map_[key] = std::make_any<T>(value);
        type_map_.insert({key, std::type_index(typeid(T))});
    }
    template <typename T>
    std::enable_if_t<std::is_const_v<T>, void>  Set(const std::string& key, const T& value) {
        data_map_[key] = std::make_any<T>(value);
        type_map_.insert({key, std::type_index(typeid(T))});
        const_keys_.push_back(key);
    }
    template <typename T>
    void SetPtr(const std::string& key, std::shared_ptr<T> value) {
        data_map_[key] = value;
        type_map_.insert({key, std::type_index(typeid(std::shared_ptr<T>))});
    }
    template <typename T>
    T& Get(const std::string& key) {
        if(!Contains(key)) {
            throw std::runtime_error("Invalid key: " + key);
        }
        if(binding_map_.find(key) != binding_map_.end()) {
            std::string target = binding_map_.at(key);
            return std::any_cast<T&>(data_map_.at(target));
        }
        if(data_map_.find(key) != data_map_.end()) {
            return std::any_cast<T&>(data_map_.at(key));
        }
        throw std::runtime_error("Invalid key: " + key);
    }
    template <typename T>
    const T& Get(const std::string& key) const {
        if(!Contains(key)) {
            throw std::runtime_error("Invalid key: " + key);
        }
        if(binding_map_.find(key) != binding_map_.end()) {
            std::string target = binding_map_.at(key);
            return std::any_cast<T&>(data_map_.at(target));
        }
        if(data_map_.find(key) != data_map_.end()) {
            return std::any_cast<T&>(data_map_.at(key));
        }
        throw std::runtime_error("Invalid key: " + key);
    }
    template <typename T>
    std::shared_ptr<T> GetPtr(const std::string& key) {
        if(!Contains(key)) {
            throw std::runtime_error("Invalid key: " + key);
        }
        if(binding_map_.find(key) != binding_map_.end()) {
            std::string target = binding_map_.at(key);
            return std::any_cast<std::shared_ptr<T>>(data_map_.at(target));
        }
        if(data_map_.find(key) != data_map_.end()) {
            return std::any_cast<std::shared_ptr<T>>(data_map_.at(key));
        }
        throw std::runtime_error("Invalid key: " + key);
    }
    template <typename T>
    std::shared_ptr<const T> GetPtr(const std::string& key) const {
        if (!Contains(key)) {
            throw std::runtime_error("Invalid key: " + key);
        }
        if(binding_map_.find(key) != binding_map_.end()) {
            std::string target = binding_map_.at(key);
            return std::any_cast<std::shared_ptr<T>>(data_map_.at(target));
        }
        if(data_map_.find(key) != data_map_.end()) {
            return std::any_cast<std::shared_ptr<T>>(data_map_.at(key));
        }
        throw std::runtime_error("Invalid key: " + key);
    }
    bool Binding(const std::string& src, const std::string& target) {
        // src不在binding_map_中
        if(binding_map_.find(src) == binding_map_.end()) {
            binding_map_.insert({src, target});
        }else{
            binding_map_.at(src) = target;
        }
    }
    bool Contains(const std::string& key) const {
        if(binding_map_.find(key) != binding_map_.end()) {
            std::string target = binding_map_.at(key);
            return data_map_.find(target) != data_map_.end();
        }
    }
    void Remove(const std::string& key) {
        data_map_.erase(key);
        type_map_.erase(key);
    }
    void Clear() {
        data_map_.clear();
        type_map_.clear();
    }
    
    std::vector<std::string> GetAllKeys() const {
        std::vector<std::string> keys;
        keys.reserve(data_map_.size());
        for (const auto& pair : data_map_) {
            keys.push_back(pair.first);
        }
        return keys;
    }

    std::unordered_map<std::string, std::string> GetBindingMap() const {
        return binding_map_;
    }

    std::string GetTypeName(const std::string& key) const {
        if (!Contains(key)) return "not_found";
        return type_map_.at(key).name();
    }
    
    size_t Size() const {
        return data_map_.size();
    }
    
    bool Empty() const {
        return data_map_.empty();
    }
    
    YAML::Node SerializeToYaml() const {
        YAML::Node node;
        // binding_map info 
        for (const auto& pair : binding_map_) {
            node["binding_map"][pair.first] = pair.second;
        }
        // data_map info for const value
        for (const auto& pair : data_map_) {
            if(std::find(const_keys_.begin(), const_keys_.end(), pair.first) != const_keys_.end()) {
                continue;
            }
            if(pair.second.type() == typeid(const std::string)) {
                node["data_map"][pair.first] = std::any_cast<const std::string&>(pair.second);
            }else if(pair.second.type() == typeid(const int)) {
                node["data_map"][pair.first] = std::any_cast<const int&>(pair.second);
            }else if(pair.second.type() == typeid(const float)) {
                node["data_map"][pair.first] = std::any_cast<const float&>(pair.second);
            }else if(pair.second.type() == typeid(const double)) {
                node["data_map"][pair.first] = std::any_cast<const double&>(pair.second);
            }else if(pair.second.type() == typeid(const bool)) {
                node["data_map"][pair.first] = std::any_cast<const bool&>(pair.second);
            }else{
                std::cout << "Unsupported type: " << pair.second.type().name() << std::endl;
            }
        }
        // type_map info
        for (const auto& pair : type_map_) {
            node["type_map"][pair.first] = pair.second.name();
        }
        // const_keys info
        for (const auto& key : const_keys_) {
            node["const_keys"][key] = true;
            std::type_index val_type = type_map_.at(key);
            if(val_type == std::type_index(typeid(const std::string))) {
                node["const_values"][key] = std::any_cast<const std::string&>(data_map_.at(key));
            }else if(val_type == std::type_index(typeid(const int))) {
                node["const_values"][key] = std::any_cast<const int&>(data_map_.at(key));
            }else if(val_type == std::type_index(typeid(const float))) {
                node["const_values"][key] = std::any_cast<const float&>(data_map_.at(key));
            }else if(val_type == std::type_index(typeid(const double))) {
                node["const_values"][key] = std::any_cast<const double&>(data_map_.at(key));
            }else if(val_type == std::type_index(typeid(const bool))) {
                node["const_values"][key] = std::any_cast<const bool&>(data_map_.at(key));
            }else{
                std::cout << "Unsupported type: " << val_type.name() << std::endl;
            }
        }

        return node;
    }
    void DeserializeFromYaml(const YAML::Node& yaml) {
        binding_map_ = yaml["binding_map"].as<std::unordered_map<std::string, std::string>>();
        //type_map_
        for (const auto& pair : yaml["type_map"]) {
            type_map_.insert({pair.first.as<std::string>(), TYPEMAPPING.at(pair.second.as<std::string>())});

        }
        //data_map_
        for (const auto& pair : yaml["data_map"]) {
            // load const value query from type_map_
            std::string val_name = pair.first.as<std::string>();
            std::type_index val_type = type_map_.at(val_name);
            if(val_type == std::type_index(typeid(const std::string))) {
                data_map_[val_name] = pair.second.as<std::string>();
            }else if(val_type == std::type_index(typeid(const int))) {
                data_map_[val_name] = pair.second.as<int>();
            }else if(val_type == std::type_index(typeid(const float))) {
                data_map_[val_name] = pair.second.as<float>();
            }else if(val_type == std::type_index(typeid(const double))) {
                data_map_[val_name] = pair.second.as<double>();
            }else if(val_type == std::type_index(typeid(const bool))) {
                data_map_[val_name] = pair.second.as<bool>();
            }else{
                std::cout << "Unsupported type: " << val_type.name() << std::endl;
            }
        }
        // const_keys_
        for (const auto& pair : yaml["const_keys"]) {
            const_keys_.push_back(pair.first.as<std::string>());
        }
        // const_values_
        for (const auto& pair : yaml["const_values"]) {
            std::string val_name = pair.first.as<std::string>();
            std::type_index val_type = type_map_.at(val_name);
            if(val_type == std::type_index(typeid(const std::string))) {
                data_map_[val_name] = pair.second.as<std::string>();
            }else if(val_type == std::type_index(typeid(const int))) {
                data_map_[val_name] = pair.second.as<int>();
            }else if(val_type == std::type_index(typeid(const float))) {
                data_map_[val_name] = pair.second.as<float>();
            }else if(val_type == std::type_index(typeid(const double))) {
                data_map_[val_name] = pair.second.as<double>();
            }else if(val_type == std::type_index(typeid(const bool))) {
                data_map_[val_name] = pair.second.as<bool>();
            }else{
                std::cout << "Unsupported type: " << val_type.name() << std::endl;
            }
        }
    }
private:
    std::unordered_map<std::string, std::string> binding_map_; // src -> target
    std::unordered_map<std::string, std::any> data_map_;
    std::vector<std::string> const_keys_; // record const value keys
    std::unordered_map<std::string, std::type_index> type_map_;
};

class Module {
public:
    virtual ~Module() = default;
    virtual bool Execute(DataBoard& data) = 0;
    virtual std::string GetName() = 0;
    virtual std::vector<std::string> GetInputKeys() const = 0;
    virtual std::vector<std::string> GetOutputKeys() const = 0;
    virtual std::vector<std::string> GetParamKeys() const = 0;
    virtual std::string GetId() const = 0;
    virtual std::string GetName() const = 0;


protected:
    std::string name_ = "UN_KNOWN";
    std::string id_;  
    std::map<std::string, std::type_index> params_;
    std::map<std::string, std::type_index> input_type_map_;
    std::map<std::string, std::type_index> output_type_map_;
};

class BaseModule : public Module {
public:
    BaseModule() {
        // lock & generate unique id
        static std::mutex id_mutex;
        std::lock_guard<std::mutex> lock(id_mutex);
        static size_t id_counter = 0;
        id_ = std::to_string(id_counter++);
    }
    virtual std::string GetName() override {
        return name_;
    }
    template <typename T>
    void DefineInput(const std::string& key) {
        input_type_map_.insert({GetId() + "_" + key, std::type_index(typeid(T))});
    }
    template <typename T>
    void DefineOutput(const std::string& key) {
        output_type_map_.insert({GetId() + "_" + key, std::type_index(typeid(T))});
    }
    template <typename T>
    void DefineParam(const std::string& key) {
        params_.insert({GetId() + "_" + key, std::type_index(typeid(T))});
    }
    bool ValidateInputs(const DataBoard& data) const {
        for (const auto& input : input_type_map_) {
            if (!data.Contains(input.first)) {
                std::cerr << "Module " << name_ << " error: Required input '" 
                          << input.first << "' not found" << std::endl;
                return false;
            }
        }
        return true;
    }
    bool ValidateParams(const DataBoard& data) const {
        for (const auto& param : params_) {
            if (!data.Contains(param.first)) {
                std::cerr << "Module " << name_ << " error: Required param '" 
                          << param.first << "' not found" << std::endl;
                return false;
            }
        }
        return true;
    }
    virtual bool Execute(DataBoard& data) = 0;
    std::vector<std::string> GetInputKeys() const {
        std::vector<std::string> keys;
        for (const auto& input : input_type_map_) {
            keys.push_back(input.first);
        }
        return keys;
    }
    std::vector<std::string> GetOutputKeys() const {
        std::vector<std::string> keys;
        for (const auto& output : output_type_map_) {
            keys.push_back(output.first);
        }
        return keys;
    }
    std::vector<std::string> GetParamKeys() const {
        std::vector<std::string> keys;
        for (const auto& param : params_) {
            keys.push_back(param.first);
        }
        return keys;
    }
    std::string ModuleInfo() const {
        std::string info = "Module: \n" + name_ + "(" + id_ + ")\n";
        info += "Inputs: \n";
        for (const auto& input : input_type_map_) {
            info += input.first + ": " + input.second.name() + " \n";
        }
        info += "Params: \n";
        for (const auto& param : params_) {
            info += param.first + ": " + param.second.name() + " \n";
        }
        info += "Outputs: \n";
        for (const auto& output : output_type_map_) {
            info += output.first + ": " + output.second.name() + " \n";
        }
        return info;
    }
    virtual std::string GetId() const override {
        return id_;
    }
    virtual std::string GetName() const override {
        return name_;
    }
    //序列化为YAML::Node    
    virtual YAML::Node SerializeToYaml() const{
        YAML::Node node;
        node["id"] = id_;
        node["name"] = name_;
        // 序列化input_type_map_
        for (const auto& input : input_type_map_) {
            node["inputs"][input.first] = input.second.name();
        }
        // 序列化params_
        for (const auto& param : params_) {
            node["params"][param.first] = param.second.name();
        }
        // 序列化output_type_map_
        for (const auto& output : output_type_map_) {
            node["outputs"][output.first] = output.second.name();
        }
        return node;
    }
    //从YAML::Node反序列化
    virtual void DeserializeFromYaml(const YAML::Node& yaml){

        id_ = yaml["id"].as<std::string>();
        name_ = yaml["name"].as<std::string>();
        input_type_map_.clear();
        params_.clear();
        output_type_map_.clear();
        
        for (const auto& input : yaml["inputs"]) {
            input_type_map_.insert({input.first.as<std::string>(), TYPEMAPPING.at(input.second.as<std::string>())});
        }
        for (const auto& param : yaml["params"]) { 
            params_.insert({param.first.as<std::string>(), TYPEMAPPING.at(param.second.as<std::string>())});
        }
        for (const auto& output : yaml["outputs"]) {
            output_type_map_.insert({output.first.as<std::string>(), TYPEMAPPING.at(output.second.as<std::string>())});
        }
    }
};

// class ImageLoad : public BaseModule {                
// public:
//     ImageLoad() {
//         name_ = "ImageLoad";
//         DefineInput<std::string>("image_path");
//         DefineOutput<cv::Mat>("image");
//         /**
//          * input:
//          *  - image_path
//          * output:
//          *  - image
//          */
//     }
//     bool Execute(DataBoard& data) override {
//         std::string image_path = data.Get<std::string>(GetInputKeys()[0]);
//         cv::Mat image = cv::imread(image_path);
//         data.Set(GetOutputKeys()[0], image);
//         return true;
//     }
// };

// class ImageResize : public BaseModule {
// public:
//     ImageResize() {
//         name_ = "ImageResize";
//         DefineInput<cv::Mat>("image");
//         DefineParam<int>("width");
//         DefineParam<int>("height");
//         DefineOutput<cv::Mat>("out_image");
//         /**
//          * input:
//          *  - image
//          * param:
//          *  - width
//          *  - height
//          * output:
//          *  - out_image
//          */
//     }
//     bool Execute(DataBoard& data) override {
//         auto bind_map = data.GetBindingMap();
//         cv::Mat image = data.Get<cv::Mat>(GetInputKeys()[0]);
//         cv::Mat resized;
//         cv::resize(image, resized, cv::Size(data.Get<int>(GetParamKeys()[0]), data.Get<int>(GetParamKeys()[1])));
//         data.Set(GetOutputKeys()[0], resized);
//         return true;
//     }
// };

class ModuleFactory {
 public:
  static ModuleFactory* GetInstance() {
    static ModuleFactory instance;
    return &instance;
  }
  int RegisterModule(std::string name,
                       std::function<std::shared_ptr<BaseModule>()> func) {
    m_models_[name] = func;
    return 0;
  }
  std::shared_ptr<BaseModule> CreateModule(std::string name) {
    if (m_models_.find(name) != m_models_.end()) {
      auto func = m_models_[name];
      if (func) {
        return func();
      }
    }
    return nullptr;
  }

 private:
  ModuleFactory() = default;
  ModuleFactory(const ModuleFactory&) = delete;
  ModuleFactory(ModuleFactory&&) = delete;
  std::unordered_map<std::string, std::function<std::shared_ptr<BaseModule>()>> m_models_;
};
#define REGISTER_MODULE(NAME, CLASS)                             \
  std::shared_ptr<BaseModule> Create##CLASS##Product() { return std::make_shared<CLASS>(); } \
  int CLASS##ModuleRegistered =                                  \
      (ModuleFactory::GetInstance())                             \
          ->RegisterModule(NAME, Create##CLASS##Product)

// REGISTER_MODULE("ImageLoad", ImageLoad);
// REGISTER_MODULE("ImageResize", ImageResize);

/*
* TaskFlowPipeline 用于描述和管理TaskFlow的pipeline
  1. 支持从yaml配置文件序列化与反序列化
*/
class TaskFlowPipeline {    
public:
    ~TaskFlowPipeline()=default;
    TaskFlowPipeline(){
        data_ = std::make_shared<DataBoard>();
        id2module_map_ = std::unordered_map<std::string, std::shared_ptr<BaseModule>>();
        id2task_map_ = std::unordered_map<std::string, std::shared_ptr<tf::Task>>();
        connect_map_ = std::unordered_map<std::string, std::string>();
    }
    void SerializeToYaml(const std::string& save_path){
        YAML::Node node;
        // modules
        for (const auto& module : id2module_map_) {
            node["modules"].push_back(module.second->SerializeToYaml());
        }
        // data_board
        node["data_board"] = data_->SerializeToYaml();
        // connect
        for (const auto& connect : connect_map_) {
            node["connect"][connect.first] = connect.second;
        }
        // save to file
        std::ofstream fout(save_path);
        fout << node;
        fout.close();
    }
    void DeserializeFromYaml(const std::string& yaml_path){
        YAML::Node node = YAML::LoadFile(yaml_path);
        if (!node["data_board"] || !node["modules"]) {
            throw std::runtime_error("Invalid YAML format: missing data_board or modules");
        }
        data_->DeserializeFromYaml(node["data_board"]);
        // deserialize modules
        for (const auto& module : node["modules"]) {
            std::string module_name = module["name"].as<std::string>();
            std::string module_id = module["id"].as<std::string>();
            id2module_map_[module_id] = ModuleFactory::GetInstance()->CreateModule(module_name);
            id2task_map_[module_id] = std::make_shared<tf::Task>(taskflow_.emplace([this, module_id](){
                id2module_map_[module_id]->Execute(*data_);
            }).name(module_id));
        }
        // deserialize connect
        for (const auto& connect : node["connect"]) {
            std::string from = connect.first.as<std::string>();
            std::string to = connect.second.as<std::string>();
            connect_map_[from] = to;
            id2task_map_[from]->precede(*id2task_map_[to]);
        }
        taskflow_.dump(std::cout);
    }
    void Run(){
        try{
        executor_.run(taskflow_).wait();
        }catch(const std::exception& e){
            std::cerr << "Error: " << e.what() << std::endl;
        }
    }
private:
    std::shared_ptr<DataBoard> data_;
    tf::Taskflow taskflow_;
    tf::Executor executor_;
    std::unordered_map<std::string, std::shared_ptr<BaseModule>> id2module_map_; // id -> module
    std::unordered_map<std::string, std::shared_ptr<tf::Task>> id2task_map_; // id -> task
    std::unordered_map<std::string, std::string> connect_map_; // from -> to
};

} // namespace SHDeploy
#endif // SHDEPLOY_FLOW_H
