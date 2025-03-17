#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "SHDeploy/common/encryption/include/decrypt.h"
#include "SHDeploy/common/encryption/include/encrypt.h"
namespace SHDeploy {
namespace encryption {

namespace py = pybind11;

PYBIND11_MODULE(SHDeployEncryption, m) {
  m.def("encrypt", [](const std::string& input) { return Encrypt(input); });
  m.def("decrypt", [](const std::string& cipher) { return Decrypt(cipher); });
  m.def("encrypt_bytes", [](py::bytes input) { 
      std::string input_str = static_cast<std::string>(input);
      std::vector<std::string> res = Encrypt(input_str);
      std::vector<py::bytes> res_bytes;
      for (const auto& item : res) {
        res_bytes.push_back(py::bytes(item));
      }
      return res_bytes;
  });
  m.def("decrypt_bytes", [](py::bytes cipher) { 
      std::string cipher_str = static_cast<std::string>(cipher);
      std::string result = Decrypt(cipher_str);
      return py::bytes(result); 
  });
  // m.def("generate_key", []() { return GenerateRandomKey(); });
  m.def("version", []() { return "0.0.1"; });
}

}  // namespace encryption
}  // namespace SHDeploy