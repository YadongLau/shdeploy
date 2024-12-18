#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "SHDeploy/common/encryption/include/decrypt.h"
#include "SHDeploy/common/encryption/include/encrypt.h"
namespace SHDeploy {
namespace encryption {

PYBIND11_MODULE(SHDeployEncryption, m) {
  m.def("encrypt", [](const std::string& input) { return Encrypt(input); });
  m.def("decrypt", [](const std::string& cipher) { return Decrypt(cipher); });
  // m.def("generate_key", []() { return GenerateRandomKey(); });
  m.def("version", []() { return "0.0.1"; });
}

}  // namespace encryption
}  // namespace SHDeploy