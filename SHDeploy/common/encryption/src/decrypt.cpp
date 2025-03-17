//   Copyright (c) 2022 PaddlePaddle Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#include "SHDeploy/common/encryption/include/decrypt.h"

#include <string.h>

#include <algorithm>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <string>

#include "SHDeploy/common/encryption/include/decrypt.h"
#include "SHDeploy/common/encryption/include/model_code.h"
#include "SHDeploy/common/encryption/util/include/constant/constant_model.h"
#include "SHDeploy/common/encryption/util/include/crypto/aes_gcm.h"
#include "SHDeploy/common/encryption/util/include/crypto/base64.h"
#include "SHDeploy/common/encryption/util/include/io_utils.h"
#include "SHDeploy/common/encryption/util/include/system_utils.h"
#include "SHDeploy/common/log.h"

namespace SHDeploy {

namespace encryption {

/**
 * 0 - encrypted
 * 1 - unencrypt
 */
int CheckStreamEncrypted(std::istream& cipher_stream) {
  return util::SystemUtils::check_file_encrypted(cipher_stream);
}

int DecryptStream(std::istream& cipher_stream, std::ostream& plain_stream,
                  const std::string& key_base64) {
  int ret = CheckStreamEncrypted(cipher_stream);
  if (ret != CODE_OK) {
    SHDERROR << "check file encrypted failed, code: " << ret << std::endl;
    return ret;
  }

  std::string key_str = baidu::base::base64::base64_decode(key_base64.c_str());

  int ret_check = util::SystemUtils::check_key_match(key_str, cipher_stream);
  if (ret_check != CODE_OK) {
    SHDERROR << "check key failed in decrypt_file, code: " << ret_check
             << std::endl;
    return CODE_KEY_NOT_MATCH;
  }

  std::string aes_key = key_str.substr(0, AES_GCM_KEY_LENGTH);
  std::string aes_iv = key_str.substr(16, AES_GCM_IV_LENGTH);

  cipher_stream.seekg(0, std::ios::beg);
  cipher_stream.seekg(0, std::ios::end);
  int data_len = cipher_stream.tellg();
  cipher_stream.seekg(0, std::ios::beg);
  size_t pos =
      constant::MAGIC_NUMBER_LEN + constant::VERSION_LEN + constant::TAG_LEN;

  size_t cipher_len = data_len - pos;
  std::unique_ptr<unsigned char[]> model_cipher(new unsigned char[cipher_len]);
  cipher_stream.seekg(pos);  // skip header
  cipher_stream.read(reinterpret_cast<char*>(model_cipher.get()), cipher_len);

  size_t plain_len = data_len - AES_GCM_TAG_LENGTH - pos;
  std::unique_ptr<unsigned char[]> model_plain(new unsigned char[plain_len]);

  int ret_decrypt_file = util::crypto::AesGcm::decrypt_aes_gcm(
      model_cipher.get(), cipher_len,
      reinterpret_cast<const unsigned char*>(aes_key.c_str()),
      reinterpret_cast<const unsigned char*>(aes_iv.c_str()), model_plain.get(),
      reinterpret_cast<int&>(plain_len));

  if (ret_decrypt_file != CODE_OK) {
    SHDERROR << "[M]decrypt file failed, decrypt ret = " << ret_decrypt_file
             << std::endl;
    return ret_decrypt_file;
  }

  plain_stream.write(reinterpret_cast<const char*>(model_plain.get()),
                     plain_len);

  return CODE_OK;
}

std::string Decrypt(const std::string& cipher, const std::string& key) {
  const std::string real_key = "Sv2YnVJkNx02do1NFIlGT0ndoY/HUxPS8yBg7c4ajsc=";
  std::string input = baidu::base::base64::base64_decode(cipher); 
  std::istringstream isst_cipher(input);
  std::ostringstream osst_plain;
  int ret = DecryptStream(isst_cipher, osst_plain, real_key);
  if (ret != 0) {
    SHDERROR << ret << ", Failed decrypt " << std::endl;
    return "";
  }
  return osst_plain.str();
}

SHDEPLOY_DECL std::string DecryptFromFile(const std::string& file_path,
                                          const std::string& key) {
  std::ifstream encrypted_file(file_path, std::ios::in);
  encrypted_file.seekg(0, std::ios::end);
  const int kMdsize = encrypted_file.tellg();
  encrypted_file.clear();
  encrypted_file.seekg(0, std::ios::beg);
  std::vector<char> buf(kMdsize);
  encrypted_file.read(&buf[0], kMdsize);
  encrypted_file.close();
  std::string encrypted_model_str(buf.begin(), buf.end());
  return Decrypt(encrypted_model_str);
}
}  // namespace encryption
}  // namespace SHDeploy