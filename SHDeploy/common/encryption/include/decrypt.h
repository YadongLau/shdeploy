#ifndef SHDEPLOY_COMMON_ENCRYPTION_DECRYPT_H
#define SHDEPLOY_COMMON_ENCRYPTION_DECRYPT_H
#include <stdio.h>

#include <string>

#include "SHDeploy/common/utils.h"

namespace SHDeploy {
namespace encryption {

/** \brief check stream is encrypted or not
 *
 * \param[in] cipher_stream The encrypted stream
 * \return 0 if stream is encrypted.
 */
SHDEPLOY_DECL int CheckStreamEncrypted(std::istream& cipher_stream);

/** \brief decrypt an encrypted stream
 *
 * \param[in] cipher_stream The encrypted stream
 * \param[in] plain_stream The decrypted stream
 * \param[in] key_base64 The key for decryption
 * \return 0 if decrypt success.
 */
SHDEPLOY_DECL int DecryptStream(std::istream& cipher_stream,
                                std::ostream& plain_stream,
                                const std::string& key_base64);

/** \brief decrypt an encrypted string
 *
 * \param[in] cipher The encrypted string
 * \param[in] key The key for decryption
 * \return The decrypted string
 */
SHDEPLOY_DECL std::string Decrypt(const std::string& cipher,
                                  const std::string& key = "");

SHDEPLOY_DECL std::string DecryptFromFile(const std::string& file_path,
                                          const std::string& key = "");
}  // namespace encryption
}  // namespace SHDeploy
#endif  // SHDEPLOY_COMMON_ENCRYPTION_DECRYPT_H