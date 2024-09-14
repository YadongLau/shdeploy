#ifndef SHDEPLOY_COMMON_ENCRYPTION_ENCRYPT_H
#define SHDEPLOY_COMMON_ENCRYPTION_ENCRYPT_H

#include <iostream>
#include <string>

#include "SHDeploy/common/utils.h"

namespace SHDeploy {
namespace encryption {
/** \brief generate a random key(base64-32bytes) for an encrypted model
 *
 * \return std::string key
 */
SHDEPLOY_DECL std::string GenerateRandomKey();

/** \brief encrypt a std::istream with key
 *
 * \param[in] keydata The key(base64-32bytes) for encryption
 * \param[in] in_stream The plain stream
 * \param[in] out_stream The ecrypted stream
 * \return true if encrypt successed, otherwise false
 */
SHDEPLOY_DECL int EncryptStream(const std::string& keydata,
                                std::istream& in_stream,
                                std::ostream& out_stream);

/** \brief encrypt a string with key
 *
 * \param[in] input The input string for encryption
 * \param[in] key If not given by user, generate key automatically.
 * \return std::vector<std::string> [encrypted string, key]
 */
SHDEPLOY_DECL std::vector<std::string> Encrypt(const std::string& input,
                                               const std::string& key = "");

SHDEPLOY_DECL bool EncryptToFile(const std::string& input,
                                 const std::string save_path,
                                 const std::string& key = "");
}  // namespace encryption
}  // namespace SHDeploy
#endif  // SHDEPLOY_COMMON_ENCRYPTION_ENCRYPT_H
