#ifndef SHD_UTILS_H
#define SHD_UTILS_H

#include <io.h>
#include <stdio.h>
#include <sys/stat.h>
#include <sys/types.h>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "config.h"

#pragma warning(disable : 4996)

#if defined(_WIN32)
#ifdef ENABLE_LIB
#define SHDEPLOY_DECL __declspec(dllexport)
#else
#define SHDEPLOY_DECL __declspec(dllimport)
#endif  // ENABLE_LIB
#else
#define SHDEPLOY_DECL __attribute__((visibility("default")))
#endif  // _WIN32

#endif  // SHD_UTILS_H

#define CHMOD_777(path) _chmod(path, _S_IREAD | _S_IWRITE | _S_IEXEC)