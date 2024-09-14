// the configured options and settings for pxdeploy
#ifndef SDP_CONFIG_H
#define SDP_CONFIG_H

#define SHDEPLOY_VERSION_MAJOR 1
#define SHDEPLOY_VERSION_MINOR 0
#define SHDEPLOY_VERSION_PATCH 0



#define SHDEPLOY_CONFIG_POSTFIX .shconfig
#define SHDEPLOY_RAW_MODEL_POSTFIX .sh
#define SHDEPLOY_T_MODEL_POSTFIX .sht


#define STRINGIFY(x) #x
#define TO_STRING(x) STRINGIFY(x)

#ifndef ENABLE_LIB
#define ENABLE_LIB
#endif

#ifndef ENABLE_LIB
#define ENABLE_LIB
#endif
#ifndef ENABLE_GPU
#define ENABLE_GPU
#endif
#ifndef ENABLE_ORT
/* #undef ENABLE_ORT */
#endif
#ifndef ENABLE_TENOSRRT
#define ENABLE_TENOSRRT
#endif
#ifndef ENABLE_OPENVINO
#define ENABLE_OPENVINO
#endif
#ifndef ENABLE_RKNN
/* #undef ENABLE_RKNN */
#endif
#ifndef ENABLE_EXECUTE_LOG
#define ENABLE_EXECUTE_LOG
#endif

#ifndef ENABLE_ENCRYPTION
#define ENABLE_ENCRYPTION
#endif


#endif


