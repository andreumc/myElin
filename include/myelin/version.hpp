#pragma once

#define MYELIN_VERSION_MAJOR 2
#define MYELIN_VERSION_MINOR 2
#define MYELIN_VERSION_PATCH 0
#define MYELIN_VERSION_STRING "2.2.0"

namespace myelin {

inline constexpr int kVersionMajor = MYELIN_VERSION_MAJOR;
inline constexpr int kVersionMinor = MYELIN_VERSION_MINOR;
inline constexpr int kVersionPatch = MYELIN_VERSION_PATCH;
inline constexpr const char *kVersionString = MYELIN_VERSION_STRING;

} // namespace myelin
