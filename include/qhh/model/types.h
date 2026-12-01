#pragma once

#include <cstdint>

namespace qhh {

using JobId = int32_t;
using ServerId = int32_t;

using Time = double;
using Energy = double;
using Reliability = double;

constexpr ServerId kInvalidServer = static_cast<ServerId>(-1);

} // namespace qhh
