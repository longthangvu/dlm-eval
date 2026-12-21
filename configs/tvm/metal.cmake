# Apple silicon (Metal): full compiler, built on the Mac that runs the models.
# Loaded as an initial cache by scripts/01_setup.sh (cmake -C). Environment override:
#   LLVM_CONFIG  llvm-config to link (default: Homebrew's /opt/homebrew/opt/llvm/bin/llvm-config)
# Xcode 26+ ships a stub `metal`; check `xcrun metal --version` and, if it fails, run
# `xcodebuild -downloadComponent MetalToolchain`.
set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "")
set(TVM_HIDE_PRIVATE_SYMBOLS ON CACHE BOOL "")
if(DEFINED ENV{LLVM_CONFIG})
  set(_llvm "$ENV{LLVM_CONFIG}")
else()
  set(_llvm "/opt/homebrew/opt/llvm/bin/llvm-config")
endif()
set(TVM_TIRX_USE_LLVM "${_llvm} --ignore-libllvm --link-static" CACHE STRING "")
set(TVM_TIRX_USE_METAL ON CACHE BOOL "")
set(TVM_TIRX_USE_CUDA OFF CACHE STRING "")
set(TVM_USE_CUBLAS OFF CACHE BOOL "")
set(TVM_USE_CUTLASS OFF CACHE BOOL "")
set(TVM_TIRX_USE_VULKAN OFF CACHE STRING "")
set(TVM_TIRX_USE_OPENCL OFF CACHE STRING "")
set(TVM_USE_CCACHE AUTO CACHE STRING "")
