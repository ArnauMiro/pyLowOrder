# Build MLP_Eval against libtorch (see the steps in MLP_Eval.cpp):
#   cmake -S . -B build -DCMAKE_PREFIX_PATH=/absolute/path/to/libtorch
#   cmake --build build
cmake_minimum_required(VERSION 3.18)
project(MLP_Eval LANGUAGES CXX)

find_package(Torch REQUIRED)

add_executable(MLP_Eval MLP_Eval.cpp)
target_link_libraries(MLP_Eval "${TORCH_LIBRARIES}")
# libtorch 2.15 headers need C++20
set_property(TARGET MLP_Eval PROPERTY CXX_STANDARD 20)
