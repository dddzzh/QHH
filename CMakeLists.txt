cmake_minimum_required(VERSION 3.20)
project(QHH LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(MSVC)
    add_compile_options(/utf-8)
elseif(MINGW)
    add_link_options(-static)
endif()
add_library(qhh_core
    src/dax_reader.cpp
    src/resource_factory.cpp
    src/env_factory.cpp
    src/qhh_llh_library.cpp
    src/select_server_with_score_tanh.cpp
    src/qhh_with_score_func_tanh.cpp
    src/dvfs_refine_local_search.cpp
    third_party/tinyxml2/tinyxml2.cpp)
target_include_directories(qhh_core PUBLIC include)
add_executable(run_qhh apps/run_qhh.cpp)
target_link_libraries(run_qhh PRIVATE qhh_core)
add_executable(run_beta_ablation apps/run_heftr_beta_ablation.cpp)
target_link_libraries(run_beta_ablation PRIVATE qhh_core)
