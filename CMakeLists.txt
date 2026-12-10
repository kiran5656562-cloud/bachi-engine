cmake_minimum_required(VERSION 3.22)

project(bachi_engine VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BACHI_BUILD_CLI "Build Bachi Engine CLI executable" ON)
option(BACHI_BUILD_TESTS "Build Bachi Engine unit tests" ON)

add_library(bachi_engine SHARED src/bachi_engine.cpp src/tokenizer.cpp src/bpe.cpp src/tensor.cpp src/layers.cpp)

target_include_directories(bachi_engine PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_compile_definitions(bachi_engine PRIVATE BACHI_EXPORTS)
target_compile_options(bachi_engine PRIVATE -Wall -Wextra -Wpedantic -Werror -fvisibility=hidden)

if(ANDROID)
    target_link_options(bachi_engine PRIVATE -Wl,-z,max-page-size=16384)
endif()

if(BACHI_BUILD_CLI)
    add_executable(bachi_cli cli/main.cpp)
    target_link_libraries(bachi_cli PRIVATE bachi_engine)
    target_compile_options(bachi_cli PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(bachi_cli PROPERTIES BUILD_RPATH "$ORIGIN")
    if(ANDROID)
        target_link_options(bachi_cli PRIVATE -Wl,-z,max-page-size=16384 "-Wl,-rpath,$ORIGIN")
    endif()
endif()

add_executable(bachi_tokenizer_train tools/train_tokenizer.cpp src/bpe.cpp src/tokenizer.cpp)
target_include_directories(bachi_tokenizer_train PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(bachi_tokenizer_train PRIVATE -Wall -Wextra -Wpedantic -Werror)

if(BACHI_BUILD_TESTS)
    enable_testing()
    add_executable(bachi_tests tests/test_engine.cpp)
    target_link_libraries(bachi_tests PRIVATE bachi_engine)
    target_compile_options(bachi_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME bachi_unit_tests COMMAND bachi_tests)

    add_executable(bachi_tokenizer_tests tests/test_tokenizer.cpp src/tokenizer.cpp)
    target_include_directories(bachi_tokenizer_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_options(bachi_tokenizer_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME bachi_tokenizer_tests COMMAND bachi_tokenizer_tests)

    add_executable(bachi_bpe_tests tests/test_bpe.cpp src/bpe.cpp src/tokenizer.cpp)
    target_include_directories(bachi_bpe_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_options(bachi_bpe_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME bachi_bpe_tests COMMAND bachi_bpe_tests)

    add_executable(bachi_tensor_tests tests/test_tensor.cpp src/tensor.cpp)
    target_include_directories(bachi_tensor_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_options(bachi_tensor_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME bachi_tensor_tests COMMAND bachi_tensor_tests)

    add_executable(bachi_layer_tests tests/test_layers.cpp src/layers.cpp src/tensor.cpp)
    target_include_directories(bachi_layer_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_options(bachi_layer_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME bachi_layer_tests COMMAND bachi_layer_tests)
endif()
