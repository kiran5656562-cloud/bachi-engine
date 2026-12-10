cmake_minimum_required(VERSION 3.22)

project(bachi_engine VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BACHI_BUILD_CLI "Build Bachi Engine CLI executable" ON)
option(BACHI_BUILD_TESTS "Build Bachi Engine unit tests" ON)

add_library(bachi_engine SHARED
    src/bachi_engine.cpp
    src/tokenizer.cpp
    src/bpe.cpp
    src/tensor.cpp
    src/layers.cpp
    src/normalization.cpp
    src/feed_forward.cpp
    src/attention.cpp
    src/positional_encoding.cpp
    src/matrix_state.cpp
    src/optimizer.cpp
    src/loss.cpp
    src/gradients.cpp
    src/trainer.cpp
    src/rnn.cpp
    src/hybrid.cpp
    src/inference.cpp
    src/chat.cpp
    src/personality.cpp
)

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

add_executable(bachi_train tools/train_model.cpp src/bpe.cpp src/tokenizer.cpp src/trainer.cpp src/loss.cpp src/gradients.cpp src/optimizer.cpp src/tensor.cpp)
target_include_directories(bachi_train PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(bachi_train PRIVATE -Wall -Wextra -Wpedantic -Werror)

add_executable(bachi_rnn_train tools/rnn_train.cpp src/rnn.cpp src/bpe.cpp src/tokenizer.cpp src/optimizer.cpp src/tensor.cpp)
target_include_directories(bachi_rnn_train PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(bachi_rnn_train PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_executable(bachi_rnn_generate tools/rnn_generate.cpp src/rnn.cpp src/bpe.cpp src/tokenizer.cpp src/optimizer.cpp src/tensor.cpp)
target_include_directories(bachi_rnn_generate PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(bachi_rnn_generate PRIVATE -Wall -Wextra -Wpedantic -Werror)
add_executable(bachi_generate tools/generate_text.cpp src/inference.cpp src/bpe.cpp src/tokenizer.cpp src/trainer.cpp src/loss.cpp src/gradients.cpp src/optimizer.cpp src/tensor.cpp)
target_include_directories(bachi_generate PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(bachi_generate PRIVATE -Wall -Wextra -Wpedantic -Werror)
set_target_properties(bachi_generate PROPERTIES BUILD_RPATH "$ORIGIN")

if(BACHI_BUILD_TESTS)
    enable_testing()

    function(bachi_add_test target source)
        add_executable(${target} ${source} ${ARGN})
        target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Werror)
        add_test(NAME ${target} COMMAND ${target})
    endfunction()

    bachi_add_test(bachi_tests tests/test_engine.cpp)
    target_link_libraries(bachi_tests PRIVATE bachi_engine)

    bachi_add_test(bachi_tokenizer_tests tests/test_tokenizer.cpp src/tokenizer.cpp)
    bachi_add_test(bachi_bpe_tests tests/test_bpe.cpp src/bpe.cpp src/tokenizer.cpp)
    bachi_add_test(bachi_tensor_tests tests/test_tensor.cpp src/tensor.cpp)
    bachi_add_test(bachi_layer_tests tests/test_layers.cpp src/layers.cpp src/tensor.cpp)
    bachi_add_test(bachi_normalization_tests tests/test_normalization.cpp src/normalization.cpp src/tensor.cpp)
    bachi_add_test(bachi_feed_forward_tests tests/test_feed_forward.cpp src/feed_forward.cpp src/layers.cpp src/tensor.cpp)
    bachi_add_test(bachi_attention_tests tests/test_attention.cpp src/attention.cpp src/tensor.cpp)
    bachi_add_test(bachi_positional_encoding_tests tests/test_positional_encoding.cpp src/positional_encoding.cpp src/tensor.cpp)
    bachi_add_test(bachi_matrix_state_tests tests/test_matrix_state.cpp src/matrix_state.cpp src/tensor.cpp)
    bachi_add_test(bachi_optimizer_tests tests/test_optimizer.cpp src/optimizer.cpp src/tensor.cpp)
    bachi_add_test(bachi_loss_tests tests/test_loss.cpp src/loss.cpp src/tensor.cpp)
    bachi_add_test(bachi_gradient_tests tests/test_gradients.cpp src/gradients.cpp src/tensor.cpp)
    bachi_add_test(bachi_rnn_tests tests/test_rnn.cpp src/rnn.cpp src/optimizer.cpp src/tensor.cpp)
    bachi_add_test(bachi_trainer_tests tests/test_trainer.cpp src/trainer.cpp src/loss.cpp src/gradients.cpp src/optimizer.cpp src/tensor.cpp)
    bachi_add_test(bachi_hybrid_tests tests/test_hybrid.cpp src/hybrid.cpp src/attention.cpp src/matrix_state.cpp src/positional_encoding.cpp src/tensor.cpp)
    bachi_add_test(bachi_inference_tests tests/test_inference.cpp src/inference.cpp src/bpe.cpp src/tokenizer.cpp src/trainer.cpp src/loss.cpp src/gradients.cpp src/optimizer.cpp src/tensor.cpp)
    bachi_add_test(bachi_personality_tests tests/test_personality.cpp src/personality.cpp)
    bachi_add_test(bachi_chat_tests tests/test_chat.cpp src/chat.cpp src/personality.cpp src/inference.cpp src/bpe.cpp src/tokenizer.cpp src/trainer.cpp src/loss.cpp src/gradients.cpp src/optimizer.cpp src/tensor.cpp)
    add_test(NAME bachi_train_cli_smoke
        COMMAND ${CMAKE_COMMAND}
            -DTRAINER=$<TARGET_FILE:bachi_train>
            -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/bachi-train-smoke
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/train_cli_smoke.cmake)
    add_test(NAME bachi_rnn_cli_smoke
        COMMAND ${CMAKE_COMMAND}
            -DTRAINER=$<TARGET_FILE:bachi_rnn_train>
            -DGENERATOR=$<TARGET_FILE:bachi_rnn_generate>
            -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/bachi-rnn-smoke
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/rnn_cli_smoke.cmake)
endif()
