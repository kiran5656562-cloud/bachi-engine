if(NOT DEFINED TRAINER OR NOT DEFINED GENERATOR OR NOT DEFINED WORK_DIR)
    message(FATAL_ERROR "TRAINER, GENERATOR, and WORK_DIR are required")
endif()
file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")
file(WRITE "${WORK_DIR}/corpus.txt" "alpha beta gamma alpha beta gamma. Bachi learns a sequence. alpha beta gamma.\n")
file(WRITE "${WORK_DIR}/validation.txt" "beta gamma alpha. A held-out sequence tests generalization.\n")
execute_process(
    COMMAND "${TRAINER}" "${WORK_DIR}/corpus.txt" "${WORK_DIR}/tokenizer.bpe" "${WORK_DIR}/model.brnn" 300 8 1 "${WORK_DIR}/validation.txt"
    RESULT_VARIABLE train_result
    OUTPUT_VARIABLE train_output
    ERROR_VARIABLE train_error
)
if(NOT train_result EQUAL 0)
    message(FATAL_ERROR "RNN training CLI failed: ${train_error}")
endif()
if(NOT train_output MATCHES "validation_loss")
    message(FATAL_ERROR "RNN trainer did not report held-out validation loss: ${train_output}")
endif()
if(NOT EXISTS "${WORK_DIR}/tokenizer.bpe" OR NOT EXISTS "${WORK_DIR}/model.brnn")
    message(FATAL_ERROR "RNN training CLI did not create both model files")
endif()
execute_process(
    COMMAND "${GENERATOR}" "${WORK_DIR}/tokenizer.bpe" "${WORK_DIR}/model.brnn" "alpha beta" 8
    RESULT_VARIABLE generate_result
    OUTPUT_VARIABLE generate_output
    ERROR_VARIABLE generate_error
)
if(NOT generate_result EQUAL 0)
    message(FATAL_ERROR "RNN generation CLI failed: ${generate_error}")
endif()
string(STRIP "${generate_output}" generate_output)
if(generate_output STREQUAL "")
    message(FATAL_ERROR "RNN generation CLI returned empty output")
endif()
message(STATUS "RNN CLI smoke test passed: ${train_output}")
