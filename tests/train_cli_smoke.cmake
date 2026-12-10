file(MAKE_DIRECTORY "${WORK_DIR}")
set(corpus "${WORK_DIR}/corpus.txt")
set(vocab "${WORK_DIR}/smoke.bpe")
set(model "${WORK_DIR}/smoke.bmdl")
file(WRITE "${corpus}" "hello hello world\nhello bachi world\n")
execute_process(
  COMMAND "${TRAINER}" "${corpus}" "${vocab}" "${model}" 256 8 1
  RESULT_VARIABLE result
  OUTPUT_VARIABLE output
  ERROR_VARIABLE error
)
if(NOT result EQUAL 0)
  message(FATAL_ERROR "bachi_train failed: ${error}\n${output}")
endif()
if(NOT EXISTS "${vocab}" OR NOT EXISTS "${model}")
  message(FATAL_ERROR "bachi_train did not create both output files")
endif()
file(SIZE "${vocab}" vocab_size)
file(SIZE "${model}" model_size)
if(vocab_size LESS 24 OR model_size LESS 32)
  message(FATAL_ERROR "Generated tokenizer or model file is unexpectedly small")
endif()
message(STATUS "End-to-end Bachi training CLI smoke test passed")
