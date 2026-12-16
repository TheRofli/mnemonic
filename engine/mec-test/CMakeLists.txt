set(TARGET llama-mec-test)
add_executable(${TARGET} mec-test.cpp)
target_link_libraries(${TARGET} PRIVATE ggml)
target_compile_features(${TARGET} PRIVATE cxx_std_17)
