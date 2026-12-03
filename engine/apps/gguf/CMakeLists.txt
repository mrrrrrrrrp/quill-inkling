# quill-gguf: GGUF inspection and expert-kernel checks against the host reference.
add_executable(quill-gguf main.cpp)
ingine_internal_includes(quill-gguf)
target_link_libraries(quill-gguf PRIVATE ingine_model CUDA::cudart)
