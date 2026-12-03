add_library(ingine_model STATIC
  weights.cpp
  weight_source.cpp
  state.cpp
  decoder.cpp
  runtime.cpp
  generator.cpp
  model_kernels.cu
  experts.cpp
  cpu_tier.cpp
  residency.cpp
  dflash2.cpp
  vram_meter.cpp
  vmm_region.cpp
  vision_cpu.cpp
)
# prefill (package Prefill) and the speculative loop (package Spec)
foreach(src prefill.cpp drafter.cpp spec.cpp)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${src})
    target_sources(ingine_model PRIVATE ${src})
  endif()
endforeach()
ingine_cuda_target(ingine_model)
ingine_internal_includes(ingine_model)
target_include_directories(ingine_model PUBLIC ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(ingine_model PUBLIC
  ingine_core
  ingine_kernels_dense
  ingine_kernels_moe
  ingine_kernels_attn
  ingine_kernels_head
  nlohmann_json::nlohmann_json
  CUDA::cudart
  CUDA::cuda_driver)
foreach(area prefill draft)
  if(TARGET ingine_kernels_${area})
    target_link_libraries(ingine_model PUBLIC ingine_kernels_${area})
  endif()
endforeach()
# the vision tower (image input); its matrix products use the prefill GEMM
if(TARGET ingine_kernels_vision AND TARGET ingine_kernels_prefill AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/vision.cpp)
  target_sources(ingine_model PRIVATE vision.cpp)
  target_link_libraries(ingine_model PUBLIC ingine_kernels_vision)
endif()
