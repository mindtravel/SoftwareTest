cmake_minimum_required(VERSION 3.18)

# 实验代码统一编译
set(CMAKE_CUDA_ARCHITECTURES 86)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../cuda)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../tests/common)
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

# 公共库
add_library(experiment_common INTERFACE)
target_include_directories(experiment_common INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/common
    ${CMAKE_CURRENT_SOURCE_DIR}/../cuda
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/common
)

# 01_gt_cluster_rank
add_executable(exp_gt_cluster_rank
    01_gt_cluster_rank/main.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/common/test_utils.cu
)
target_link_libraries(exp_gt_cluster_rank PRIVATE
    utils_lib l2norm_lib ${CUDA_LIBRARIES} cublas curand
    kmeans_lib sift_dataset binary_format reorder_lib
    quantization_lib interleaved_layout_lib
    ivf_cpu_search_lib
)
add_dependencies(exp_gt_cluster_rank utils_lib l2norm_lib kmeans_lib sift_dataset binary_format reorder_lib quantization_lib interleaved_layout_lib)
set_target_properties(exp_gt_cluster_rank PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin
)

# 02_neighbor_dispersion
add_executable(exp_neighbor_dispersion
    02_neighbor_dispersion/main.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/common/test_utils.cu
)
target_link_libraries(exp_neighbor_dispersion PRIVATE
    utils_lib l2norm_lib ${CUDA_LIBRARIES} cublas curand
    kmeans_lib sift_dataset binary_format
)
add_dependencies(exp_neighbor_dispersion utils_lib l2norm_lib kmeans_lib sift_dataset binary_format)
set_target_properties(exp_neighbor_dispersion PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin
)

# 03_cluster_edge_vectors
add_executable(exp_cluster_edge_vectors
    03_cluster_edge_vectors/main.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/common/test_utils.cu
)
target_link_libraries(exp_cluster_edge_vectors PRIVATE
    utils_lib l2norm_lib ${CUDA_LIBRARIES} cublas curand
    kmeans_lib sift_dataset binary_format reorder_lib
    quantization_lib interleaved_layout_lib
    fusion_dist_topk_lib ivf_cpu_search_lib
)
add_dependencies(exp_cluster_edge_vectors utils_lib l2norm_lib kmeans_lib sift_dataset binary_format reorder_lib quantization_lib interleaved_layout_lib fusion_dist_topk_lib)
set_target_properties(exp_cluster_edge_vectors PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin
)

# 04_external_neighbor_routing
add_executable(exp_external_neighbor_routing
    04_external_neighbor_routing/main.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/common/test_utils.cu
)
target_link_libraries(exp_external_neighbor_routing PRIVATE
    utils_lib l2norm_lib ${CUDA_LIBRARIES} cublas curand
    kmeans_lib sift_dataset binary_format reorder_lib
    quantization_lib interleaved_layout_lib
    ivf_search_lib ivf_cpu_search_lib fusion_dist_topk_lib
)
add_dependencies(exp_external_neighbor_routing
    utils_lib l2norm_lib kmeans_lib sift_dataset binary_format reorder_lib
    quantization_lib interleaved_layout_lib
    ivf_search_lib ivf_cpu_search_lib fusion_dist_topk_lib
)
set_target_properties(exp_external_neighbor_routing PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin
)

# 05_routed_bucket_coverage
add_executable(exp_routed_bucket_coverage
    05_routed_bucket_coverage/main.cu
    05_routed_bucket_coverage/route_simulation.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/common/test_utils.cu
)
target_link_libraries(exp_routed_bucket_coverage PRIVATE
    utils_lib l2norm_lib ${CUDA_LIBRARIES} cublas curand
    kmeans_lib sift_dataset binary_format reorder_lib
    quantization_lib interleaved_layout_lib
    ivf_search_lib ivf_cpu_search_lib fusion_dist_topk_lib
)
add_dependencies(exp_routed_bucket_coverage
    utils_lib l2norm_lib kmeans_lib sift_dataset binary_format reorder_lib
    quantization_lib interleaved_layout_lib
    ivf_search_lib ivf_cpu_search_lib fusion_dist_topk_lib
)
set_target_properties(exp_routed_bucket_coverage PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin
)

# 06_correct_route_features
add_executable(exp_correct_route_features
    06_correct_route_features/main.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/common/test_utils.cu
)
target_link_libraries(exp_correct_route_features PRIVATE
    utils_lib l2norm_lib ${CUDA_LIBRARIES} cublas curand
    kmeans_lib sift_dataset binary_format reorder_lib
    quantization_lib interleaved_layout_lib
    ivf_search_lib ivf_cpu_search_lib fusion_dist_topk_lib
)
add_dependencies(exp_correct_route_features
    utils_lib l2norm_lib kmeans_lib sift_dataset binary_format reorder_lib
    quantization_lib interleaved_layout_lib
    ivf_search_lib ivf_cpu_search_lib fusion_dist_topk_lib
)
set_target_properties(exp_correct_route_features PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/bin
)
