# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Artificial Intelligence Techniques, S.L. and Roberto López González

include(FetchContent)

FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG        v1.18.0
  GIT_SHALLOW    TRUE
)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
find_package(GTest 1.11 CONFIG QUIET)

if(NOT GTest_FOUND)
  FetchContent_MakeAvailable(googletest)
endif()

file(GLOB_RECURSE TEST_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
list(FILTER TEST_SOURCES EXCLUDE REGEX "-DESKTOP-[^/\\\\]*\\.cpp$")

# The dense-forward memory cap measures one process. A prior test can leave
# reusable allocator arenas that invalidate the oversized-allocation control.
set(memory_test_source "${CMAKE_CURRENT_SOURCE_DIR}/network/linear_forward_memory_test.cpp")
list(REMOVE_ITEM TEST_SOURCES "${memory_test_source}")
add_executable(opennn_linear_forward_memory_test common/main.cpp "${memory_test_source}")
target_link_libraries(opennn_linear_forward_memory_test PRIVATE GTest::gtest opennn)

add_executable(opennn_tests ${TEST_SOURCES})
add_dependencies(opennn_tests opennn_linear_forward_memory_test)

target_link_libraries(opennn_tests PRIVATE GTest::gtest opennn)

# Keep executable export checks runnable when an unrelated full-suite source
# needs repair. This target includes the same expression tests as opennn_tests.
add_executable(opennn_expression_execution_tests
    network/expression_execution_test.cpp)
target_link_libraries(opennn_expression_execution_tests
    PRIVATE GTest::gtest_main opennn)
target_precompile_headers(opennn_expression_execution_tests PRIVATE common/pch.h)

if(WIN32)
    target_link_libraries(opennn_tests PRIVATE ws2_32)
    target_link_libraries(opennn_linear_forward_memory_test PRIVATE ws2_32)
    target_link_libraries(opennn_expression_execution_tests PRIVATE ws2_32)
endif()

# OpenNN_ONEDNN_FOUND, not OpenNN_ENABLE_ONEDNN: the latter is a tri-state
# whose default is the string AUTO, and if("AUTO") is true in CMake -- so
# branching on the request would define this on every machine, including the
# ones where oneDNN was looked for and not found.
if(OpenNN_ONEDNN_FOUND)
  target_compile_definitions(opennn_tests PRIVATE OPENNN_TEST_HAS_ONEDNN)
endif()

target_precompile_headers(opennn_tests PRIVATE common/pch.h)

add_test(NAME run_tests COMMAND opennn_tests)
add_test(NAME linear_forward_memory COMMAND opennn_linear_forward_memory_test)
set(OpenNN_UNIT_TEST_TIMEOUT 600 CACHE STRING "Unit-suite timeout in seconds")

# The suites write their temporary files, the plan caches and the fixed
# directories of the death tests among them, to a directory of this build, so
# the suites of two builds can run at once. The rest of the environment is
# passed on as it is. Configuring makes the directory, and so does
# test_tmp_setup, which ctest runs first whenever it runs either suite.
set(test_temporary_directory "${CMAKE_CURRENT_BINARY_DIR}/test_tmp")
file(MAKE_DIRECTORY "${test_temporary_directory}")
add_test(NAME test_tmp_setup COMMAND "${CMAKE_COMMAND}" -E make_directory "${test_temporary_directory}")
set_tests_properties(test_tmp_setup PROPERTIES FIXTURES_SETUP test_tmp)
cmake_path(NATIVE_PATH test_temporary_directory native_test_temporary_directory)
set(test_environment)
foreach(variable TMP TEMP TMPDIR TEST_TMPDIR)
  list(APPEND test_environment "${variable}=${native_test_temporary_directory}")
endforeach()

set_tests_properties(run_tests linear_forward_memory PROPERTIES
  TIMEOUT ${OpenNN_UNIT_TEST_TIMEOUT}
  ENVIRONMENT "${test_environment}"
  FIXTURES_REQUIRED test_tmp)
