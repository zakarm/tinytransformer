cmake_minimum_required(VERSION 3.16)
project(tinytransformer VERSION 0.1.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  set(TT_IS_MAIN_PROJECT ON)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
  endif()
else()
  set(TT_IS_MAIN_PROJECT OFF)
endif()
option(TT_BUILD_TESTS "Build the tests and the demo" ${TT_IS_MAIN_PROJECT})
option(TT_WARNINGS_AS_ERRORS "Stop the build on compiler warnings" OFF)

add_library(tinytransformer
  src/attention.cpp
  src/feedforward.cpp
  src/kv_cache.cpp
  src/matrix.cpp
  src/multi_head.cpp
  src/positional_encoding.cpp
  src/transformer.cpp)
add_library(tinytransformer::tinytransformer ALIAS tinytransformer)
target_compile_features(tinytransformer PUBLIC cxx_std_17)
target_include_directories(tinytransformer PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

function(tt_warnings target)
  if(MSVC)
    # 4244, 4267: size_t and int conversions between row counts and sizes
    target_compile_options(${target} PRIVATE /W3 /utf-8 /wd4244 /wd4267
      $<$<BOOL:${TT_WARNINGS_AS_ERRORS}>:/WX>)
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra
      $<$<BOOL:${TT_WARNINGS_AS_ERRORS}>:-Werror>)
  endif()
endfunction()
tt_warnings(tinytransformer)

if(TT_BUILD_TESTS)
  enable_testing()
  add_executable(tt_tests tests/tests.cpp)
  add_executable(tt_demo examples/demo.cpp)
  foreach(target tt_tests tt_demo)
    target_link_libraries(${target} PRIVATE tinytransformer)
    tt_warnings(${target})
    add_test(NAME ${target} COMMAND ${target})
  endforeach()
endif()

install(TARGETS tinytransformer EXPORT tinytransformerTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/tinytransformer DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT tinytransformerTargets
  NAMESPACE tinytransformer::
  FILE tinytransformerConfig.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/tinytransformer)
write_basic_package_version_file(tinytransformerConfigVersion.cmake
  COMPATIBILITY SameMinorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/tinytransformerConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/tinytransformer)
