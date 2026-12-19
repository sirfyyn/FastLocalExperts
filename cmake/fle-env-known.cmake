# The FLE_* names this engine knows, for the start report's "did you mean" (common/fle-startup-report.cpp).
# Read at configure time from the sources and docs/fle/ENV.md, so the list cannot go stale against a released build.
# In:  FLE_ENV_SRC (the repository), FLE_ENV_OUT (the .inc file to write). Out: one C string per line, sorted.
file(GLOB_RECURSE _fle_env_files LIST_DIRECTORIES false
    "${FLE_ENV_SRC}/src/*" "${FLE_ENV_SRC}/common/*" "${FLE_ENV_SRC}/tools/*" "${FLE_ENV_SRC}/include/*"
    "${FLE_ENV_SRC}/ggml/src/*" "${FLE_ENV_SRC}/third_party/basalt/*")
list(APPEND _fle_env_files "${FLE_ENV_SRC}/docs/fle/ENV.md")
set(_fle_env_names "")
foreach(_f IN LISTS _fle_env_files)
    if(_f MATCHES "\\.(c|cc|cpp|h|hpp|cu|cuh|md)$" AND NOT _f MATCHES "/template-instances/")
        file(STRINGS "${_f}" _lines REGEX "FLE_[A-Z0-9_]+")
        foreach(_l IN LISTS _lines)
            string(REGEX MATCHALL "FLE_[A-Z0-9_]*[A-Z0-9]" _m "${_l}")
            list(APPEND _fle_env_names ${_m})
        endforeach()
    endif()
endforeach()
list(REMOVE_DUPLICATES _fle_env_names)
list(SORT _fle_env_names)
set(_fle_env_text "// written by cmake/fle-env-known.cmake at configure time; do not edit\n")
foreach(_n IN LISTS _fle_env_names)
    string(APPEND _fle_env_text "\"${_n}\",\n")
endforeach()
file(WRITE "${FLE_ENV_OUT}.tmp" "${_fle_env_text}")
file(COPY_FILE "${FLE_ENV_OUT}.tmp" "${FLE_ENV_OUT}" ONLY_IF_DIFFERENT)
file(REMOVE "${FLE_ENV_OUT}.tmp")
list(LENGTH _fle_env_names _fle_env_count)
message(STATUS "FLE: ${_fle_env_count} FLE_* names known to the start report")
