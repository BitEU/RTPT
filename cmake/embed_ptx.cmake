# Called at build time: reads PTX_FILE (binary OptiX-IR) and writes a C header
# containing it as an unsigned char array plus a size constant.
# Usage: cmake -DPTX_FILE=... -DOUT_FILE=... -P embed_ptx.cmake

file(READ "${PTX_FILE}" hex_content HEX)

# Length in bytes = hex length / 2
string(LENGTH "${hex_content}" hex_len)
math(EXPR byte_count "${hex_len} / 2")

# Build "0xAB,0xCD,..." with a newline every 16 bytes for readability
set(formatted "")
set(i 0)
set(col 0)
while(i LESS hex_len)
    string(SUBSTRING "${hex_content}" ${i} 2 byte)
    if(col EQUAL 0)
        string(APPEND formatted "    ")
    endif()
    string(APPEND formatted "0x${byte},")
    math(EXPR col "${col} + 1")
    if(col EQUAL 16)
        string(APPEND formatted "\n")
        set(col 0)
    endif()
    math(EXPR i "${i} + 2")
endwhile()

file(WRITE "${OUT_FILE}"
"// Auto-generated — do not edit\n"
"#pragma once\n"
"#include <cstddef>\n"
"extern const unsigned char g_optixir_data[];\n"
"extern const size_t        g_optixir_size;\n"
"const unsigned char g_optixir_data[] = {\n"
"${formatted}\n"
"};\n"
"const size_t g_optixir_size = ${byte_count};\n"
)
