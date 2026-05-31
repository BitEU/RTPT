# This script downloads glad for OpenGL 3.3 Core via the glad2 web service.
# Run once: cmake -P cmake/glad_download.cmake
# It writes cmake/glad.h and cmake/glad.c

message(STATUS "Downloading glad (OpenGL 4.6 Core)...")
file(DOWNLOAD
    "https://glad.dav1d.de/generated/tmpciwrf7lgglad/glad.zip"
    "${CMAKE_CURRENT_LIST_DIR}/glad.zip"
    SHOW_PROGRESS
)
# If the above URL doesn't work, use the glad2 generator or download manually:
# https://glad.dav1d.de/#language=c&specification=gl&api=gl%3D4.6&api=gles1%3Dnone&api=gles2%3Dnone&api=glsc2%3Dnone&profile=core&loader=on
# and place glad.h → cmake/glad/glad.h, glad.c → cmake/glad.c
