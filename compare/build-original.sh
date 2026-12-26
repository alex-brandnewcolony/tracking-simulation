#!/bin/bash
# Builds the 2009 code so that it runs today, in a copy: original/ itself is never changed.
#   compare/build-original.sh OUTPUT_FOLDER [PARTICLES] [TURNS] [quicker]
# One line has to change. ValueLookup() reads one place past the end of an array for a particle in the very last bin. In
# 2009 that was harmless; on today's cards the memory next door holds the random seeds, and the answer is nonsense.
# "quicker" also applies the smallest change that makes a difference: running totals kept in a variable instead of being
# read from and written back to the graphics card's memory at every step of a loop. Five loops, same algorithm, same answers.
set -e
here=$(cd "$(dirname "$0")/.." && pwd); out=$1; particles=${2:-65536}; turns=${3:-12000}
mkdir -p "$out"; cp "$here/original/src/cuda.cu" "$here/compare/driver.cpp" "$out/"
tr -d '\r' < "$here/original/src/kernel.cu" > "$out/kernel.cu"
sed -E "s/^#define iterations [0-9]+/#define iterations $turns/; s/^#define particle_size [0-9]+/#define particle_size $particles/" "$here/original/src/parameters.h" > "$out/parameters.h"
sed -i 's|^\t{return data_array\[linecount + low\] + (value|\tif (high == lines) return data_array[linecount + low]; // 2026: do not read past the end\n&|' "$out/kernel.cu"
test "$(grep -c 'do not read past the end' "$out/kernel.cu")" = 1
if [ "$4" = quicker ]; then patch -s -p1 -d "$out" < "$here/compare/quicker.patch"; fi
cd "$out"; ${NVCC:-nvcc} -O3 -arch=${ARCH:-native} -w $NVCCFLAGS -o original driver.cpp cuda.cu
