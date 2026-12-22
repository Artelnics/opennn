#!/usr/bin/env bash
set -euo pipefail
# All outputs are written to a separate work directory.
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
S=$(realpath "$1")
B=$(realpath -m "$2")
case "$S $B $PWD" in *$'\n'*) exit 2;; esac
for path in "$S" "$B" "$PWD"; do
  if [[ "$path" =~ [[:space:]] ]]; then echo "Use working paths without whitespace"; exit 2; fi
done
echo '2e6721150978afe51ff5593512bc1a7305fa94648371daf959fc29140b43cc8b  '"$S/benchmarks/families/dense.cpp" | sha256sum -c -
cp "$S/benchmarks/families/dense.cpp" stock.cpp
patch --batch --fuzz=0 -o candidate.cpp stock.cpp < "$here/low_memory.patch"
python3 "$here/make_reference.py"
cmake -G "Unix Makefiles" -S "$S" -B "$B" -DCMAKE_CXX_COMPILER=g++ \
  -DCMAKE_BUILD_TYPE=Release -DOpenNN_DISABLE_CUDA=ON -DOpenNN_BUILD_EXAMPLES=OFF \
  -DOpenNN_BUILD_TESTS=OFF -DOpenNN_BUILD_BENCHMARKS=ON -DOpenNN_ENABLE_LTO=ON \
  -DOpenNN_BUILD_SHARED=OFF -DOpenNN_CPU_TARGET=NATIVE -DOpenNN_ENABLE_MKL=OFF
cmake --build "$B" --target dense_opennn -j "${JOBS:-4}"
flags=$(sed -n 's/^CXX_[A-Z]* = //p' "$B/benchmarks/CMakeFiles/dense_opennn.dir/flags.make")
for name in stock reference candidate; do
  # Deliberate word splitting reproduces the original Makefiles compiler flags.
  g++ $flags -I"$S" -fopenmp -flto=4 "$name.cpp" "$B/opennn/libopennn.a" \
    "$B/_deps/opennn_zlib-build/libz.a" \
    "$B/_deps/opennn_libjpeg_turbo-install/lib/libjpeg.a" -lpthread -o "$name"
done
