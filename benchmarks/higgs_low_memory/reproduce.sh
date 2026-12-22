#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
work=$(realpath -m "${1:?Provide a new work directory outside the repository}")
if [[ -e "$work" ]]; then echo "Choose a fresh work directory"; exit 2; fi
mkdir -p "$work"; cd "$work"
commit=73727a8d2b955785926df0b6a561b662c122e4fe
curl -fL --retry 3 "https://codeload.github.com/Artelnics/opennn/zip/$commit" -o opennn.zip
echo '26f30408a761b761df3bc46778f5afb63bffccd5f0448aa6bcc6501295223d70  opennn.zip' | sha256sum -c -
unzip -q opennn.zip
bash "$here/build.sh" "$work/opennn-$commit" "$work/build"
curl -fL --retry 3 https://archive.ics.uci.edu/static/public/280/higgs.zip -o higgs.zip
echo 'eca8d41530af41bef24854c4eb0e3e315d41b2c837aaff67d1fde908a29dee0f  higgs.zip' | sha256sum -c -
unzip -q higgs.zip
python3 "$here/prepare.py"
python3 "$here/run.py"
python3 "$here/memory.py"
python3 "$here/report.py" | tee summary.txt
