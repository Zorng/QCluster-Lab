#!/bin/sh
# Assemble the Hugging Face Space folder from this repository: deploy/huggingface/assemble.sh OUT_DIR
# Copies the package, the backend, configs, the frontend sources, the WDBC file (downloaded and checked
# if absent) and any saved notebook studies under results/, then the Dockerfile and entry point.
# Results and data are git-ignored: point QCLUSTER_RESULTS_FROM / QCLUSTER_WDBC_FROM at another
# checkout to use its copies. OUT_DIR may be a clone of the Space repository: its .git is kept.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
out=${1:?usage: assemble.sh OUT_DIR}
mkdir -p "$out"
find "$out" -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
mkdir -p "$out/app/backend" "$out/data/raw" "$out/studies" "$out/frontend-src"
cp -R "$repo/src" "$repo/configs" "$out/"
cp -R "$repo/app/backend/qcluster_api" "$out/app/backend/"
(cd "$repo/app/frontend" && tar cf - --exclude node_modules --exclude dist --exclude .vercel --exclude vercel.json .) | (cd "$out/frontend-src" && tar xf -)
cp "$here/Dockerfile" "$here/serve.py" "$here/requirements.txt" "$here/.dockerignore" "$out/"
cp "$here/SPACE_README.md" "$out/README.md"
wdbc=${QCLUSTER_WDBC_FROM:-$repo/data/raw/wdbc.data}
results=${QCLUSTER_RESULTS_FROM:-$repo/results}
[ -f "$wdbc" ] || { mkdir -p "$(dirname "$wdbc")"; curl -fsSL -o "$wdbc" https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data; }
echo "d606af411f3e5be8a317a5a8b652b425aaf0ff38ca683d5327ffff94c3695f4a  $wdbc" | shasum -a 256 -c - >/dev/null
cp "$wdbc" "$out/data/raw/"
for study in full_feature_pca zne_experiments full_feature_pca_clustering pca_comparison optimizer_comparison; do
  if [ -d "$results/$study" ]; then cp -R "$results/$study" "$out/studies/"; fi
done
find "$out" -name __pycache__ -type d -prune -exec rm -rf {} +
echo "assembled $out"
