#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p external
MOA=moa-release-2024.07.0
MOA_SHA256=442e65212c9ea5f3affe5ad0d9d0089d438732d79db82e2413f234b5f99b805d
if [ ! -d "external/$MOA" ]; then
  curl -fL -o "external/$MOA-bin.zip" "https://github.com/Waikato/moa/releases/download/2024.07.0/$MOA-bin.zip"
  echo "$MOA_SHA256  external/$MOA-bin.zip" | shasum -a 256 -c -
  (cd external && unzip -q "$MOA-bin.zip" && rm "$MOA-bin.zip")
fi
fetch() {
  local dir=$1 url=$2 commit=$3 patch=$4
  shift 4
  if [ ! -d "external/$dir" ]; then
    git clone -q --filter=blob:none --no-checkout "$url" "external/$dir"
    if [ $# -gt 0 ]; then
      git -C "external/$dir" sparse-checkout set --no-cone "$@"
    fi
    git -C "external/$dir" checkout -q "$commit"
    if [ -n "$patch" ]; then
      git -C "external/$dir" apply "../../patches/$patch"
    fi
  fi
}
fetch mlhat https://github.com/aestebant/mlhat.git 8578941fcae1f9d55e95d6bc41b771a171a9c48d mlhat_import.patch \
  /LICENSE /src/multioutput/ /src/neighbors/ /src/linear_model/ /src/metrics/ /results/per_dataset/
fetch ml-bels https://github.com/sepehrbakhshi/ML-BELS.git ac64ce7ca91b265c946ebf88b17baa42c4480aa5 mlbels_numpy2.patch
fetch MLSAMPkNN https://github.com/canoalberto/MLSAMPkNN.git a238e408b5c7a1fb34050fa47137255699f3a265 ""
fetch ARkNN https://github.com/canoalberto/ARkNN.git 5c630af02464853ea9da11567a267e4042559c71 "" /LICENSE /src/
rm -rf build/classes
mkdir -p build/classes
javac -nowarn -cp "external/$MOA/lib/*" -d build/classes \
  java/bridge/MOAMultiLabelRunner.java java/bridge/MOABRRawRunner.java java/bridge/RawVoteScore.java \
  external/MLSAMPkNN/src/main/java/moa/classifiers/multilabel/MLSAMPkNN.java \
  external/ARkNN/src/main/java/moa/classifiers/multilabel/ARkNN.java \
  external/ARkNN/src/main/java/moa/classifiers/multilabel/VectorOperators.java
