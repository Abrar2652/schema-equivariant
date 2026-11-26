#!/bin/bash
# Fetch the four backbone repositories at the commits used for every result in this
# repository and apply the two local patches. Run once from the repository root.
set -e
cd "$(dirname "$0")/../third_party"
get() {  # name url commit
  if [ ! -d "$1/.git" ]; then git clone "$2" "$1"; fi
  git -C "$1" checkout -q "$3"
}
get ultra https://github.com/DeepGraphLearning/ULTRA.git 427966ad8ed60420eef034063d44f3153addff90
get motif https://github.com/HxyScotthuang/MOTIF        aab688025e5b1e62368d7c9a81a91569bffd680e
get trix  https://github.com/yuchengz99/TRIX            7596e14eefefe89e61396205a0550172cadeddb0
get flock https://github.com/jw9730/flock.git           f35103d25a78bdf4075de5c673a51de4979aa4d7
git -C ultra apply --check ../patches/ultra.patch 2>/dev/null && git -C ultra apply ../patches/ultra.patch
git -C trix  apply --check ../patches/trix.patch  2>/dev/null && git -C trix  apply ../patches/trix.patch
grep -q "SE-PATCH" ultra/ultra/layers.py && grep -q "SE-PATCH" trix/src/trix/layers.py && echo "patches applied"
echo "FLOCK's walker extension is built with: (cd third_party/flock && bash install_walker.sh)"
