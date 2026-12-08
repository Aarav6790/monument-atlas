#!/bin/bash
# Environment for the NeRF pipeline. Edit ENV_PREFIX if your env lives
# elsewhere, then:  source gsenv.sh
#
# Every export below exists because something failed without it; see README
# section 3 before deleting any of them.

export ENV_PREFIX=${ENV_PREFIX:-$HOME/micromamba/envs/gs}
export MAMBA_ROOT_PREFIX=${MAMBA_ROOT_PREFIX:-$HOME/micromamba}

export PATH=$ENV_PREFIX/bin:$PATH
export PY=$ENV_PREFIX/bin/python

# nvcc lives in the env; Blackwell (RTX 50-series) is sm_120
export CUDA_HOME=$ENV_PREFIX
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-12.0}

# conda keeps CUDA headers/libs under targets/, which nvcc finds on its own
# but plain g++ does not -> "cuda_runtime_api.h: No such file or directory"
export CUDA_TARGETS=$ENV_PREFIX/targets/x86_64-linux
export CPATH=$CUDA_TARGETS/include:${CPATH:-}
export LIBRARY_PATH=$CUDA_TARGETS/lib:${LIBRARY_PATH:-}
export LD_LIBRARY_PATH=$CUDA_TARGETS/lib:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}

# conda names the compilers x86_64-conda-linux-gnu-*; nvcc looks for "gcc".
# Create the symlinks once (harmless to re-run).
if [ -x "$ENV_PREFIX/bin/x86_64-conda-linux-gnu-gcc" ] && [ ! -e "$ENV_PREFIX/bin/gcc" ]; then
  ln -sf x86_64-conda-linux-gnu-gcc "$ENV_PREFIX/bin/gcc"
  ln -sf x86_64-conda-linux-gnu-g++ "$ENV_PREFIX/bin/g++"
  ln -sf x86_64-conda-linux-gnu-gcc "$ENV_PREFIX/bin/cc"
  ln -sf x86_64-conda-linux-gnu-g++ "$ENV_PREFIX/bin/c++"
  echo "gsenv: created gcc/g++ symlinks for nvcc"
fi
export CUDAHOSTCXX=$ENV_PREFIX/bin/g++
export CC=$ENV_PREFIX/bin/gcc
export CXX=$ENV_PREFIX/bin/g++

# 16 parallel nvcc jobs got OOM-killed in WSL's 10 GB (silent ninja failure)
export MAX_JOBS=${MAX_JOBS:-4}

# where this package lives
export PKG_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
export SC=$PKG_ROOT/scripts

echo "gsenv: PY=$PY"
echo "gsenv: scripts=$SC"
