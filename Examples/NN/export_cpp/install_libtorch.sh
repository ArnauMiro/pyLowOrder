#!/bin/bash
#
# Download libtorch (the C++ distribution of PyTorch) into ./libtorch.
# Its version must match the torch version used to export the model.
#
# Usage: install_libtorch.sh [version] [platform]
#   version   torch version, e.g. 2.15.0 (default: the version of the installed torch)
#   platform  cpu, cu132, ... (default: cpu)
#
# Last rev: 08/12/2026
set -e

VERS=${1:-$(python3 -c "import torch; print(torch.__version__.split('+')[0])")}
PLAT=${2:-cpu}
URL=https://download.pytorch.org/libtorch/${PLAT}/libtorch-shared-with-deps-${VERS}%2B${PLAT}.zip

wget -O libtorch.zip ${URL}
unzip -q -o libtorch.zip
rm libtorch.zip
echo "libtorch ${VERS}+${PLAT} installed in ${PWD}/libtorch"
