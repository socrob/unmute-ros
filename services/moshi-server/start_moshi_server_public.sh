#!/bin/bash
# This is the public-facing version.
set -ex

python_libdir=$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')
export LD_LIBRARY_PATH="${python_libdir}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

set +x
if [[ -n "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
    uvx hf auth login --token "$HUGGING_FACE_HUB_TOKEN"
else
    echo "HUGGING_FACE_HUB_TOKEN is unset; skipping Hugging Face login."
fi
set -x

CARGO_TARGET_DIR=/app/target cargo install --features cuda moshi-server@0.6.4

# Subtle detail here: We use the full path to `moshi-server` because there is a `moshi-server` binary
# from the `moshi` Python package. We'll fix this conflict soon.
"${CARGO_HOME:-$HOME/.cargo}/bin/moshi-server" "$@"