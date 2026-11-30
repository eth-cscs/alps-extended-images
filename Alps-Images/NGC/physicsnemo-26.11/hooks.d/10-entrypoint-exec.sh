#!/usr/bin/env bash
set -euo pipefail

# Preserve the vendor environment setup, then hand signals to the user command.
target="/opt/nvidia/physicsnemo_env.sh"
needle='exec /opt/nvidia/nvidia_entrypoint.sh'

if ! grep -qF "$needle" "$target"; then
    sed -i -e 's|/opt/nvidia/nvidia_entrypoint.sh|exec /opt/nvidia/nvidia_entrypoint.sh|' "$target"
fi
