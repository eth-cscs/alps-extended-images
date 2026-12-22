#!/bin/bash
# Install the apertus-common vLLM plugin from a pinned commit, with the app-local
# patches. The plugin registers the "apertus2" tokenizer mode, renderer,
# reasoning parser and tool parser through vLLM's general_plugins entry point.
#
# Usage: install-apertus-common.sh [extra pip install args...]
# Env:   APERTUS_COMMON_REF (required), APERTUS_COMMON_REPO,
#        APERTUS_COMMON_PATCH_DIR, PYTHON,
#        APERTUS_COMMON_VLLM_CHECK (default 1; 0 skips the checks that import
#        vLLM, for builds where importing vLLM needs a GPU)
set -euo pipefail

ref="${APERTUS_COMMON_REF:?APERTUS_COMMON_REF is required}"
repo="${APERTUS_COMMON_REPO:-https://github.com/swiss-ai/apertus-common.git}"
patch_dir="${APERTUS_COMMON_PATCH_DIR:-/opt/alps/apertus-common-patches}"
python_bin="${PYTHON:-python}"
vllm_check="${APERTUS_COMMON_VLLM_CHECK:-1}"
src_dir=/tmp/apertus-common
constraints=/tmp/apertus-common-constraints.txt

# shellcheck source=/dev/null
source /opt/alps/package-helpers.sh

rm -rf "${src_dir}"
git init -q "${src_dir}"
git -C "${src_dir}" fetch -q --depth 1 "${repo}" "${ref}"
git -C "${src_dir}" checkout -q FETCH_HEAD

shopt -s nullglob
patch_files=("${patch_dir}"/*.patch)
shopt -u nullglob
for patch_file in "${patch_files[@]}"; do
    echo "Applying apertus-common patch: ${patch_file}"
    git -C "${src_dir}" apply --check "${patch_file}"
    git -C "${src_dir}" apply "${patch_file}"
done

# Keep the image's vLLM stack as built: the plugin may only add or upgrade its
# own small dependencies (tokenizers, pydantic, jsonschema).
"${python_bin}" - > "${constraints}" <<'PY'
import importlib.metadata as m

for name in ("vllm", "transformers", "torch"):
    try:
        print(f"{name}=={m.version(name)}")
    except m.PackageNotFoundError:
        pass
PY
cat "${constraints}"

# apertus-common declares Python >=3.13, but the Alps vLLM images run Python
# 3.12. Its source compiles on 3.12, and the image checks import every plugin
# module that vLLM loads.
pip_install "${python_bin}" --no-cache-dir --ignore-requires-python \
    -c "${constraints}" "$@" "${src_dir}[hf]"

rm -rf "${src_dir}" "${constraints}"

# apertus_common.vllm imports nothing from vLLM at module level.
"${python_bin}" - <<'PY'
import importlib.metadata as m

eps = [e for e in m.entry_points(group="vllm.general_plugins") if e.name == "apertus2"]
assert eps, "apertus2 vllm.general_plugins entry point missing"
eps[0].load()
print("apertus-common={}".format(m.version("apertus-common")))
PY

if [[ "${vllm_check}" == "0" ]]; then
    echo "Skipping the apertus-common checks that import vLLM."
    exit 0
fi

# register() only records module paths; vLLM imports them when a server starts
# with --tokenizer-mode/--reasoning-parser/--tool-call-parser apertus2.
"${python_bin}" - <<'PY'
import importlib
import importlib.metadata as m

eps = [e for e in m.entry_points(group="vllm.general_plugins") if e.name == "apertus2"]
eps[0].load()()
for name in ("_tokenizer", "_renderer", "_parser"):
    importlib.import_module(f"apertus_common.vllm.{name}")

from vllm.reasoning import ReasoningParserManager
from vllm.tool_parsers import ToolParserManager

from vllm.parser.parser_manager import ParserManager
from apertus_common.vllm._parser import Apertus2Parser

# Both apertus2 flags must select the one shared engine (vLLM 0.28 does this
# itself; patches/common/apertus-common/0002 restores it on vLLM 0.31).
selected = ParserManager.get_parser(
    tool_parser_name="apertus2",
    reasoning_parser_name="apertus2",
    enable_auto_tools=True,
)
assert selected is Apertus2Parser, selected

print("reasoning parser:", ReasoningParserManager.get_reasoning_parser("apertus2"))
print("tool parser:", ToolParserManager.get_tool_parser("apertus2"))
PY
