"""Read the installed build pins used by the ROCm component checks."""

from pathlib import Path
import subprocess


def read_pins(path: Path, *names: str) -> tuple[str, ...]:
    output = subprocess.check_output(
        ['bash', '-euc', 'source "$1"; shift; for name; do printf "%s\\n" "${!name}"; done',
         'read-primus-pins', str(path), *names],
        text=True,
    )
    values = tuple(output.splitlines())
    assert len(values) == len(names) and all(values), (path, names, values)
    return values
