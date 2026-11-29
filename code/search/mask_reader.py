from pathlib import Path

def read_rows(path):
    """Read whitespace-separated rows, ignoring comments and blank lines."""
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            line = line.split("#", 1)[0].strip()
            if line:
                yield number, line.split()
