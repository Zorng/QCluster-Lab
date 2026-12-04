"""Download the public dataset once, verifying it before atomic installation."""
from hashlib import sha256
from pathlib import Path
import os
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / 'data/raw/wdbc.data'
EXPECTED = 'd606af411f3e5be8a317a5a8b652b425aaf0ff38ca683d5327ffff94c3695f4a'
URL = 'https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data'

def validate(path):
    if sha256(path.read_bytes()).hexdigest() != EXPECTED:
        raise SystemExit(f'Dataset checksum mismatch: {path}. No dataset file was replaced.')

def main():
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.exists():
        validate(TARGET)
        print('Verified existing WDBC dataset.')
        return
    name = None
    try:
        with urlopen(URL, timeout=60) as source, tempfile.NamedTemporaryFile(dir=TARGET.parent, delete=False) as tmp:
            name = tmp.name
            while chunk := source.read(65536):
                tmp.write(chunk)
        validate(Path(name))
        try:
            os.link(name, TARGET)  # Atomic and never replaces a file created concurrently.
        except FileExistsError:
            validate(TARGET)
        print('Downloaded and verified WDBC dataset.')
    finally:
        if name is not None:
            Path(name).unlink(missing_ok=True)

if __name__ == '__main__':
    main()
