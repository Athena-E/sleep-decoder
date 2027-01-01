from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from pathlib import Path
from urllib.request import urlretrieve

BASE = "https://physionet.org/files/sleep-edfx/1.0.0/"


def fetch(line):
    expected, name = line.split()
    path = Path("data", name)
    path.parent.mkdir(parents=True, exist_ok=True)
    source = path if path.exists() else path.with_suffix(".part")
    if source != path:
        urlretrieve(BASE + name, source)
    with source.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {source}")
    source.replace(path)
    print(path, flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch, Path("pilot.sha256").read_text().splitlines()))
