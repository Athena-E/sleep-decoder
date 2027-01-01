"""Download Figshare file 59576246 in resumable parts and verify its published MD5."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from pathlib import Path
from urllib.request import Request, urlopen
import shutil
import time

URL = "https://ndownloader.figshare.com/files/59576246"
SIZE = 1647356391
MD5 = "c50548d45b6480701364dee0653b3eec"
DEST = Path("data/sleepgpt.ckpt")
CHUNK = 16 * 1024**2


def part(start):
    end = min(start + CHUNK, SIZE) - 1
    path = DEST.with_suffix(f".{start}.part")
    for attempt in range(5):
        if path.exists() and path.stat().st_size == end-start+1:
            return path
        try:
            req = Request(URL, headers={"Range": f"bytes={start}-{end}"})
            with urlopen(req, timeout=90) as response:
                if response.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
                    raise ValueError("Unexpected range")
                with path.open("wb") as out:
                    shutil.copyfileobj(response, out)
            if path.stat().st_size != end-start+1:
                raise IOError("Short download")
            return path
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def verify(path):
    with path.open("rb") as src:
        if file_digest(src, "md5").hexdigest() != MD5:
            raise ValueError(f"Checksum mismatch for {path}")


if __name__ == "__main__":
    DEST.parent.mkdir(exist_ok=True)
    if DEST.exists():
        verify(DEST)
    else:
        with ThreadPoolExecutor(8) as pool:
            parts = list(pool.map(part, range(0, SIZE, CHUNK)))
        tmp = DEST.with_suffix(".tmp")
        with tmp.open("wb") as out:
            for path in parts:
                with path.open("rb") as src:
                    shutil.copyfileobj(src, out)
        verify(tmp)
        tmp.replace(DEST)
        for path in parts:
            path.unlink()
    print("Verified", DEST)
