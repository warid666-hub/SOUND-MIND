"""Download ESC-50 (about 600 MB) and unpack audio + metadata into ./data."""
import urllib.request, zipfile, sys, ssl
import certifi
import config as C

URL = "https://github.com/karoldvl/ESC-50/archive/master.zip"
dest = C.ROOT / "data"
dest.mkdir(exist_ok=True)
zip_path = dest / "esc50.zip"

if not C.META.exists():
    ctx = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(URL, context=ctx) as r, open(zip_path, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            sys.stdout.write(f"\rDownloading... {done * 100 // max(total, 1)}%")
    print("\nExtracting...")
    with zipfile.ZipFile(zip_path) as z:
        for n in z.namelist():
            if "/audio/" in n or "/meta/" in n:
                z.extract(n, dest)
    zip_path.unlink()
print("ESC-50 ready at", C.ESC_DIR)