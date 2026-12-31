#!/usr/bin/env python3
"""Download the released per-question results and unpack them into results/.

The result data is not kept in the repository. `results/RESULTS.json` names the archive, its size, its SHA-256
and where it is hosted.

    python eval/fetch_results.py                       # download from the address in results/RESULTS.json
    python eval/fetch_results.py --url <link>          # download from another address (a Google Drive share link works)
    python eval/fetch_results.py --file <archive.zip>  # use an archive you downloaded yourself

The archive is checked against the SHA-256 before anything is unpacked. Afterwards:

    export MC_BUNDLE_EXTRACT=$PWD/results
    python eval/analysis_rev/a1_stats.py
"""
import argparse, hashlib, json, os, re, shutil, sys, tempfile, time, urllib.request, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POINTER = ROOT / "results" / "RESULTS.json"


def direct_link(url):
    """A Google Drive share link -> its direct-download form; anything else unchanged."""
    m = re.search(r"drive\.google\.com/(?:file/d/|open\?id=|uc\?(?:export=download&)?id=)([A-Za-z0-9_-]{20,})", url)
    return f"https://drive.usercontent.google.com/download?id={m.group(1)}&export=download&confirm=t" if m else url


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=None)
    ap.add_argument("--file", default=None)
    ap.add_argument("--dest", default=str(ROOT), help="folder to unpack into (the archive holds a results/ folder)")
    ap.add_argument("--no-verify", action="store_true", help="skip the SHA-256 check (not recommended)")
    a = ap.parse_args()
    ptr = json.loads(POINTER.read_text()) if POINTER.exists() else {}
    tmp = None
    if a.file:
        path = a.file
    else:
        url = a.url or ptr.get("url")
        if not url:
            sys.exit(f"No download address is set in {POINTER}. Pass --url <link>, or download the archive and pass --file <archive>.")
        tmp = tempfile.mkdtemp(prefix="mc-results-")
        path = os.path.join(tmp, ptr.get("archive", "memorycraft-results.zip"))
        print(f"downloading {url}")
        req = urllib.request.Request(direct_link(url), headers={"User-Agent": "memorycraft-fetch-results"})
        for attempt in (1, 2, 3):                      # a dropped connection is common on a 30 MB download: try again
            try:
                with urllib.request.urlopen(req) as r, open(path, "wb") as f:
                    shutil.copyfileobj(r, f)
                break
            except Exception as e:
                if attempt == 3:
                    sys.exit(f"The download failed three times ({type(e).__name__}: {e}). Download the archive in a browser and pass --file <archive>.")
                print(f"download interrupted ({type(e).__name__}); trying again ({attempt + 1} of 3)")
                time.sleep(3)
    try:
        if not zipfile.is_zipfile(path):
            sys.exit(f"{path} is not a zip archive (a share page instead of the file?). Download it in a browser and pass --file.")
        if not a.no_verify and ptr.get("sha256"):
            got = sha256(path)
            if got != ptr["sha256"]:
                sys.exit(f"SHA-256 mismatch: expected {ptr['sha256']}, got {got}. Nothing was unpacked.")
            print("SHA-256 verified")
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            bad = [n for n in names if n.startswith("/") or ".." in Path(n).parts or not n.startswith("results/")]
            if bad:
                sys.exit(f"unexpected paths in the archive, nothing unpacked: {bad[:3]}")
            z.extractall(a.dest)
        print(f"unpacked {len(names)} files into {Path(a.dest) / 'results'}")
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
