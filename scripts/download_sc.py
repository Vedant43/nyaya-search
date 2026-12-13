"""Download the AWS Open Data 'Indian Supreme Court Judgments' bucket (public, no credentials).

Downloads metadata first (small), then English tars, then regional tars.
Resumable: files whose local size matches the S3 size are skipped; partial
downloads are written to *.part and restarted.

Use --years for just the Parquet metadata and English PDF archives for the
selected source years. --dry-run lists the remaining files and bytes.

Usage: python scripts/download_sc.py [--years 2021-2025] [--dry-run]
                                    [--dest docs] [--workers 4] [--skip-regional]
"""
import argparse
import concurrent.futures as cf
import os
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

BUCKET = "https://indian-supreme-court-judgments.s3.ap-south-1.amazonaws.com/"
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


def list_objects(prefix):
    token = None
    while True:
        q = {"list-type": "2", "prefix": prefix}
        if token:
            q["continuation-token"] = token
        for attempt in range(1, 6):
            try:
                root = ET.fromstring(urllib.request.urlopen(BUCKET + "?" + urllib.parse.urlencode(q), timeout=60).read())
                break
            except Exception as e:  # noqa: BLE001
                print(f"[list retry {attempt}/5] {prefix}: {e}", flush=True)
                time.sleep(3 * attempt)
        else:
            raise RuntimeError(f"listing failed for {prefix}")
        for c in root.findall(NS + "Contents"):
            yield c.find(NS + "Key").text, int(c.find(NS + "Size").text)
        token = root.findtext(NS + "NextContinuationToken")
        if not token:
            return


def has_download(path, size):
    return os.path.isfile(path) and os.path.getsize(path) == size


def fetch(key, size, dest, retries=5):
    path = os.path.join(dest, *key.split("/"))
    if has_download(path, size):
        return key, "skip"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    part = path + ".part"
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(BUCKET + urllib.parse.quote(key), timeout=120) as r, open(part, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            if os.path.getsize(part) != size:
                raise IOError(f"size mismatch {os.path.getsize(part)} != {size}")
            os.replace(part, path)
            return key, "ok"
        except Exception as e:  # noqa: BLE001
            print(f"[retry {attempt}/{retries}] {key}: {e}", flush=True)
            time.sleep(2 * attempt)
    return key, "FAILED"


def year_objects(years):
    """Locate only the files consumed by the manifest and PDF parser."""
    for year in years:
        for key in (
            f"metadata/parquet/year={year}/metadata.parquet",
            f"data/tar/year={year}/english/english.tar",
        ):
            size = next((size for name, size in list_objects(key) if name == key), None)
            if size is None:
                raise RuntimeError(f"Source archive is missing: {key}")
            yield key, size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="docs")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-regional", action="store_true")
    ap.add_argument("--years", help="source years, e.g. 2021,2023-2024 (English PDFs and Parquet)")
    ap.add_argument("--dry-run", action="store_true", help="list remaining downloads without fetching")
    a = ap.parse_args()

    if a.years is not None:
        from nyaya.build import parse_years

        try:
            years = parse_years(a.years)
        except (ValueError, argparse.ArgumentTypeError) as exc:
            ap.error(f"--years: {exc}")
        downloads = [("selected years", list(year_objects(years)))]
    else:
        groups = [("metadata/parquet/", None), ("metadata/json/", None), ("metadata/tar/", None),
                  ("data/tar/", "/english/")]
        if not a.skip_regional:
            groups.append(("data/tar/", "/regional/"))
        downloads = (
            (f"{prefix} {language or ''}".rstrip(),
             [(key, size) for key, size in list_objects(prefix) if language is None or language in key])
            for prefix, language in groups
        )

    failed = []
    for label, objects in downloads:
        pending = [(key, size) for key, size in objects
                   if not has_download(os.path.join(a.dest, *key.split("/")), size)]
        total = sum(size for _, size in pending)
        print(f"== {label}: {len(pending)} downloads, {total / 1e9:.2f} GB, "
              f"{len(objects) - len(pending)} already present", flush=True)
        if a.dry_run:
            for key, size in pending:
                print(f"{size:>12,} bytes  {key}")
            continue
        done_bytes = 0
        with cf.ThreadPoolExecutor(a.workers) as ex:
            futs = {ex.submit(fetch, key, size, a.dest): size for key, size in pending}
            for fut in cf.as_completed(futs):
                key, status = fut.result()
                done_bytes += futs[fut]
                if status == "FAILED":
                    failed.append(key)
                if status != "skip":
                    print(f"{status:6} {done_bytes / 1e9:7.2f}/{total / 1e9:.2f} GB  {key}", flush=True)
    if not a.dry_run:
        print("FAILED:", failed if failed else "none", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
