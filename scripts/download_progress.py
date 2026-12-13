"""Show progress for the source archives in the 2021–2025 build."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_BYTES = {2021: 372_981_760, 2023: 400_906_240, 2024: 203_089_920}
MB = 1_000_000


def downloaded_bytes(year: int) -> int:
    archive = ROOT / f"docs/data/tar/year={year}/english/english.tar"
    for path in (archive, archive.with_suffix(".tar.part"), archive):
        try:
            return path.stat().st_size
        except FileNotFoundError:
            continue
    return 0


def main() -> None:
    total = sum(ARCHIVE_BYTES.values())
    done = 0
    for year, size in ARCHIVE_BYTES.items():
        received = min(downloaded_bytes(year), size)
        done += received
        status = "complete" if received == size else f"{received / size:.1%}"
        print(f"{year}: {received / MB:6.1f} / {size / MB:6.1f} MB  {status}")
    print(f"Total: {done / MB:.1f} / {total / MB:.1f} MB ({done / total:.1%})")
    print(f"Remaining: {(total - done) / MB:.1f} MB")

    manifest = ROOT / "build/manifest_summary.json"
    if manifest.is_file():
        years = json.loads(manifest.read_text(encoding="utf-8"))["per_decision_year"]
        print("Manifest years:", ", ".join(years))
    for label, stage in (("Parsed", "parse"), ("Embedded", "embed")):
        stamps = sorted((ROOT / "build/state").glob(f"{stage}_*.json"))
        years = [path.stem.split("_", 1)[1] for path in stamps]
        print(f"{label}:", ", ".join(years) or "none")


if __name__ == "__main__":
    main()
