"""Build the training CSV from the public URL datasets.

The repo ships ``data/sample_urls.csv`` (6k URLs) so training is reproducible
offline and fast enough for CI. ``python -m urlrisk.dataset --full`` rebuilds
the full ~385k-URL training set instead, which is what the headline metrics in
the README were measured on.

Sources
-------
1. PhiUSIIL Phishing URL Dataset (UCI #967): phishing URLs plus bare-domain
   legitimate URLs. Prasad & Chandra (2024), Computers & Security 136, 103545.
   Licensed CC BY 4.0.
2. faizann24 malicious-URL dataset: used only for its ``good`` bucket, which is
   mostly deep links. Without them the model learns a shortcut ("has a path =>
   phishing"), because every legitimate URL in PhiUSIIL is a bare domain.
"""

from __future__ import annotations

import argparse
import csv
import io
import random
import sys
import urllib.request
import zipfile
from pathlib import Path

PHIUSIIL_URL = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
PHIUSIIL_CSV = "PhiUSIIL_Phishing_URL_Dataset.csv"
FAIZANN24_URL = (
    "https://raw.githubusercontent.com/faizann24/"
    "Using-machine-learning-to-detect-malicious-URLs/master/data/data.csv"
)
FAIZANN24_CSV = "faizann24_urls.csv"

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def _fetch(url: str) -> bytes:
    print(f"downloading {url}")
    with urllib.request.urlopen(url, timeout=300) as resp:  # noqa: S310
        return resp.read()


def download(data_dir: Path = DEFAULT_DATA_DIR) -> None:
    """Fetch both source datasets into ``data_dir`` (skips what is there)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    phi = data_dir / PHIUSIIL_CSV
    if not phi.exists():
        with zipfile.ZipFile(io.BytesIO(_fetch(PHIUSIIL_URL))) as zf:
            zf.extract(PHIUSIIL_CSV, data_dir)
        print(f"saved {phi} ({phi.stat().st_size / 1e6:.1f} MB)")
    fz = data_dir / FAIZANN24_CSV
    if not fz.exists():
        fz.write_bytes(_fetch(FAIZANN24_URL))
        print(f"saved {fz} ({fz.stat().st_size / 1e6:.1f} MB)")


def _read_phiusiil(data_dir: Path) -> tuple[list[str], list[str]]:
    """Return (phishing urls, legitimate urls). PhiUSIIL label 0 = phishing."""
    phishing: list[str] = []
    legit: list[str] = []
    with open(data_dir / PHIUSIIL_CSV, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            url = (row.get("URL") or "").strip()
            label = (row.get("label") or "").strip()
            if not url:
                continue
            if label == "0":
                phishing.append(url)
            elif label == "1":
                legit.append(url)
    return phishing, legit


def _read_faizann_good(data_dir: Path) -> list[str]:
    """Legitimate deep links. Its ``bad`` bucket mixes malware and defacement,
    so only ``good`` is used."""
    good: list[str] = []
    with open(data_dir / FAIZANN24_CSV, newline="", encoding="utf-8", errors="replace") as fh:
        for row in csv.DictReader(fh):
            if (row.get("label") or "").strip() == "good":
                url = (row.get("url") or "").strip()
                if url:
                    good.append(url)
    return good


def _with_scheme(urls: list[str], rng: random.Random, https_share: float = 0.7) -> list[str]:
    """Most faizann24 URLs carry no scheme, so parsed they all look like plain
    http. Left that way, "https + real path" would exist only in the phishing
    class and the model would learn another shortcut."""
    out = []
    for url in urls:
        if "://" in url:
            out.append(url)
        else:
            scheme = "https" if rng.random() < https_share else "http"
            out.append(f"{scheme}://{url}")
    return out


def build(
    data_dir: Path = DEFAULT_DATA_DIR,
    out_csv: Path = DEFAULT_DATA_DIR / "sample_urls.csv",
    n_phishing: int | None = 3000,
    n_legit_bare: int | None = 1500,
    n_legit_deep: int | None = 1500,
    seed: int = 42,
    download_if_missing: bool = True,
) -> Path:
    """Write a ``url,label`` CSV (1 = phishing). ``None`` means "use everything"."""
    data_dir = Path(data_dir)
    if download_if_missing and not (data_dir / PHIUSIIL_CSV).exists():
        download(data_dir)

    rng = random.Random(seed)
    phishing, legit_bare = _read_phiusiil(data_dir)
    legit_deep = _with_scheme(_read_faizann_good(data_dir), rng)

    def take(items: list[str], n: int | None) -> list[str]:
        if n is None or n >= len(items):
            return list(items)
        return rng.sample(items, n)

    rows = (
        [(u, 1) for u in take(phishing, n_phishing)]
        + [(u, 0) for u in take(legit_bare, n_legit_bare)]
        + [(u, 0) for u in take(legit_deep, n_legit_deep)]
    )
    rng.shuffle(rows)

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["url", "label"])
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {out_csv}")
    return out_csv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="build the training CSV")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--full",
        action="store_true",
        help="use every available URL (~385k) instead of the 6k sample",
    )
    args = parser.parse_args(argv)
    if args.full:
        out = args.out or args.data_dir / "full_urls.csv"
        build(
            args.data_dir,
            out,
            n_phishing=None,
            n_legit_bare=None,
            n_legit_deep=150_000,
        )
    else:
        out = args.out or args.data_dir / "sample_urls.csv"
        build(args.data_dir, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
