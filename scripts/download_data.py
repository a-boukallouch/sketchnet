"""Télécharge les dessins QuickDraw des catégories de sketchnet/classes.py.

    python scripts/download_data.py --pretraining        # source mini + 345 catégories (14 Mo)
    python scripts/download_data.py --source full        # bitmaps Google, 10 000 / catégorie
    python scripts/download_data.py --source full --per-class 30000

La source ``full`` ne télécharge que le début de chaque fichier (requête HTTP partielle) :
10 000 dessins pèsent 7,8 Mo au lieu des ~100 Mo du fichier complet.
Données : Google Creative Lab, licence CC BY 4.0.
"""
from __future__ import annotations

import argparse
import io
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from sketchnet.classes import CLASSES  # noqa: E402

RAW = ROOT / "data" / "raw"
NPM_TARBALL = "https://registry.npmjs.org/quickdraw.js/-/quickdraw.js-1.0.6.tgz"
GCS = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{}.npy"


def fetch(url: str, byte_range: tuple[int, int] | None = None) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "sketchnet"})
    if byte_range:
        req.add_header("Range", f"bytes={byte_range[0]}-{byte_range[1]}")
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def lire_entete_npy(octets: bytes) -> tuple[tuple, np.dtype, int]:
    """Lit l'en-tête d'un fichier .npy à partir de ses premiers octets.

    Renvoie (forme du tableau, type des nombres, position où commencent les données).
    On n'utilise que les fonctions publiques de NumPy, qui existent dans toutes les versions.
    """
    tampon = io.BytesIO(octets)
    version = np.lib.format.read_magic(tampon)
    if version == (1, 0):
        forme, _, dtype = np.lib.format.read_array_header_1_0(tampon)
    elif version == (2, 0):
        forme, _, dtype = np.lib.format.read_array_header_2_0(tampon)
    else:
        raise ValueError(f"version de fichier .npy non gérée : {version}")
    return forme, dtype, tampon.tell()


def download_mini() -> None:
    out = RAW / "mini"
    out.mkdir(parents=True, exist_ok=True)
    print("téléchargement du paquet npm quickdraw.js (14 Mo)…")
    archive = tarfile.open(fileobj=io.BytesIO(fetch(NPM_TARBALL)), mode="r:gz")
    for name in CLASSES:
        member = archive.getmember(f"package/src/drawings/{name}.ndjson.gz")
        (out / f"{name}.ndjson.gz").write_bytes(archive.extractfile(member).read())
        print(f"  {name}")


def download_pretraining() -> None:
    """Les 345 catégories du paquet npm, pour le pré-entraînement (même archive de 14 Mo)."""
    out = RAW / "mini_all"
    out.mkdir(parents=True, exist_ok=True)
    archive = tarfile.open(fileobj=io.BytesIO(fetch(NPM_TARBALL)), mode="r:gz")
    count = 0
    for member in archive.getmembers():
        if member.name.startswith("package/src/drawings/") and member.name.endswith(".ndjson.gz"):
            (out / Path(member.name).name).write_bytes(archive.extractfile(member).read())
            count += 1
    print(f"  {count} catégories pour le pré-entraînement")


def download_full(per_class: int) -> None:
    out = RAW / "full"
    out.mkdir(parents=True, exist_ok=True)
    for name in CLASSES:
        url = GCS.format(name.replace(" ", "%20"))
        shape, dtype, offset = lire_entete_npy(fetch(url, (0, 1023)))
        n = min(per_class, shape[0])
        body = fetch(url, (offset, offset + n * 784 - 1))
        arr = np.frombuffer(body, dtype=dtype).reshape(n, 784)
        np.save(out / f"{name}.npy", arr)
        print(f"  {name:10s} {n:6d} dessins ({len(body) / 1e6:.1f} Mo)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["mini", "full"], default="mini")
    parser.add_argument("--per-class", type=int, default=10000)
    parser.add_argument("--pretraining", action="store_true",
                        help="télécharge aussi les 345 catégories pour le pré-entraînement")
    args = parser.parse_args()
    if args.pretraining:
        download_pretraining()
    if args.source == "mini":
        download_mini()
    else:
        download_full(args.per_class)
    print("terminé.")


if __name__ == "__main__":
    main()
