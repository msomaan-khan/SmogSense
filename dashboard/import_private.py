"""Copy only verified data and weights from the original private demo ZIP."""
from pathlib import Path
import argparse
import hashlib
import zipfile

ROOT = Path(__file__).resolve().parent
FILES = {
    "example.csv": "0b29b1580a20e83ddc7b81ee5d128e88b837fd8e293d4a4dd772bfaa959531d5",
    "data/station_assignments.csv": "6d8aa2d08bdd411a8ddd0f1b4f470091f0729d2be21ff99d0ce9dc26a301cdf7",
    "data/spatial_weights_v2.csv": "31ebb6bd89b8666827e9d1276eca72f3909ab5a10feafd2244d66185d7fa2d63",
    "data/replay.csv.gz": "dbfc77db3488f3e273c8597df633cfa740e8102240780d25dc5ead6722078a49",
    "data/history.csv": "59da908ff859b67702ad639b6a1f046ba724c8814cc1e8d7669f61b1a1ef8195",
    "weights/Interval42.pt": "e7ae671e13c00723ddc4d67f95d214042b722865ff337b30f11859b2b3d3f5db",
    "weights/JEPA2026.pt": "f239f19fbe08a2ca3eb1f1359fba907a3306199e58c99cafff2946e6c5683ab1",
    "weights/Alert42.pt": "8c2a5d4f567565f75dec89ed97d86622c304f02161a8b76a4800543ef29402e3",
    "weights/Interval2026.pt": "9c062e895507e4f766b665d71351d71d768d9222c0dfc86d5fd8a6b5ebd81b7b",
    "weights/Interval123.pt": "96fe26b0051cf1d4ccdc219d281b8375ff3231027965b9e829dc665afa74ac21",
    "weights/JEPA42.pt": "ded20e4a717f7f867e270545112d3b247d567321086537f5e0a526297f766033",
    "weights/JEPA123.pt": "d8a10b7f50d10d998d09a823d225370637411cde76d22930ed1e7c008433f2dd"
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as z:
        contents = {}
        for name, digest in FILES.items():
            data = z.read("SmogSense/" + name)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected private artifact {name}")
            dest = ROOT / name
            if dest.exists() and dest.read_bytes() != data:
                raise FileExistsError(f"Refusing to overwrite {dest}")
            contents[dest] = data
        for dest, data in contents.items():
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(data)
    print("Installed", len(contents), "verified files locally.")


if __name__ == "__main__":
    main()
