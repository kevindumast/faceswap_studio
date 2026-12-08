"""Télécharge les poids dans models/.

Usage :
  python scripts/download_models.py                # base : détection + ArcFace + inswapper (niveau 1)
  python scripts/download_models.py --level tone   # + segmentation du visage (niveau 2 : teint)
  python scripts/download_models.py --level head   # + LivePortrait et LaMa (niveau 3 : tête complète, ~520 Mo)
  python scripts/download_models.py --level restore  # + modèle de l'option « netteté » (niveaux 1 et 2)
  python scripts/download_models.py --level max    # + tous les modèles FaceFusion du profil « max » (~2 Go)
  python scripts/download_models.py --all

Licence : modèles InsightFace et FaceFusion = usage non commercial uniquement.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import models  # noqa: E402

GROUPS = {"base": "détection + ArcFace + inswapper", "tone": "segmentation du visage (BiSeNet)",
          "head": "LivePortrait + LaMa (tête complète)", "restore": "option « netteté » (niveaux 1 et 2)",
          "engine": "moteur des niveaux 1 et 2 du profil actif", "max": "HyperSwap, AlphaFace, XSeg, hrffa, GPEN (profil « max »)"}
NEEDS = {"tone": ["tone"], "head": ["tone", "head"], "restore": ["restore"], "engine": ["engine"], "max": ["tone", "engine", "max"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", choices=[g for g in GROUPS if g != "base"], help="groupe supplémentaire")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    groups = list(GROUPS) if args.all else ["base"] + (NEEDS[args.level] if args.level else [])
    for group in groups:
        if models.is_ready(group):
            print(f"✓ {group} ({GROUPS[group]}) déjà présent")
            continue
        print(f"↓ {group} ({GROUPS[group]})")
        try:
            models.ensure(group, lambda f: print(f"\r  {f:6.1%}", end="", flush=True))
        except models.DownloadError as exc:
            sys.exit(f"\n{exc}")
        print(f"\n✓ {group}")


if __name__ == "__main__":
    main()
