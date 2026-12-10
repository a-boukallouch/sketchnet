"""Chargement des dessins, découpage, augmentation.

Rempli en trois fois : `charger_classe` et `decouper` à l'étape 05, `augmenter` à l'étape 12,
`charger_preentrainement` à l'étape 14.

Deux sources, selon ce que scripts/download_data.py a téléchargé :

* ``full``  — bitmaps officiels de Google, data/raw/full/<nom>.npy, entiers 0-255 ;
* ``mini``  — 100 dessins par catégorie, data/raw/mini/<nom>.ndjson.gz, une liste de
  784 nombres par ligne, déjà entre 0 et 1.
"""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .classes import CLASSES
from .preprocess import normaliser

ROOT = Path(__file__).resolve().parent.parent.parent
RAW = ROOT / "data" / "raw"

Paquets = dict[str, tuple[np.ndarray, np.ndarray]]


# --- étape 05 --------------------------------------------------------------

def charger_classe(source: str, nom: str, par_classe: int) -> np.ndarray:
    """Les `par_classe` premiers dessins d'une catégorie : (n, 28, 28), float32 dans [0, 1].

    Lève FileNotFoundError avec un message qui dit quoi lancer, si le fichier manque.

    """
    if source == "full":
        chemin = RAW / "full" / f"{nom}.npy"
    elif source == "mini":
        chemin = RAW / "mini" / f"{nom}.ndjson.gz"
    else:
        raise ValueError(f"source inconnue : {source!r} (mini ou full)")
    if not chemin.exists():
        raise FileNotFoundError(f"{chemin} absent : lancer d'abord scripts/download_data.py")

    if source == "full":
        brut = np.load(chemin)[:par_classe].astype(np.float32) / 255
    else:
        with gzip.open(chemin, "rt") as f:
            lignes = [json.loads(l) for l in f if l.strip()][:par_classe]
        brut = np.asarray(lignes, dtype=np.float32)
    return brut.reshape(-1, 28, 28)


def decouper(source: str = "full", par_classe: int = 2000, seed: int = 0,
             fractions: tuple[float, float] = (0.70, 0.15)) -> Paquets:
    """Charge, normalise et découpe chaque catégorie en train / val / test.

    Le découpage est stratifié (fait classe par classe) et déterministe (il ne dépend que
    de `seed`). Renvoie {"train": (x, y), "val": (x, y), "test": (x, y)} avec x de forme
    (n, 28, 28) en float32 et y de forme (n,) en int64.

    """
    rng = np.random.default_rng(seed)
    paquets = {"train": ([], []), "val": ([], []), "test": ([], [])}

    for etiquette, nom in enumerate(CLASSES):
        brut = charger_classe(source, nom, par_classe)
        images = np.stack([normaliser(b) for b in brut])

        ordre = rng.permutation(len(images))
        n_train = int(round(fractions[0] * len(images)))
        n_val = int(round(fractions[1] * len(images)))
        coupes = {
            "train": ordre[:n_train],
            "val": ordre[n_train:n_train + n_val],
            "test": ordre[n_train + n_val:],
        }
        for nom_paquet, choix in coupes.items():
            paquets[nom_paquet][0].append(images[choix])
            paquets[nom_paquet][1].append(np.full(len(choix), etiquette, dtype=np.int64))

    return {k: (np.concatenate(x), np.concatenate(y)) for k, (x, y) in paquets.items()}


# --- étape 12 --------------------------------------------------------------

def augmenter(x: torch.Tensor, generateur: torch.Generator) -> torch.Tensor:
    """Déformations aléatoires d'un lot (N, 1, 28, 28).

    Rotation +-15 degrés, échelle 0,85 à 1,15, léger cisaillement, translation +-2 pixels,
    et un épaississement du trait une fois sur trois. Chaque dessin du lot reçoit sa propre
    déformation. Toutes les valeurs aléatoires viennent de `generateur` (reproductible).
    L'entrée n'est pas modifiée.
    """
    n = x.shape[0]

    def tirer(bas: float, haut: float) -> torch.Tensor:
        """n nombres tirés uniformément entre bas et haut, un par dessin."""
        return (bas + (haut - bas) * torch.rand(n, generator=generateur)).to(x.device, x.dtype)

    angle = tirer(-math.radians(15), math.radians(15))   # rotation, en radians
    s = tirer(0.85, 1.15)                                 # échelle
    cis = tirer(-0.10, 0.10)                              # cisaillement léger
    tx = tirer(-0.14, 0.14)                               # 0,14 en coordonnées normalisées ~ 2 pixels
    ty = tirer(-0.14, 0.14)

    # Une seule matrice 2x3 par dessin : rotation, échelle, cisaillement et translation
    # composés en une seule interpolation (donc un seul flou). Le "/ s" est voulu : la matrice
    # dit où aller CHERCHER le pixel, donc diviser par s agrandit.
    theta = torch.zeros(n, 2, 3, dtype=x.dtype, device=x.device)
    theta[:, 0, 0] = torch.cos(angle) / s
    theta[:, 0, 1] = -torch.sin(angle) / s + cis
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = torch.sin(angle) / s
    theta[:, 1, 1] = torch.cos(angle) / s
    theta[:, 1, 2] = ty

    grille = F.affine_grid(theta, list(x.shape), align_corners=False)
    sortie = F.grid_sample(x, grille, align_corners=False)   # bords remplis de 0 (fond)

    # Épaississement du trait pour environ un dessin sur trois : max-pool 3x3 de pas 1.
    epais = F.max_pool2d(sortie, 3, stride=1, padding=1)
    masque = (torch.rand(n, generator=generateur) < 1 / 3).to(x.device).view(n, 1, 1, 1)
    sortie = torch.where(masque, epais, sortie)

    return sortie.clamp(0.0, 1.0)     # l'interpolation peut dépasser légèrement [0, 1]


# --- étape 14 --------------------------------------------------------------

def charger_preentrainement(par_classe: int = 100, seed: int = 0):
    """Les dessins des 333 autres catégories.

    Lit data/raw/mini_all, EXCLUT nos 12 classes (sinon un dessin du test aurait pu être vu
    pendant le pré-entraînement), normalise comme d'habitude, et renvoie (x, y, noms)
    mélangés avec une graine fixe.
    """
    dossier = RAW / "mini_all"
    if not dossier.exists():
        raise FileNotFoundError(f"{dossier} absent : lancer scripts/download_data.py --pretraining")
    toutes = sorted(p.name[:-len(".ndjson.gz")] for p in dossier.glob("*.ndjson.gz"))
    noms = [n for n in toutes if n not in CLASSES]          # nos classes sont exclues

    xs, ys = [], []
    for etiquette, nom in enumerate(noms):
        with gzip.open(dossier / f"{nom}.ndjson.gz", "rt") as f:
            lignes = [json.loads(l) for l in f if l.strip()][:par_classe]
        brut = np.asarray(lignes, dtype=np.float32).reshape(-1, 28, 28)
        xs.append(np.stack([normaliser(b) for b in brut]))
        ys.append(np.full(len(brut), etiquette, dtype=np.int64))

    x, y = np.concatenate(xs), np.concatenate(ys)
    ordre = np.random.default_rng(seed).permutation(len(y))
    return x[ordre], y[ordre], noms
