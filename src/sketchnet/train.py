"""Entraînement du réseau.

    python -m sketchnet.train --source full --par-classe 2000 --epoques 25
    python -m sketchnet.train --preentraine          # à partir de l'étape 14

Écrit dans outputs/ : le meilleur modèle (sketchnet.pt) et l'historique (history.json).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .classes import CLASSES
from .data import augmenter, decouper
from .model import SketchCNN

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "outputs"


def mesurer(modele: SketchCNN, x: torch.Tensor, y: torch.Tensor,
            lot: int = 512) -> tuple[float, float]:
    """Perte et exactitude moyennes, en mode évaluation et sans graphe de dérivation."""
    modele.eval()                      # le dropout ne fait plus rien
    perte_totale = 0.0
    justes = 0
    with torch.no_grad():              # pas de graphe : plus rapide, moins de mémoire
        for i in range(0, len(y), lot):                      # par paquets, pour ménager la mémoire
            logits = modele(x[i:i + lot])
            y_lot = y[i:i + lot]
            perte_totale += F.cross_entropy(logits, y_lot, reduction="sum").item()
            justes += (logits.argmax(dim=1) == y_lot).sum().item()
    return perte_totale / len(y), justes / len(y)


def entrainer(source: str = "full", par_classe: int = 2000, epoques: int = 25,
              lot: int = 64, taux: float = 3e-3, seed: int = 0,
              preentraine: bool = False, augmentation: bool = True) -> dict:
    """Entraîne, garde le meilleur modèle sur la validation, écrit outputs/.

    Renvoie l'historique : un dictionnaire de listes, une valeur par époque, plus
    "meilleure_val" et "secondes".

    `preentraine` (étape 14) : part du corps appris par python -m sketchnet.pretrain.
    `augmentation` : déforme les dessins d'entraînement à chaque lot (étape 12).
    """
    # --- reproductibilité : même graine, même résultat --------------------------------
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    debut = time.time()

    # --- données : (n, 28, 28) NumPy -> (n, 1, 28, 28) tenseurs ------------------------
    paquets = decouper(source, par_classe, seed)
    x_train, y_train = (torch.tensor(a) for a in paquets["train"])
    x_val, y_val = (torch.tensor(a) for a in paquets["val"])
    x_train, x_val = x_train.unsqueeze(1), x_val.unsqueeze(1)

    # --- modèle, optimiseur, taux qui varie ------------------------------------------
    modele = SketchCNN(len(CLASSES))
    if preentraine:
        # étape 14 : le corps vient du pré-entraînement, seule la dernière couche est neuve
        etat = torch.load(OUT / "pretrained.pt", weights_only=True)["state_dict"]
        manquants = modele.load_state_dict(etat, strict=False).missing_keys
        print(f"corps pré-entraîné chargé, couches neuves : {manquants}")   # fc2 seulement
        # le corps apprend dix fois moins vite, pour ne pas effacer ce qu'il sait déjà
        corps = [p for n, p in modele.named_parameters() if not n.startswith("fc2.")]
        groupes = [{"params": corps, "lr": taux / 10},
                   {"params": modele.fc2.parameters(), "lr": taux}]
        optimiseur = torch.optim.AdamW(groupes)
        taux_max = [taux / 10, taux]
    else:
        optimiseur = torch.optim.AdamW(modele.parameters(), lr=taux)
        taux_max = taux
    n_lots = math.ceil(len(y_train) / lot)             # nombre de lots par époque
    ordonnanceur = torch.optim.lr_scheduler.OneCycleLR(
        optimiseur, max_lr=taux_max, total_steps=epoques * n_lots)   # doit être EXACT

    generateur = torch.Generator().manual_seed(seed)   # tirages de l'augmentation, reproductibles
    cles = ["epoque", "train_loss", "train_acc", "val_loss", "val_acc", "taux"]
    historique: dict = {c: [] for c in cles}
    meilleure = -1.0
    meilleur_etat = None

    for epoque in range(1, epoques + 1):
        modele.train()
        ordre = torch.randperm(len(y_train))
        for i in range(0, len(ordre), lot):
            idx = ordre[i:i + lot]
            lot_x = x_train[idx]
            if augmentation:                           # étape 12 : sur l'entraînement SEULEMENT
                lot_x = augmenter(lot_x, generateur)
            logits = modele(lot_x)
            perte = F.cross_entropy(logits, y_train[idx], label_smoothing=0.05)
            optimiseur.zero_grad()
            perte.backward()
            optimiseur.step()
            ordonnanceur.step()                        # APRÈS CHAQUE LOT, pas chaque époque

        train_loss, train_acc = mesurer(modele, x_train, y_train)
        val_loss, val_acc = mesurer(modele, x_val, y_val)
        for c, v in zip(cles, [epoque, train_loss, train_acc, val_loss, val_acc,
                               optimiseur.param_groups[0]["lr"]]):
            historique[c].append(v)
        print(f"époque {epoque:2d} | train perte {train_loss:.3f} exactitude {train_acc:.1%}"
              f" | val perte {val_loss:.3f} exactitude {val_acc:.1%}")

        if val_acc > meilleure:                        # on garde le MEILLEUR, pas le dernier
            meilleure = val_acc
            meilleur_etat = {k: v.clone() for k, v in modele.state_dict().items()}

    historique["meilleure_val"] = meilleure
    historique["secondes"] = time.time() - debut

    # --- sauvegardes -------------------------------------------------------------------
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": meilleur_etat, "classes": CLASSES, "source": source,
                "par_classe": par_classe, "seed": seed, "preentraine": preentraine},
               OUT / "sketchnet.pt")
    with open(OUT / "history.json", "w", encoding="utf-8") as f:
        json.dump(historique, f, indent=2, ensure_ascii=False)
    return historique


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["mini", "full"], default="full")
    parser.add_argument("--par-classe", type=int, default=2000)
    parser.add_argument("--epoques", type=int, default=25)
    parser.add_argument("--lot", type=int, default=64)
    parser.add_argument("--taux", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--preentraine", action="store_true",
                        help="part du corps appris par python -m sketchnet.pretrain")
    parser.add_argument("--sans-augmentation", action="store_true",
                        help="désactive les déformations (pour comparer, étape 12)")
    args = parser.parse_args()
    entrainer(args.source, args.par_classe, args.epoques, args.lot, args.taux,
              args.seed, args.preentraine, augmentation=not args.sans_augmentation)


if __name__ == "__main__":
    main()
