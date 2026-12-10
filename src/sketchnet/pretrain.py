"""Pré-entraînement sur les 333 autres catégories de QuickDraw.

    python scripts/download_data.py --pretraining
    python -m sketchnet.pretrain

Écrit outputs/pretrained.pt : le corps du réseau, sans la dernière couche.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import augmenter, charger_preentrainement
from .model import SketchCNN

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "outputs"


def preentrainer(par_classe: int = 100, epoques: int = 30, lot: int = 128,
                 taux: float = 3e-3, seed: int = 0) -> dict:
    """Entraîne un SketchCNN sur les autres catégories, sauvegarde le corps du réseau.

    Même boucle qu'à l'étape 11, en plus simple : pas de validation, pas de meilleur
    modèle à garder, on veut juste un corps dégrossi. La sauvegarde ne contient PAS les
    clés "fc2." : cette couche a 333 sorties ici et 12 ensuite.
    """
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    x, y, noms = charger_preentrainement(par_classe, seed)
    x, y = torch.tensor(x).unsqueeze(1), torch.tensor(y)
    print(f"{len(y)} dessins, {len(noms)} catégories")

    modele = SketchCNN(len(noms))
    optimiseur = torch.optim.AdamW(modele.parameters(), lr=taux)
    ordonnanceur = torch.optim.lr_scheduler.OneCycleLR(
        optimiseur, max_lr=taux, total_steps=epoques * math.ceil(len(y) / lot))
    generateur = torch.Generator().manual_seed(seed)
    historique = {"epoque": [], "train_acc": []}
    debut = time.time()

    for epoque in range(1, epoques + 1):
        modele.train()
        ordre = torch.randperm(len(y), generator=generateur)
        justes = 0
        for i in range(0, len(ordre), lot):
            idx = ordre[i:i + lot]
            logits = modele(augmenter(x[idx], generateur))
            perte = F.cross_entropy(logits, y[idx], label_smoothing=0.1)
            optimiseur.zero_grad()
            perte.backward()
            optimiseur.step()
            ordonnanceur.step()
            justes += (logits.argmax(1) == y[idx]).sum().item()
        historique["epoque"].append(epoque)
        historique["train_acc"].append(justes / len(y))
        print(f"époque {epoque:2d} | exactitude {justes / len(y):.1%} | {time.time() - debut:.0f} s")

    corps = {k: v.clone() for k, v in modele.state_dict().items() if not k.startswith("fc2.")}
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": corps, "n_classes": len(noms), "noms": noms}, OUT / "pretrained.pt")
    print("écrit outputs/pretrained.pt (sans fc2)")
    return historique


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--par-classe", type=int, default=100)
    parser.add_argument("--epoques", type=int, default=30)
    parser.add_argument("--lot", type=int, default=128)
    parser.add_argument("--taux", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    preentrainer(args.par_classe, args.epoques, args.lot, args.taux, args.seed)


if __name__ == "__main__":
    main()
