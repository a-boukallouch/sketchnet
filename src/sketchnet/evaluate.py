"""Évaluation sur le paquet de test, jamais vu pendant l'entraînement.

    python -m sketchnet.evaluate

Écrit outputs/metrics.json et les figures outputs/*.png.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from .classes import CLASSES, LABELS_FR  # noqa: E402
from .data import decouper  # noqa: E402
from .model import SketchCNN  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "outputs"


def charger_modele() -> tuple[SketchCNN, dict]:
    """Recharge outputs/sketchnet.pt en mode évaluation, et renvoie aussi le fichier complet
    (graine, source, nombre de dessins : ce qu'il faut pour refaire exactement le même découpage)."""
    ckpt = torch.load(OUT / "sketchnet.pt", weights_only=False)
    modele = SketchCNN(len(ckpt["classes"]))
    modele.load_state_dict(ckpt["state_dict"])
    modele.eval()                                   # le dropout ne fait plus rien
    return modele, ckpt


def confusion(y_vrai: np.ndarray, y_pred: np.ndarray, n: int) -> np.ndarray:
    """Matrice (n, n) d'entiers : M[i, j] = nombre de vrais i prédits j."""
    M = np.zeros((n, n), dtype=int)
    np.add.at(M, (y_vrai, y_pred), 1)               # +1 dans chaque case (vrai, prédit)
    return M


def top_k(probas: np.ndarray, y: np.ndarray, k: int = 3) -> float:
    """Proportion d'exemples dont la vraie classe est parmi les k plus probables."""
    meilleures = np.argsort(-probas, axis=1)[:, :k]   # les k indices les plus probables
    return float((meilleures == y[:, None]).any(axis=1).mean())


def figures(x_test, y_test, probas, pred, matrice) -> None:
    """Enregistre courbes.png, confusion.png, exemples.png et erreurs.png dans outputs/."""
    import matplotlib.pyplot as plt
    noms = [LABELS_FR[c] for c in CLASSES]

    # 1. courbes d'apprentissage
    historique = json.loads((OUT / "history.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(historique["epoque"], historique["train_acc"], lw=2, label="entraînement")
    ax.plot(historique["epoque"], historique["val_acc"], lw=2, label="validation")
    ax.set_xlabel("époque"); ax.set_ylabel("exactitude"); ax.set_ylim(0, 1); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "courbes.png", dpi=130); plt.close(fig)

    # 2. matrice de confusion (normalisée par ligne : chaque ligne somme à 1)
    norme = matrice / matrice.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.imshow(norme, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(noms)), noms, rotation=50, ha="right")
    ax.set_yticks(range(len(noms)), noms)
    for i in range(len(noms)):
        for j in range(len(noms)):
            if matrice[i, j]:
                ax.text(j, i, matrice[i, j], ha="center", va="center", fontsize=7,
                        color="white" if norme[i, j] > 0.5 else "black")
    ax.set_xlabel("prédit"); ax.set_ylabel("vrai")
    fig.tight_layout(); fig.savefig(OUT / "confusion.png", dpi=130); plt.close(fig)

    # 3. huit dessins de test par classe
    fig, axes = plt.subplots(len(CLASSES), 8, figsize=(8, len(CLASSES)))
    for r in range(len(CLASSES)):
        for c, i in enumerate(np.nonzero(y_test == r)[0][:8]):
            axes[r, c].imshow(x_test[i], cmap="gray_r", vmin=0, vmax=1)
        for c in range(8):
            axes[r, c].axis("off")
        axes[r, 0].set_title(noms[r], fontsize=8, loc="left")
    fig.tight_layout(); fig.savefig(OUT / "exemples.png", dpi=110); plt.close(fig)

    # 4. les 24 premiers ratés : vraie classe, prédiction, confiance
    rates = np.nonzero(pred != y_test)[0][:24]
    fig, axes = plt.subplots(3, 8, figsize=(12, 5.4))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), rates):
        ax.imshow(x_test[i], cmap="gray_r", vmin=0, vmax=1)
        ax.set_title(f"{noms[y_test[i]]} → {noms[pred[i]]}\n{probas[i, pred[i]]:.0%}", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "erreurs.png", dpi=110); plt.close(fig)


def evaluer() -> dict:
    """Mesure tout sur le paquet de test, écrit outputs/metrics.json, renvoie le dictionnaire.

    Clés : exactitude, top3, par_classe, confusion, n_test, erreurs, source
    (plus "accuracy", le même nombre sous le nom que lit la page web).
    """
    modele, ckpt = charger_modele()
    paquets = decouper(ckpt["source"], ckpt["par_classe"], ckpt["seed"])   # même découpage
    x_test, y_test = paquets["test"]
    with torch.no_grad():
        probas = torch.softmax(modele(torch.tensor(x_test).unsqueeze(1)), dim=1).numpy()
    pred = probas.argmax(axis=1)

    M = confusion(y_test, pred, len(CLASSES))
    exactitude = float((pred == y_test).mean())
    metriques = {
        "exactitude": exactitude,
        "accuracy": exactitude,
        "top3": top_k(probas, y_test, 3),
        "par_classe": (np.diag(M) / M.sum(axis=1)).tolist(),
        "confusion": M.tolist(),
        "n_test": int(len(y_test)),
        "erreurs": np.nonzero(pred != y_test)[0].tolist(),
        "source": ckpt["source"],
        "preentraine": bool(ckpt.get("preentraine", False)),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(metriques, indent=1), encoding="utf-8")
    figures(x_test, y_test, probas, pred, M)
    return metriques


if __name__ == "__main__":
    m = evaluer()
    print(f"test {m['exactitude']:.1%}   top-3 {m['top3']:.1%}   ({m['n_test']} dessins)")
    for nom, taux in sorted(zip(CLASSES, m["par_classe"]), key=lambda t: t[1]):
        print(f"  {LABELS_FR[nom]:10s} {taux:.2f}")
