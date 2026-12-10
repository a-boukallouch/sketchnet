"""Construit le site web/index.html à partir du modèle entraîné.

    python -m sketchnet.export_web

Le site est un seul fichier, sans serveur ni bibliothèque : les poids du réseau y sont
inclus en base64 et le réseau est réécrit en JavaScript. Pour s'assurer que cette
réécriture est fidèle, quelques dessins de test et leurs probabilités calculées par
PyTorch sont inclus : la page les recalcule au chargement et affiche l'écart.
"""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .classes import CLASSES, LABELS_FR
from .data import decouper
from .model import SketchCNN

ROOT = Path(__file__).resolve().parent.parent.parent
OUT, WEB, PHOTOS = ROOT / "outputs", ROOT / "web", ROOT / "photos"

# Réglages de départ de chaque photo d'exemple, trouvés en balayant les paramètres.
# mode : "edges" (bords, pour une photo) ou "dark" (traits sombres, pour un dessin)
# crop : zone gardée, en fractions de la largeur et de la hauteur (x0, y0, x1, y1)
REGLAGES_PHOTOS = {
    "maison_dessin": {"mode": "dark", "keep": 3, "detail": 50, "dil": False, "crop": [0.22, 0.0, 0.98, 0.86]},
    "chat":          {"mode": "dark", "keep": 21, "detail": 50, "dil": False},
    "tournesol":     {"mode": "edges", "keep": 8, "detail": 65, "dil": True},
    "villa":         {"mode": "edges", "keep": 5, "detail": 45, "dil": False},
    "chien":         {"mode": "edges", "keep": 1, "detail": 75, "dil": True},
}
ORDRE_PHOTOS = ["maison_dessin", "chat", "tournesol", "villa", "chien"]


def b64(arr: np.ndarray) -> str:
    """Un tableau NumPy vers une chaîne base64, telle que le JavaScript la relise.

    La page fait l'inverse avec `atob` puis `new Float32Array(u.buffer)` : les octets
    doivent donc être contigus et dans le type exact attendu ("<f4" pour les poids,
    uint8 pour les images).
    """
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode()


def autotest(x_test: np.ndarray, probas: np.ndarray, n: int = 6) -> list[dict]:
    """Six dessins de test et leurs probabilités calculées par PyTorch.

    La page les recalcule avec le réseau JavaScript et affiche l'écart maximum : c'est
    ce qui prouve que la réécriture est fidèle.
    """
    rng = np.random.default_rng(0)
    choix = rng.choice(len(x_test), size=n, replace=False)
    return [{"x": b64(x_test[i].astype("<f4")), "p": probas[i].tolist()} for i in choix]


def photo_b64(path: Path) -> str:
    im = Image.open(path).convert("RGB")
    im.thumbnail((460, 460), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=78, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def construire_donnees() -> dict:
    ckpt = torch.load(OUT / "sketchnet.pt", weights_only=False)
    model = SketchCNN(len(CLASSES))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    weights = {k: b64(v.numpy().astype("<f4")) for k, v in model.state_dict().items()}
    splits = decouper(ckpt["source"], ckpt["par_classe"], ckpt["seed"])
    x_train, y_train = splits["train"]
    x_test, y_test = splits["test"]

    with torch.no_grad():
        probs = torch.softmax(model(torch.tensor(x_test).unsqueeze(1)), 1).numpy()
    pred = probs.argmax(1)

    samples = {}
    for k, name in enumerate(CLASSES):
        sel = np.nonzero(y_train == k)[0][:8]
        samples[name] = b64((x_train[sel] * 255).round().astype(np.uint8))

    errors = [{"img": b64((x_test[i] * 255).round().astype(np.uint8)), "y": int(y_test[i]),
               "p": int(pred[i]), "conf": float(probs[i, pred[i]])}
              for i in np.nonzero(pred != y_test)[0][:24]]

    selftest = autotest(x_test, probs)

    photos = [{"name": n, "src": photo_b64(PHOTOS / f"{n}.jpg"), **REGLAGES_PHOTOS.get(n, {})}
              for n in ORDRE_PHOTOS if (PHOTOS / f"{n}.jpg").exists()]

    n_pretrain = 0
    pre = ROOT / "data" / "raw" / "mini_all"
    if (ckpt.get("preentraine") or (OUT / "pretrained.pt").exists()) and pre.exists():
        n_pretrain = 100 * len([p for p in pre.glob("*.ndjson.gz")
                                if p.name[:-len(".ndjson.gz")] not in CLASSES])

    read = lambda name: json.loads((OUT / name).read_text()) if (OUT / name).exists() else None
    history = read("history.json")
    return {
        "classes": CLASSES, "labels_fr": LABELS_FR, "weights": weights,
        "n_params": model.n_parametres, "n_train": int(len(y_train)), "n_pretrain": n_pretrain,
        "metrics": read("metrics.json"), "metrics_scratch": read("metrics_scratch.json") or read("metrics.json"),
        "history": history, "history_scratch": read("history_scratch.json") or history,
        "metrics_transfert": read("metrics_transfert.json"), "history_transfert": read("history_transfert.json"),
        "samples": samples, "errors": errors, "selftest": selftest, "photos": photos,
    }


def main() -> None:
    template = (WEB / "template.html").read_text(encoding="utf-8")
    polybrush = (WEB / "polybrush.js").read_text(encoding="utf-8")
    reseau = (WEB / "reseau.js").read_text(encoding="utf-8")
    data = construire_donnees()
    body = (template
            .replace("/*__DATA__*/", "window.SK = " + json.dumps(data, ensure_ascii=False) + ";")
            .replace("/*__POLYBRUSH__*/", polybrush)
            .replace("/*__RESEAU__*/", reseau))
    page = ('<!doctype html>\n<html lang="fr">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
            '</head>\n<body>\n' + body + '\n</body>\n</html>\n')
    (WEB / "index.html").write_text(page, encoding="utf-8")
    print(f"web/index.html écrit ({len(page) / 1024:.0f} ko) — ouvre-le dans un navigateur.")


if __name__ == "__main__":
    main()
