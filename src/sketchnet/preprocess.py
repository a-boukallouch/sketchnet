"""Normalisation d'un dessin, identique à l'entraînement et dans le navigateur.

Toute source de dessin passe par ici avant d'entrer dans le réseau : bitmaps de Google,
dessins du paquet npm, traits faits à la souris.

Cette fonction est réécrite en JavaScript à l'étape 15. Les deux versions doivent donner
exactement le même résultat.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

SIZE = 28
BOX = 22
SEUIL_ENCRE = 0.08


def dilater(img: np.ndarray) -> np.ndarray:
    """Maximum sur un voisinage en croix : épaissit le trait d'environ un pixel.

    Quatre tranches décalées, aucune boucle. L'image d'entrée ne doit pas être modifiée.

    """
    out = img.copy()
    out[1:, :] = np.maximum(out[1:, :], img[:-1, :])
    out[:-1, :] = np.maximum(out[:-1, :], img[1:, :])
    out[:, 1:] = np.maximum(out[:, 1:], img[:, :-1])
    out[:, :-1] = np.maximum(out[:, :-1], img[:, 1:])
    return out


def normaliser(img: np.ndarray, size: int = SIZE, box: int = BOX,
               epaissir: bool = True) -> np.ndarray:
    """Image (H, W) en [0, 1], encre claire sur fond noir -> image (size, size) en [0, 1].

    1. recadrer sur la boîte englobante des pixels > SEUIL_ENCRE ;
    2. mettre à l'échelle pour que le plus grand côté fasse `box` ;
    3. centrer dans un carré size x size ;
    4. épaissir si demandé, puis ramener le maximum à 1.

    Une image sans encre renvoie une image noire de la bonne forme.

    """
    img = np.asarray(img, dtype=np.float32)
    ys, xs = np.nonzero(img > SEUIL_ENCRE)
    if len(xs) == 0:
        return np.zeros((size, size), dtype=np.float32)

    recadre = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = recadre.shape
    echelle = box / max(h, w)
    nh, nw = max(1, round(h * echelle)), max(1, round(w * echelle))
    im = Image.fromarray((recadre * 255).astype(np.uint8))
    petit = np.asarray(im.resize((nw, nh), Image.BILINEAR), dtype=np.float32) / 255

    out = np.zeros((size, size), dtype=np.float32)
    haut, gauche = (size - nh) // 2, (size - nw) // 2
    out[haut:haut + nh, gauche:gauche + nw] = petit
    if epaissir:
        out = dilater(out)
    pic = out.max()
    return out / pic if pic > 0 else out
