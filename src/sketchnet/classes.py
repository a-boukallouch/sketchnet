"""Les catégories reconnues et leurs noms en français.

Les noms anglais sont ceux des fichiers de Google : ils servent de clé de téléchargement
et d'ordre de référence. L'ordre fixe l'indice de chaque classe (airplane = 0) ; le changer
rendrait inutilisables les modèles déjà entraînés.
"""
from __future__ import annotations

CLASSES: list[str] = [
    "airplane", "bicycle", "car", "cat", "dog", "fish",
    "flower", "house", "star", "sun", "tree", "umbrella",
]

LABELS_FR: dict[str, str] = {
    "airplane": "avion", "bicycle": "vélo", "car": "voiture", "cat": "chat",
    "dog": "chien", "fish": "poisson", "flower": "fleur", "house": "maison",
    "star": "étoile", "sun": "soleil", "tree": "arbre", "umbrella": "parapluie",
}

assert set(CLASSES) == set(LABELS_FR), "une classe n'a pas de traduction"
