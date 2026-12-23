"""Règles métier de HousePrice AI : champs nécessaires et quartiers autorisés."""

REQUIRED_FIELDS = [
    "area_m2",
    "bedrooms",
    "bathrooms",
    "age_years",
    "distance_center_km",
    "neighborhood",
]

ALLOWED_NEIGHBORHOODS = {
    "Ain Sebaa",
    "Centre",
    "Maarif",
    "Sidi Maarouf",
}


def missing_fields(values: dict) -> list[str]:
    """Retourne les champs nécessaires dont la valeur est absente (None)."""
    return [name for name in REQUIRED_FIELDS if values.get(name) is None]


def is_allowed_neighborhood(neighborhood: str | None) -> bool:
    """Vérifie si le quartier appartient aux catégories connues du modèle."""
    if neighborhood is None:
        return True
    return neighborhood.strip() in ALLOWED_NEIGHBORHOODS
