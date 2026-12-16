import numpy as np

import config
from stylematch.cf import ItemCF
from stylematch.content import ContentModel
from stylematch.context import multipliers, tags_of
from stylematch.data import Catalog, User
from stylematch.ontology import Ontology
from stylematch.popularity import Popularity

SOURCES = {"pop": "Popularitate", "cf": "Filtrare colaborativă", "cb": "Conținut (TF-IDF)", "ont": "Ontologie"}


def weights_for(n_interactions: int) -> dict[str, float]:
    return [w for threshold, w in config.WEIGHT_REGIMES if n_interactions >= threshold][-1]


def minmax(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    lo, hi = x[mask].min(), x[mask].max()
    return np.where(mask, (x - lo) / (hi - lo), 0.0) if hi > lo else np.zeros_like(x, dtype=float)


class Hybrid:
    def __init__(self, catalog: Catalog, split: str = "all"):
        tx = catalog.transactions
        if split == "train":
            tx = tx[tx["split"] == "train"]
        self.catalog = catalog
        self.pop = Popularity(catalog, tx)
        self.cf = ItemCF(catalog, tx)
        self.content = ContentModel(catalog)
        self.ontology = Ontology(catalog)
        self.tags = [tags_of(t) for t in catalog.col("product_type_name")]
        self.is_new = catalog.col("is_new").astype(bool)

    def recommend(self, user: User, weather: dict | None = None, k: int = config.K,
                  only: str | None = None) -> tuple[list[dict], dict]:
        cat, q = self.catalog, user.questionnaire
        mask = np.ones(cat.n, dtype=bool)
        if q.get("dept"):
            mask &= cat.col("index_group_name") == q["dept"]
        for aid, kind in user.history:
            if kind in ("purchase", "cart"):
                mask[cat.index[aid]] = False

        raw = {"pop": self.pop.scores(), "cf": self.cf.scores(user.history),
               "cb": self.content.scores(user.history, q), "ont": self.ontology.scores(user.history, q)}
        norm = {s: minmax(raw[s][0], mask) for s in SOURCES}

        weights = weights_for(len(user.history)) if only is None else {s: float(s == only) for s in SOURCES}
        active = {s: w for s, w in weights.items() if w > 0 and norm[s].max() > 0} or {"pop": 1.0}
        weights = {s: active.get(s, 0.0) / sum(active.values()) for s in SOURCES}

        base = sum(weights[s] * norm[s] for s in SOURCES)
        mult, weather_text = multipliers(self.tags, weather)
        final = np.where(mask, base * mult, -np.inf)

        recs = []
        for j in np.argsort(-final)[:k]:
            contrib = {s: weights[s] * norm[s][j] for s in SOURCES}
            best = max(contrib, key=contrib.get)
            reasons = [raw[best][1](j)]
            if mult[j] > 1:
                reasons.append(f"Potrivit vremii: {weather_text}")
            recs.append({
                "article_id": cat.ids[j], "score": float(final[j]), "reasons": reasons,
                "is_new": bool(self.is_new[j]), "long_tail": bool(self.pop.is_long_tail[j]),
                "breakdown": {s: (weights[s], float(norm[s][j]), float(contrib[s])) for s in SOURCES},
                "weather": float(mult[j]),
            })
        return recs, weights
