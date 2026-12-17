import numpy as np

import config
from stylematch.data import GROUP_LABELS_RO, Catalog


class Ontology:
    def __init__(self, catalog: Catalog):
        self.catalog = catalog
        self.item_type = catalog.col("product_type_name")
        self.item_group = catalog.col("product_group_name")

    def interests(self, history, questionnaire: dict) -> dict[str, float]:
        interest: dict[str, float] = {}
        for aid, kind in history:
            i, w = self.catalog.index[aid], config.INTERACTION_WEIGHTS[kind]
            interest[self.item_type[i]] = interest.get(self.item_type[i], 0) + w
            interest[self.item_group[i]] = interest.get(self.item_group[i], 0) + w / 2
        for g in (questionnaire or {}).get("groups", []):
            interest[g] = interest.get(g, 0) + 0.5
        return interest

    def scores(self, history, questionnaire: dict):
        interest = self.interests(history, questionnaire)
        t = np.array([interest.get(x, 0.0) for x in self.item_type])
        g = np.array([interest.get(x, 0.0) for x in self.item_group])

        def explain(j: int) -> str:
            if t[j] >= g[j]:
                return f"Te intereseaza '{self.item_type[j]}'"
            return f"Ti-au placut articole din '{GROUP_LABELS_RO.get(self.item_group[j], self.item_group[j])}'"

        return t + g, explain
