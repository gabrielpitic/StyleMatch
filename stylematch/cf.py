import numpy as np
import pandas as pd
from scipy import sparse

import config
from stylematch.data import Catalog


class ItemCF:
    def __init__(self, catalog: Catalog, tx: pd.DataFrame):
        self.catalog = catalog
        users = tx["customer_id"].astype("category")
        R = sparse.csr_matrix((np.ones(len(tx)), (users.cat.codes, tx["article_id"].map(catalog.index))),
                              shape=(len(users.cat.categories), catalog.n))
        R.data[:] = 1.0
        co = (R.T @ R).toarray()
        norms = np.sqrt(np.diag(co))
        with np.errstate(divide="ignore", invalid="ignore"):
            S = np.nan_to_num(co / np.outer(norms, norms))
        np.fill_diagonal(S, 0.0)
        k = min(config.CF_NEIGHBOURS, catalog.n - 1)
        thresh = -np.partition(-S, k, axis=1)[:, k][:, None]
        S[S < thresh] = 0.0
        self.S = S

    def scores(self, history: list[tuple[str, str]]):
        s = np.zeros(self.catalog.n)
        best = np.zeros(self.catalog.n)
        source = np.full(self.catalog.n, -1)
        for aid, kind in history:
            c = config.INTERACTION_WEIGHTS[kind] * self.S[self.catalog.index[aid]]
            s += c
            better = c > best
            best[better], source[better] = c[better], self.catalog.index[aid]

        def explain(j: int) -> str:
            name = self.catalog.articles.iloc[source[j]]["prod_name"]
            return f"Cine a cumpărat „{name}” a cumpărat și asta"

        return s, explain

    def similar(self, aid: str, n: int = 6) -> list[str]:
        row = self.S[self.catalog.index[aid]]
        return [self.catalog.ids[j] for j in np.argsort(-row)[:n] if row[j] > 0]
