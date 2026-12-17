import numpy as np
import pandas as pd

import config
from stylematch.data import Catalog


class Popularity:
    def __init__(self, catalog: Catalog, tx: pd.DataFrame):
        weeks_ago = ((tx["t_dat"].max() - tx["t_dat"]).dt.days // 7).to_numpy()
        idx = tx["article_id"].map(catalog.index).to_numpy()
        self.pop = np.bincount(idx, weights=config.POP_WEEKLY_DECAY ** weeks_ago, minlength=catalog.n)
        order = np.argsort(-self.pop)
        cum = np.cumsum(self.pop[order]) / max(self.pop.sum(), 1e-9)
        self.is_long_tail = np.ones(catalog.n, dtype=bool)
        self.is_long_tail[order[: int((cum <= 0.8).sum()) + 1]] = False

    def scores(self):
        return self.pop, lambda j: "Popular acum printre clienti"
