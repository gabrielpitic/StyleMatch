from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

import config

GROUP_LABELS_RO = {
    "Garment Upper body": "Parte superioară",
    "Garment Lower body": "Parte inferioară",
    "Garment Full body": "Ținută întreagă",
    "Shoes": "Încălțăminte",
    "Accessories": "Accesorii",
    "Underwear": "Lenjerie",
    "Swimwear": "Costume de baie",
    "Socks & Tights": "Șosete și ciorapi",
    "Nightwear": "Pijamale",
    "Bags": "Genți",
}


@dataclass
class User:
    name: str
    history: list[tuple[str, str]] = field(default_factory=list)
    questionnaire: dict = field(default_factory=dict)
    customer_id: str | None = None


class Catalog:
    def __init__(self, data_dir: Path | None = None, img_dir: Path | None = None):
        d = data_dir or config.DATA_DIR
        self.img_dir = img_dir or config.IMG_DIR
        self.articles = pd.read_csv(d / "articles.csv", dtype={"article_id": str, "product_code": str},
                                    keep_default_na=False, na_values={"price_mean": [""]})
        self.articles = self.articles.set_index("article_id", drop=False)
        self.customers = pd.read_csv(d / "customers.csv", dtype={"customer_id": str}).set_index("customer_id")
        self.transactions = pd.read_csv(d / "transactions.csv", dtype={"customer_id": str, "article_id": str},
                                        parse_dates=["t_dat"])
        self.ids: list[str] = self.articles["article_id"].tolist()
        self.index: dict[str, int] = {a: i for i, a in enumerate(self.ids)}
        self.n = len(self.ids)

    def col(self, name: str):
        return self.articles[name].to_numpy()

    def image(self, aid: str) -> str | None:
        path = self.img_dir / f"{aid}.jpg"
        return str(path) if path.exists() else None

    def customer_history(self, cid: str, split: str | None = None) -> list[tuple[str, str]]:
        tx = self.transactions[self.transactions["customer_id"] == cid].sort_values("t_dat")
        if split:
            tx = tx[tx["split"] == split]
        return [(a, "purchase") for a in tx["article_id"]]

    def purchases_per_customer(self) -> pd.Series:
        return self.transactions.groupby("customer_id").size().sort_values(ascending=False)
