import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stylematch.data import Catalog
from stylematch.hybrid import Hybrid

TYPES = {
    "Garment Upper body": ["Sweater", "T-shirt", "Coat", "Hoodie"],
    "Garment Lower body": ["Trousers", "Shorts"],
    "Shoes": ["Boots", "Sandals"],
    "Garment Full body": ["Dress"],
    "Accessories": ["Scarf"],
}
COLOURS = ["Black", "White", "Blue", "Red"]


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory) -> Path:
    rng = np.random.default_rng(0)
    d = tmp_path_factory.mktemp("data")
    rows, n = [], 0
    for group, types in TYPES.items():
        for t in types:
            for k in range(5):
                n += 1
                rows.append({
                    "article_id": f"{n:010d}", "product_code": f"{n:07d}", "prod_name": f"{t} {k}",
                    "product_type_name": t, "product_group_name": group,
                    "graphical_appearance_name": "Solid", "colour_group_name": COLOURS[k % 4],
                    "perceived_colour_value_name": "Medium", "perceived_colour_master_name": COLOURS[k % 4],
                    "department_name": "Dept", "index_name": "Idx",
                    "index_group_name": "Ladieswear" if k % 2 == 0 else "Menswear",
                    "section_name": "Section", "garment_group_name": "Garment",
                    "detail_desc": "" if (t == "Scarf" and k == 0) else f"a {t.lower()} made of soft cotton",
                    "price_mean": 0.01 * (k + 1),
                    "is_new": int(t == "Sweater" and k == 4), "pop_count": 0,
                })
    arts = pd.DataFrame(rows)
    by_type = {t: arts.loc[arts["product_type_name"] == t, "article_id"].tolist() for t in arts["product_type_name"]}
    tx = []
    start = pd.Timestamp("2020-07-01")
    for c in range(60):
        cid = f"c{c:03d}"
        pair = [("Trousers", "Boots"), ("Dress", "Sandals"), ("T-shirt", "Shorts")][c % 3]
        for _ in range(3):
            for t in pair:
                aid = by_type[t][int(rng.integers(0, 4))]
                day = start + pd.Timedelta(days=int(rng.integers(0, 84)))
                tx.append({"t_dat": day.date(), "customer_id": cid, "article_id": aid, "price": 0.02,
                           "sales_channel_id": 2})
    tx = pd.DataFrame(tx)
    tx["split"] = np.where(pd.to_datetime(tx["t_dat"]) >= pd.Timestamp("2020-09-16"), "test", "train")
    arts["pop_count"] = arts["article_id"].map(tx.groupby("article_id").size()).fillna(0).astype(int)
    custs = pd.DataFrame({"customer_id": [f"c{c:03d}" for c in range(60)],
                          "age": [25 + c % 30 for c in range(60)],
                          "age_bucket": ["25-34" if c % 2 else "35-44" for c in range(60)],
                          "club_member_status": "ACTIVE", "fashion_news_frequency": "NONE"})
    arts.to_csv(d / "articles.csv", index=False)
    custs.to_csv(d / "customers.csv", index=False)
    tx.to_csv(d / "transactions.csv", index=False)
    return d


@pytest.fixture(scope="session")
def catalog(data_dir) -> Catalog:
    return Catalog(data_dir=data_dir, img_dir=data_dir / "img")


@pytest.fixture(scope="session")
def hyb(catalog):
    return Hybrid(catalog)


def aid_of(catalog, ptype: str, k: int = 0) -> str:
    return catalog.articles.loc[catalog.articles["product_type_name"] == ptype, "article_id"].iloc[k]
