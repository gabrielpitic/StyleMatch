from conftest import aid_of

import config
from stylematch.context import multipliers, tags_of
from stylematch.data import User
from stylematch.hybrid import weights_for


def ids(recs):
    return [r["article_id"] for r in recs]


def test_adaptive_weights():
    assert weights_for(0) == config.WEIGHT_REGIMES[0][1] and weights_for(0)["cf"] == 0
    assert weights_for(3)["cf"] == 0.10 and weights_for(10)["cf"] == 0.35
    assert max(weights_for(30), key=weights_for(30).get) == "cf"
    for n in (0, 3, 10, 30):
        assert abs(sum(weights_for(n).values()) - 1) < 1e-9


def test_cold_start_is_popularity(hyb):
    recs, weights = hyb.recommend(User("new"), k=8)
    assert len(recs) == 8 and weights["pop"] == 1.0
    assert all(r["reasons"] for r in recs)


def test_questionnaire_changes_recommendations(hyb, catalog):
    plain = ids(hyb.recommend(User("u"), k=6)[0])
    q = {"dept": "Ladieswear", "groups": ["Shoes"], "colours": ["Red"], "styles": []}
    recs, weights = hyb.recommend(User("u", questionnaire=q), k=6)
    assert weights["cb"] > 0 and weights["ont"] > 0
    assert ids(recs) != plain
    assert set(catalog.articles.loc[ids(recs), "index_group_name"]) == {"Ladieswear"}


def test_cf_brings_co_purchased_items(hyb, catalog):
    s, explain = hyb.cf.scores([(aid_of(catalog, "Trousers", 1), "purchase")])
    boots = [catalog.index[a] for a in catalog.articles.query("product_type_name == 'Boots'")["article_id"]]
    dress = [catalog.index[a] for a in catalog.articles.query("product_type_name == 'Dress'")["article_id"]]
    assert max(s[boots]) > max(s[dress])
    assert "a cumpărat și" in explain(boots[0])
    assert hyb.cf.similar(aid_of(catalog, "Trousers", 1))


def test_bought_items_are_excluded(hyb, catalog):
    bought = aid_of(catalog, "Trousers")
    assert bought not in ids(hyb.recommend(User("u", [(bought, "purchase")]), k=20)[0])


def test_content_profile_and_missing_description(hyb, catalog):
    s, explain = hyb.content.scores([(aid_of(catalog, "Boots", 0), "purchase")], {})
    assert s[catalog.index[aid_of(catalog, "Boots", 1)]] > s[catalog.index[aid_of(catalog, "Dress", 1)]]
    assert "Seamănă" in explain(catalog.index[aid_of(catalog, "Boots", 1)])
    assert hyb.content.X[catalog.index[aid_of(catalog, "Scarf", 0)]].nnz > 0


def test_ontology_generalises_up_the_tree(hyb, catalog):
    history = [(aid_of(catalog, "Trousers"), "view")]
    interest = hyb.ontology.interests(history, {})
    assert interest["Trousers"] > interest["Garment Lower body"] > 0
    s, _ = hyb.ontology.scores(history, {})
    assert s[catalog.index[aid_of(catalog, "Shorts")]] > s[catalog.index[aid_of(catalog, "Sweater")]]


def test_new_item_reachable_without_sales(hyb, catalog):
    new_id = catalog.articles.query("is_new == 1")["article_id"].iloc[0]
    user = User("u", [(aid_of(catalog, "Sweater", 0), "view")])
    recs = hyb.recommend(user, k=10)[0]
    assert any(r["article_id"] == new_id and r["is_new"] for r in recs)


def test_weather_multipliers(catalog, hyb):
    assert "cold" in tags_of("Coat") and "open_shoes" in tags_of("Sandals")
    coat, sandals = catalog.index[aid_of(catalog, "Coat")], catalog.index[aid_of(catalog, "Sandals")]
    cold, text = multipliers(hyb.tags, {"temp": 3, "rain": True, "city": "Cluj-Napoca"})
    assert cold[coat] > 1 > cold[sandals] and "ploaie" in text
    hot, _ = multipliers(hyb.tags, {"temp": 28, "rain": False, "city": "Iași"})
    assert hot[sandals] > 1 > hot[coat]
    q = {"groups": ["Garment Upper body", "Shoes"]}
    recs = hyb.recommend(User("u", questionnaire=q), {"temp": 0, "rain": True, "city": "Cluj-Napoca"}, k=3)[0]
    assert any("Potrivit vremii" in " ".join(r["reasons"]) for r in recs)
