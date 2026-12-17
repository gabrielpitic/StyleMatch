import pandas as pd
import streamlit as st

import config
from stylematch.content import COLOURS, DEPARTMENTS, STYLES
from stylematch.context import describe, live_weather
from stylematch.data import GROUP_LABELS_RO, Catalog, User
from stylematch.hybrid import SOURCES, Hybrid

st.set_page_config(page_title="StyleMatch", layout="wide")


@st.cache_resource
def load():
    catalog = Catalog()
    return catalog, Hybrid(catalog)


@st.cache_data(ttl=600)
def cached_weather(city: str) -> dict:
    return live_weather(city)


cat, hyb = load()
A = cat.articles
state = st.session_state


def demo_users() -> dict[str, User]:
    users = {"Ana (utilizator nou)": User("Ana")}
    counts = cat.purchases_per_customer()
    for cid in list(counts.index[:3]) + list(counts[counts == 1].index[:1]):
        label = f"Client H&M {cid[:8]}... ({counts[cid]} achizitii)"
        users[label] = User(label, cat.customer_history(cid), customer_id=cid)
    return users


if "users" not in state:
    state.users = demo_users()
    state.selected = None
    state.created = set()
    state.onboarding = set()


def reset_user(name: str):
    u = state.users[name]
    state.users[name] = User(u.name, cat.customer_history(u.customer_id) if u.customer_id else [],
                             customer_id=u.customer_id)
    state.selected = None
    if name in state.created:
        state.onboarding.add(name)


def create_user():
    new = state.new_name.strip()
    if new and new not in state.users:
        state.users[new] = User(new)
        state.created.add(new)
        state.onboarding.add(new)
        state.user_name = new
        state.selected = None


def interact(user_name: str, aid: str, kind: str):
    state.users[user_name].history.append((aid, kind))
    if kind == "view":
        state.selected = aid


with st.sidebar:
    st.title("StyleMatch")
    name = st.selectbox("Utilizator", list(state.users), key="user_name")
    user = state.users[name]
    with st.form("new_user", clear_on_submit=True):
        st.text_input("Cont nou", key="new_name", placeholder="numele tau")
        st.form_submit_button("Creeaza cont", on_click=create_user)
    st.button("Reseteaza utilizatorul", on_click=reset_user, args=(name,))

    st.subheader("Context: vremea")
    mode = st.radio("Sursa", ["Live (Open-Meteo)", "Manual", "Fara context"], key="weather_mode")
    city = st.selectbox("Oras", list(config.CITIES))
    weather = None
    if mode == "Live (Open-Meteo)":
        weather = cached_weather(city)
    elif mode == "Manual":
        weather = {"temp": st.slider("Temperatura (grade C)", -10, 35, 4), "rain": st.checkbox("Ploaie", True),
                   "city": city, "source": "manual"}
    st.caption(f"{describe(weather)}" + (f" - {weather['source']}" if weather else ""))


def card(aid: str, key: str, small: bool = False):
    a = A.loc[aid]
    img = cat.image(aid)
    if img:
        st.image(img, width="stretch")
    else:
        st.markdown(f"*{a['product_type_name']}*")
    st.markdown(f"**{a['prod_name']}**" + (" - Nou" if a["is_new"] else ""))
    st.caption(f"{a['product_type_name']}, {a['colour_group_name']}, {a['index_group_name']}")
    if small:
        st.button("Vezi", key=f"v{key}", on_click=interact, args=(name, aid, "view"), type="tertiary")


if name in state.onboarding:
    st.markdown(f"### Bun venit, {user.name}!")
    st.markdown("Spune-ne cateva lucruri despre stilul tau, ca primele recomandari sa fie pe gustul tau. "
                "Raspunsurile formeaza profilul initial: **filtrul de departament**, textul pentru "
                "**profilul de continut (TF-IDF)** si **interesele din ontologie**.")
    with st.form("quiz"):
        dept = st.radio("1. Pentru ce departament cumperi?", ["Oricare"] + DEPARTMENTS, horizontal=True)
        styles = st.multiselect("2. Ce stil preferi?", list(STYLES))
        colours = st.multiselect("3. Ce culori porti des?", COLOURS)
        groups = st.multiselect("4. Ce cauti acum?", list(GROUP_LABELS_RO), format_func=GROUP_LABELS_RO.get)
        save, skip = st.columns([1, 6])
        saved = save.form_submit_button("Salveaza", type="primary")
        skipped = skip.form_submit_button("Sari peste")
        if saved:
            user.questionnaire = {"dept": None if dept == "Oricare" else dept, "styles": styles,
                                  "colours": colours, "groups": groups}
        if saved or skipped:
            state.onboarding.discard(name)
            st.rerun()
    st.stop()

tab_recs, tab_profile = st.tabs(["Recomandari", "Profil"])

with tab_recs:
    if state.selected:
        aid = state.selected
        a = A.loc[aid]
        with st.container(border=True):
            left, right = st.columns([1, 3])
            with left:
                if cat.image(aid):
                    st.image(cat.image(aid), width="stretch")
            with right:
                st.subheader(a["prod_name"] + (" - Nou" if a["is_new"] else ""))
                st.write(a["detail_desc"] or "_(fara descriere: continutul foloseste doar atributele)_")
                b1, b2, b3 = st.columns(3)
                b1.button("Adauga in cos", on_click=interact, args=(name, aid, "cart"))
                b2.button("Cumpara", on_click=interact, args=(name, aid, "purchase"), type="primary")
                b3.button("Inchide", on_click=lambda: state.update(selected=None))
            for title, ids in [("Cine a cumparat asta a cumparat si (CF)", hyb.cf.similar(aid)),
                               ("Similare (continut TF-IDF)", hyb.content.similar(aid))]:
                st.markdown(f"**{title}**")
                if not ids:
                    st.caption("Nicio co-achizitie (articol nou sau din coada lunga).")
                for col, x in zip(st.columns(6), ids):
                    with col:
                        card(x, f"{title}{x}", small=True)

    recs, weights = hyb.recommend(user, weather)
    n = len(user.history)
    regime = "cold start" if n == 0 else "cateva interactiuni" if n < 5 else "istoric mediu" if n < 20 else "istoric bogat"
    st.markdown(f"### Top {len(recs)} pentru {user.name}")
    st.caption(f"{n} interactiuni -> regim **{regime}**" +
               (f", filtru departament: {user.questionnaire['dept']}" if user.questionnaire.get("dept") else ""))
    for col, (s, label) in zip(st.columns(4), SOURCES.items()):
        col.progress(weights[s], text=f"{label}: {weights[s]:.2f}")

    for row in range(0, len(recs), 4):
        for col, r in zip(st.columns(4), recs[row: row + 4]):
            with col, st.container(border=True):
                aid = r["article_id"]
                card(aid, f"rec{aid}")
                if r["long_tail"] and not r["is_new"]:
                    st.caption("Din coada lunga")
                for reason in r["reasons"]:
                    st.markdown(f"- {reason}")
                with st.expander("vezi calculul"):
                    df = pd.DataFrame([(SOURCES[s], w, v, c) for s, (w, v, c) in r["breakdown"].items()],
                                      columns=["Sursa", "w", "scor", "w*scor"])
                    st.dataframe(df.round(3), hide_index=True)
                    st.caption(f"Suma = {sum(c for _, _, c in r['breakdown'].values()):.3f}, "
                               f"x vreme {r['weather']:.2f} = **{r['score']:.3f}**")
                b1, b2 = st.columns(2)
                b1.button("Vezi", key=f"vrec{aid}", on_click=interact, args=(name, aid, "view"), width="stretch")
                b2.button("Cumpara", key=f"p{aid}", on_click=interact, args=(name, aid, "purchase"), width="stretch")

    with st.expander("Cauta in catalog"):
        query = st.text_input("Nume, tip, culoare sau descriere (ex. jeans, shirt, coat, black)")
        if query:
            text = A["prod_name"] + " " + A["product_type_name"] + " " + A["colour_group_name"] + " " + A["detail_desc"]
            hits = A[text.str.contains(query.strip(), case=False, regex=False)].head(12)
            if hits.empty:
                st.caption("Niciun articol gasit.")
            for row in range(0, len(hits), 6):
                for col, x in zip(st.columns(6), hits["article_id"].iloc[row: row + 6]):
                    with col:
                        card(x, f"s{x}", small=True)

with tab_profile:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("#### Date explicite (chestionar)")
        if user.questionnaire:
            st.json(user.questionnaire)
        else:
            st.caption("Nu a completat chestionarul (se ofera doar conturilor noi).")
        if user.customer_id:
            st.markdown("#### Client H&M")
            st.write(cat.customers.loc[user.customer_id].to_dict())
    with c2:
        st.markdown("#### Date implicite")
        kinds = pd.Series([k for _, k in user.history]).value_counts().to_dict()
        st.write(f"{len(user.history)} interactiuni: {kinds or '-'}")
        st.caption("Ponderi: view 0.3, cos 0.6, cumparare 1.0")
    with c3:
        st.markdown("#### Profil de continut (TF-IDF)")
        terms = hyb.content.top_terms(user.history, user.questionnaire)
        if terms:
            st.bar_chart(pd.Series(terms, name="pondere"), horizontal=True)
        else:
            st.caption("gol (cold start)")
    st.markdown("#### Interese in ontologie (tip -> grupa, generalizat x0.5)")
    interests = hyb.ontology.interests(user.history, user.questionnaire)
    groups = set(GROUP_LABELS_RO)
    st.dataframe(pd.DataFrame([(node, "grupa" if node in groups else "tip", v) for node, v in interests.items()],
                              columns=["Nod in ontologie", "Nivel", "Interes"]).sort_values("Interes", ascending=False),
                 hide_index=True)
    st.markdown("#### Istoric")
    if user.history:
        hist = pd.DataFrame(user.history[::-1], columns=["article_id", "interactiune"])
        hist["articol"] = hist["article_id"].map(A["prod_name"])
        hist["tip"] = hist["article_id"].map(A["product_type_name"])
        st.dataframe(hist, hide_index=True)
