# StyleMatch

Sistem de recomandare hibrid pentru haine, pe datele H&M (Kaggle).
Proiect SR, Etapa II - Gabriel Pitic, Maria Dinu.

## Rulare

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Tipul sistemului

Hibrid, implementat de la zero, cu patru surse de scor:

- Popularitate cu decadere in timp (`popularity.py`)
- CF item-item, similaritate cosinus pe co-achizitii (`cf.py`)
- Continut, TF-IDF pe atribute si descriere (`content.py`)
- Ontologie, interes pe tip si grupa de produs (`ontology.py`)

```
scor = sum(w_s * minmax(scor_s)) * multiplicator_vreme
```

Ponderile `w_s` depind de numarul de interactiuni: la utilizatorul nou CF are 0, iar pe masura ce istoricul creste, CF devine sursa dominanta. Multiplicatorul vine din vremea de la Open-Meteo sau din valoarea setata manual (`context.py`).

## Dataset

Subsetul este creat o singura data cu `scripts/clean_dataset.py` si este inclus in `data/`:

- 1500 de articole, dintre care 100 noi, fara vanzari
- 4000 de clienti
- 28298 de tranzactii
- imaginile articolelor
