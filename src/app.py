"""Interface DataOps : ajout, consultation, modification et suppression
d'entrées image / texte / image + texte, avec contrôle et export.

Lancement (depuis la racine du projet) :
    streamlit run src/app.py
"""
import datetime as dt
import io
import os
import sqlite3
import uuid
from contextlib import closing

import pandas as pd
import streamlit as st
from PIL import Image

DB_PATH = "data/app/entries.db"
IMG_DIR = "data/app/images"
EXPORT_PATH = "data/clean/manual.csv"
ALLOWED_EXT = (".jpg", ".jpeg", ".png")

LABELS = {"Non renseigné": None, "Non haineux (0)": 0, "Haineux (1)": 1}
LABEL_NAMES = {v: k for k, v in LABELS.items()}


# ---------- Base de données ----------
def run(query, params=(), fetch=False):
    with closing(sqlite3.connect(DB_PATH)) as conn:
        cur = conn.execute(query, params)
        rows = cur.fetchall() if fetch else None
        conn.commit()
        return rows


def init_db():
    os.makedirs(IMG_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    run(
        """CREATE TABLE IF NOT EXISTS entries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT,
            img_path TEXT,
            label INTEGER,
            created_at TEXT,
            updated_at TEXT)"""
    )


def now():
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_entries():
    rows = run(
        "SELECT id, text, img_path, label, created_at, updated_at FROM entries ORDER BY id DESC",
        fetch=True,
    )
    df = pd.DataFrame(rows, columns=["id", "text", "img_path", "label", "created_at", "updated_at"])
    df = df.astype(object).where(df.notna(), None)  # pandas transforme None en NaN, qui est "vrai"
    df["type"] = [entry_type(r) for _, r in df.iterrows()]
    return df


def entry_type(row):
    has_t = bool(row["text"])
    has_i = bool(row["img_path"])
    if has_t and has_i:
        return "image + texte"
    return "image" if has_i else "texte"


# ---------- Validation ----------
def clean_text(t):
    return " ".join(str(t or "").split())


def save_image(uploaded):
    """Vérifie l'image puis l'enregistre. Renvoie le chemin, ou None si invalide."""
    ext = os.path.splitext(uploaded.name)[1].lower()
    if ext not in ALLOWED_EXT:
        return None
    data = uploaded.getvalue()
    try:
        Image.open(io.BytesIO(data)).verify()
    except Exception:
        return None
    path = f"{IMG_DIR}/{uuid.uuid4().hex}{ext}"
    with open(path, "wb") as f:
        f.write(data)
    return path


def remove_file(path):
    if path and os.path.exists(path):
        os.remove(path)


# ---------- Opérations CRUD ----------
def add_entry(text, uploaded, label):
    text = clean_text(text)
    if not text and uploaded is None:
        return False, "Il faut au moins un texte ou une image."
    path = None
    if uploaded is not None:
        path = save_image(uploaded)
        if path is None:
            return False, "Image invalide (formats acceptés : jpg, jpeg, png) ou corrompue."
    run(
        "INSERT INTO entries (text, img_path, label, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
        (text or None, path, label, now(), now()),
    )
    return True, "Entrée ajoutée."


def update_entry(entry_id, text, uploaded, remove_image, label):
    row = run("SELECT img_path FROM entries WHERE id = ?", (entry_id,), fetch=True)
    if not row:
        return False, "Entrée introuvable."
    old_path = row[0][0]
    text = clean_text(text)
    new_path = old_path

    if uploaded is not None:
        new_path = save_image(uploaded)
        if new_path is None:
            return False, "Image invalide (formats acceptés : jpg, jpeg, png) ou corrompue."
    elif remove_image:
        new_path = None

    if not text and not new_path:
        remove_file(new_path if new_path != old_path else None)
        return False, "Une entrée doit garder au moins un texte ou une image."

    run(
        "UPDATE entries SET text = ?, img_path = ?, label = ?, updated_at = ? WHERE id = ?",
        (text or None, new_path, label, now(), entry_id),
    )
    if new_path != old_path:
        remove_file(old_path)
    return True, "Entrée modifiée."


def delete_entry(entry_id):
    row = run("SELECT img_path FROM entries WHERE id = ?", (entry_id,), fetch=True)
    if not row:
        return False, "Entrée introuvable."
    run("DELETE FROM entries WHERE id = ?", (entry_id,))
    remove_file(row[0][0])
    return True, "Entrée supprimée."


# ---------- Contrôle et export ----------
def integrity_report():
    df = get_entries()
    missing = [
        int(r["id"])
        for _, r in df.iterrows()
        if r["img_path"] and not os.path.exists(r["img_path"])
    ]
    corrupted = []
    for _, r in df.iterrows():
        if r["img_path"] and os.path.exists(r["img_path"]):
            try:
                with Image.open(r["img_path"]) as im:
                    im.verify()
            except Exception:
                corrupted.append(int(r["id"]))
    return missing, corrupted


def export_multimodal():
    """Exporte les entrées complètes (image + texte + label) au format de data/clean."""
    df = get_entries()
    df = df[df["text"].notna() & df["img_path"].notna() & df["label"].notna()]
    df = df[df["img_path"].map(os.path.exists)]
    out = pd.DataFrame(
        {
            "id": df["id"].map(lambda i: f"m{i}"),
            "img_path": df["img_path"],
            "text": df["text"],
            "label": df["label"].astype(int),
        }
    )
    os.makedirs(os.path.dirname(EXPORT_PATH), exist_ok=True)
    out.to_csv(EXPORT_PATH, index=False, encoding="utf-8")
    return len(out)


# ---------- Interface ----------
def flash():
    msg = st.session_state.pop("flash", None)
    if msg:
        ok, text = msg
        (st.success if ok else st.error)(text)


def tab_add():
    st.subheader("Ajouter une entrée")
    with st.form("add_form", clear_on_submit=True):
        text = st.text_area("Texte (optionnel si une image est fournie)")
        uploaded = st.file_uploader("Image (optionnelle si un texte est fourni)", type=["jpg", "jpeg", "png"])
        label_name = st.selectbox("Label", list(LABELS))
        if st.form_submit_button("Ajouter"):
            ok, msg = add_entry(text, uploaded, LABELS[label_name])
            st.session_state["flash"] = (ok, msg)
            st.rerun()


def tab_browse():
    st.subheader("Parcourir, modifier, supprimer")
    df = get_entries()
    if df.empty:
        st.info("Aucune entrée pour le moment.")
        return

    c1, c2 = st.columns(2)
    types = c1.multiselect("Type", ["texte", "image", "image + texte"], default=["texte", "image", "image + texte"])
    labels = c2.multiselect("Label", list(LABELS), default=list(LABELS))
    view = df[df["type"].isin(types) & df["label"].map(lambda v: LABEL_NAMES[None if pd.isna(v) else int(v)]).isin(labels)]

    show = view[["id", "type", "text", "label", "created_at"]].copy()
    show["label"] = show["label"].map(lambda v: LABEL_NAMES[None if pd.isna(v) else int(v)])
    st.dataframe(show, hide_index=True)

    if view.empty:
        return
    st.divider()
    entry_id = st.selectbox("Entrée à modifier ou supprimer (id)", view["id"].tolist())
    row = df[df["id"] == entry_id].iloc[0]

    if row["img_path"] and os.path.exists(row["img_path"]):
        st.image(row["img_path"], width=300)

    with st.form(f"edit_form_{entry_id}"):
        text = st.text_area("Texte", value=row["text"] or "")
        current = LABEL_NAMES[None if pd.isna(row["label"]) else int(row["label"])]
        label_name = st.selectbox("Label", list(LABELS), index=list(LABELS).index(current))
        uploaded = st.file_uploader("Remplacer l'image", type=["jpg", "jpeg", "png"])
        remove_image = st.checkbox("Retirer l'image", disabled=not row["img_path"])
        confirm = st.checkbox("Je confirme la suppression")
        b1, b2 = st.columns(2)
        save = b1.form_submit_button("Enregistrer")
        delete = b2.form_submit_button("Supprimer")

    if save:
        st.session_state["flash"] = update_entry(int(entry_id), text, uploaded, remove_image, LABELS[label_name])
        st.rerun()
    if delete:
        if confirm:
            st.session_state["flash"] = delete_entry(int(entry_id))
            st.rerun()
        else:
            st.warning("Coche « Je confirme la suppression » avant de supprimer.")


def tab_control():
    st.subheader("Contrôle et export")
    df = get_entries()
    c1, c2, c3 = st.columns(3)
    c1.metric("Total", len(df))
    c2.metric("Image + texte", int((df["type"] == "image + texte").sum()) if not df.empty else 0)
    c3.metric("Avec label", int(df["label"].notna().sum()) if not df.empty else 0)

    if st.button("Vérifier l'intégrité des images"):
        missing, corrupted = integrity_report()
        if not missing and not corrupted:
            st.success("Toutes les images sont présentes et lisibles.")
        if missing:
            st.error(f"Images manquantes pour les ids : {missing}")
        if corrupted:
            st.error(f"Images corrompues pour les ids : {corrupted}")

    st.caption(
        f"L'export garde les entrées qui ont une image, un texte et un label, "
        f"et les écrit dans {EXPORT_PATH} (mêmes colonnes que train.csv)."
    )
    if st.button("Exporter vers data/clean"):
        n = export_multimodal()
        st.success(f"{n} entrées exportées dans {EXPORT_PATH}.")


def main():
    st.set_page_config(page_title="Gestion des données", layout="wide")
    init_db()
    st.title("Gestion des données : modération de contenu")
    flash()
    t1, t2, t3 = st.tabs(["Ajouter", "Parcourir / modifier / supprimer", "Contrôle et export"])
    with t1:
        tab_add()
    with t2:
        tab_browse()
    with t3:
        tab_control()


if __name__ == "__main__":
    main()