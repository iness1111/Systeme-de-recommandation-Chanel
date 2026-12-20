"""Plateforme de recommandation multimodale Chanel.

Lancement (depuis le dossier du notebook) :  streamlit run app.py
Prérequis : avoir exécuté la section 4.3 du notebook (export de chanel_outputs/app_artifacts).
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

ART = os.path.join("chanel_outputs", "app_artifacts")
IMG_SIZE = 224
N_RES = 10
IMNET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CLIPN = ((0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758))
SRC_BADGE = {"réelle": "🟢", "copiée": "🟡", "générée": "🔴", "aucune": "⚪"}

st.set_page_config(page_title="Chanel · recommandation multimodale", layout="wide")


# ----------------------------------------------------------------------------- données
@st.cache_data
def load_all():
    with open(os.path.join(ART, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    cat = pd.read_csv(os.path.join(ART, "catalogue.csv"))
    img = {m: np.load(os.path.join(ART, f"img_{m}.npy")) for m in cfg["img_methods"]}
    txt = {m: np.load(os.path.join(ART, f"txt_{m}.npy")) for m in cfg["txt_methods"]}
    return cfg, cat, img, txt


try:
    cfg, cat, IMG_EMB, TXT_EMB = load_all()
except FileNotFoundError:
    st.error("Artefacts introuvables : exécuter la section 4.3 du notebook, puis lancer "
             "`streamlit run app.py` depuis le dossier du notebook.")
    st.stop()


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def unit(v):
    v = np.asarray(v, dtype=np.float32).ravel()
    return v / (np.linalg.norm(v) + 1e-12)


# ----------------------------------------------------------------------------- prétraitement image (identique au notebook)
def to_rgb_on_white(im):
    if "A" in im.getbands() or "transparency" in im.info:
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        bg.alpha_composite(rgba)
        return bg.convert("RGB")
    return im.convert("RGB")


def resize_pad(img, size=IMG_SIZE):
    img = img.copy()
    img.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(img, ((size - img.width) // 2, (size - img.height) // 2))
    return canvas


# ----------------------------------------------------------------------------- encodeurs
@st.cache_resource(show_spinner="Chargement du modèle visuel…")
def image_encoder(method):
    import torch
    import torch.nn as nn
    from torchvision import models, transforms

    dev = device()
    mean_std = IMNET
    if method == "clip":
        from transformers import CLIPModel
        net = CLIPModel.from_pretrained(cfg["clip_id"]).eval().to(dev)
        fn, mean_std = (lambda x: net.get_image_features(pixel_values=x)), CLIPN
    elif method == "resnet50":
        net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        net.fc = nn.Identity()
        net.eval().to(dev)
        fn = net
    elif method == "efficientnet_b0":
        net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        net.classifier = nn.Identity()
        net.eval().to(dev)
        fn = net
    elif method == "resnet50_ft":
        class ResNetFT(nn.Module):
            def __init__(self, n_classes):
                super().__init__()
                self.backbone = models.resnet50(weights=None)
                self.backbone.fc = nn.Identity()
                self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2048, n_classes))

            def forward(self, x):
                return self.head(self.backbone(x))

        net = ResNetFT(cfg["n_classes"])
        net.load_state_dict(torch.load(os.path.join(ART, "resnet50_ft.pt"), map_location="cpu"))
        net.eval().to(dev)
        fn = net.backbone
    else:
        raise ValueError(method)

    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(*mean_std)])

    # @torch.no_grad()
    # def encode(pil):
    #     x = tf(resize_pad(to_rgb_on_white(ImageOps.exif_transpose(pil)))).unsqueeze(0).to(dev)
    #     return unit(fn(x).float().cpu().numpy()[0])

    # return encode
    
    # @torch.no_grad()
    # def encode(x):
    #     out = fn(x)

    #     # Récupération du vecteur de représentation
    #     if hasattr(out, "pooler_output") and out.pooler_output is not None:
    #         out = out.pooler_output
    #     elif hasattr(out, "last_hidden_state"):
    #         out = out.last_hidden_state[:, 0, :]

    #     return unit(out.float().cpu().numpy()[0])


    @torch.no_grad()
    def encode(pil):
        # Prétraitement de l'image
        pil = resize_pad(
            to_rgb_on_white(ImageOps.exif_transpose(pil))
        )

        x = tf(pil).unsqueeze(0).to(dev)

        if method == "clip":
            # Embedding visuel projeté dans le même espace que le texte
            # out = net(pixel_values=x).image_embeds
            
            # out = net.get_image_features(pixel_values=x)
            
            vision_out = net.vision_model(pixel_values=x)
            pooled = vision_out.pooler_output
            out = net.visual_projection(pooled)

        else:
            out = fn(x)

        return unit(out.float().cpu().numpy()[0])

    return encode




@st.cache_resource(show_spinner="Chargement du modèle texte…")
def text_encoder(method):
    if method == "tfidf":
        vec = joblib.load(os.path.join(ART, "tfidf_vectorizer.joblib"))
        return lambda t: unit(vec.transform([t]).toarray()[0])

    import torch
    dev = device()
    # if method == "clip_text":
    #     from transformers import CLIPModel, CLIPTokenizer
    #     net = CLIPModel.from_pretrained(cfg["clip_id"]).eval().to(dev)
    #     tok = CLIPTokenizer.from_pretrained(cfg["clip_id"])

    #     @torch.no_grad()
    #     def encode(t):
    #         b = tok([t], padding=True, truncation=True, max_length=77, return_tensors="pt").to(dev)
            

    #         out = net.get_text_features(**b)
    #         print("Type de sortie :", type(out))
    #         print("Sortie :", out)
    #         print("Pooler output :", getattr(out, "pooler_output", None))

    #         # return unit(net.get_text_features(**b).float().cpu().numpy()[0])
    #         out = net.get_text_features(**b)
    #         if hasattr(out, "pooler_output"):
    #             out = out.pooler_output

    #         return unit(out.float().cpu().numpy()[0])

    #     return encode


    if method == "clip_text":
        from transformers import CLIPModel, CLIPTokenizer

        net = CLIPModel.from_pretrained(cfg["clip_id"]).eval().to(dev)
        tok = CLIPTokenizer.from_pretrained(cfg["clip_id"])

        @torch.no_grad()
        def encode(t):
            b = tok(
                [t],
                padding=True,
                truncation=True,
                max_length=77,
                return_tensors="pt"
            ).to(dev)

            # Récupération des embeddings textuels projetés dans l'espace CLIP
            # out = net(
            #     input_ids=b["input_ids"],
            #     attention_mask=b["attention_mask"]
            # ).text_embeds
            
            text_out = net.text_model(
                input_ids=b["input_ids"],
                attention_mask=b["attention_mask"]
            )
            pooled = text_out.pooler_output
            out = net.text_projection(pooled)

            return unit(out.float().cpu().numpy()[0])

        return encode


    if method == "minilm_multi":
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(cfg["minilm_id"])
        net = AutoModel.from_pretrained(cfg["minilm_id"]).eval().to(dev)

        @torch.no_grad()
        def encode(t):
            b = tok([t], padding=True, truncation=True, max_length=64, return_tensors="pt").to(dev)
            h = net(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            return unit(((h * m).sum(1) / m.sum(1)).cpu().numpy()[0])

        return encode
    raise ValueError(method)


# ----------------------------------------------------------------------------- recherche
def minmax(s, valid):
    # Ramène les similarités d'une modalité dans [0, 1] sur le catalogue : rend l'image et le texte combinables
    out = np.zeros_like(s, dtype=np.float32)
    if valid.sum() == 0:
        return out
    lo, hi = s[valid].min(), s[valid].max()
    out[valid] = (s[valid] - lo) / (hi - lo + 1e-12)
    return out


def run_search(q_img, q_txt, img_m, txt_m, alpha, allowed):
    valid_i = np.linalg.norm(IMG_EMB[img_m], axis=1) > 0
    valid_t = np.linalg.norm(TXT_EMB[txt_m], axis=1) > 0
    s_img = minmax(IMG_EMB[img_m] @ q_img, valid_i) if q_img is not None else None
    s_txt = minmax(TXT_EMB[txt_m] @ q_txt, valid_t) if q_txt is not None else None
    if s_img is not None and s_txt is not None:
        score, ok = alpha * s_img + (1 - alpha) * s_txt, valid_i | valid_t
    elif s_img is not None:
        score, ok = s_img, valid_i
    else:
        score, ok = s_txt, valid_t
    idx = np.where(ok & allowed)[0]
    idx = idx[np.argsort(-score[idx])[:N_RES]]
    return idx, score, s_img, s_txt


def render(idx, score, s_img=None, s_txt=None):
    for start in range(0, len(idx), 5):
        cols = st.columns(5)
        for c, i in zip(cols, idx[start:start + 5]):
            r = cat.iloc[i]
            with c:
                p = r["img_best_path"]
                if isinstance(p, str) and os.path.isfile(p):
                    # st.image(p, use_container_width=True)
                    st.image(p, use_column_width=True)
                else:
                    st.info("Pas d'image")
                st.markdown(f"**{str(r['title'])[:60]}**")
                st.caption(f"{r['category2_code']} · {r['price_num']:,.0f} € · "
                           f"{SRC_BADGE.get(r['img_source'], '')} image {r['img_source']}")
                detail = f"score {score[i]:.2f}"
                if s_img is not None and s_txt is not None:
                    detail += f" (image {s_img[i]:.2f} · texte {s_txt[i]:.2f})"
                st.caption(detail)


# ----------------------------------------------------------------------------- interface
st.title("Recommandation multimodale – Chanel")
st.caption("🟢 image réelle · 🟡 image copiée d'une variante · 🔴 image générée par IA")

with st.sidebar:
    st.header("Paramètres")
    img_m = st.selectbox("Descripteur visuel", cfg["img_methods"], index=cfg["img_methods"].index(cfg["default_img"]))
    txt_m = st.selectbox("Descripteur textuel", cfg["txt_methods"], index=cfg["txt_methods"].index(cfg["default_txt"]))
    sources = st.multiselect("Sources d'images autorisées dans les résultats",
                             ["réelle", "copiée", "générée", "aucune"], default=["réelle", "copiée", "générée"])
    alpha = st.slider("Poids de l'image (recherche combinée)", 0.0, 1.0, float(cfg["alpha"]), 0.05,
                      help="score = poids × similarité visuelle + (1 − poids) × similarité textuelle")

allowed = cat["img_source"].isin(sources).values
tab_img, tab_txt, tab_mix = st.tabs(["🖼️ Recherche par image", "✍️ Recherche par texte", "🔀 Recherche combinée"])

with tab_img:
    up = st.file_uploader("Charger une image", type=["jpg", "jpeg", "png", "webp"], key="up_img")
    if up:
        pil = Image.open(up)
        st.image(pil, caption="Image requête", width=220)
        q = image_encoder(img_m)(pil)
        idx, score, _, _ = run_search(q, None, img_m, txt_m, alpha, allowed)
        st.subheader(f"{N_RES} articles les plus proches visuellement")
        render(idx, score)

with tab_txt:
    text = st.text_input("Décrire le produit recherché (anglais, français ou allemand)", key="txt_only",
                         placeholder="ex. black quilted handbag")
    if text.strip():
        q = text_encoder(txt_m)(text)
        if np.linalg.norm(q) == 0:
            st.warning("Aucun mot de la requête n'est connu de ce descripteur : essayer un autre descripteur textuel.")
        else:
            idx, score, _, _ = run_search(None, q, img_m, txt_m, alpha, allowed)
            st.subheader(f"{N_RES} articles les plus proches par la description")
            render(idx, score)

with tab_mix:
    c1, c2 = st.columns(2)
    with c1:
        up2 = st.file_uploader("Image", type=["jpg", "jpeg", "png", "webp"], key="up_mix")
    with c2:
        text2 = st.text_input("Texte", key="txt_mix", placeholder="ex. en rouge, avec chaîne dorée")
    if up2 and text2.strip():
        pil2 = Image.open(up2)
        st.image(pil2, caption="Image requête", width=220)
        qi, qt = image_encoder(img_m)(pil2), text_encoder(txt_m)(text2)
        idx, score, s_i, s_t = run_search(qi, qt, img_m, txt_m, alpha, allowed)
        st.subheader(f"{N_RES} articles pertinents (poids image {alpha:.2f})")
        render(idx, score, s_i, s_t)
    elif up2 or text2.strip():
        st.info("Fournir l'image **et** le texte pour la recherche combinée.")
