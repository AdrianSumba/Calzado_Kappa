import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics.pairwise import cosine_similarity
import time
import os

st.set_page_config(page_title="👟 Recomendador de Calzado - Arquitectura Kappa", layout="wide")

st.title("👟 Recomendador de Calzado con Arquitectura Kappa")
st.caption("Simulación educativa: flujo de datos en tiempo real sin capa batch")

# -----------------------
# Inicialización de datos base
# -----------------------
shoes = ["Nike Air", "Adidas Ultraboost", "Puma RS-X", "Converse Classic",
        "Reebok Nano", "Vans Old Skool", "New Balance 550"]
users = ["Ana", "Luis", "Carlos", "María"]

shoe_data = pd.DataFrame({
    "Calzado": shoes,
    "Tipo": ["Deportivo", "Deportivo", "Deportivo", "Casual", "Entrenamiento", "Casual", "Casual"],
    "Color": ["Negro", "Blanco", "Rojo", "Negro", "Gris", "Azul", "Blanco"],
    "Imagen": [
        "https://static.nike.com/a/images/t_PDP_1280_v1/f_auto,q_auto:eco/23a3c8aa-8e8b-49ad-9e92-c6e2d14ddc27/air-force-1-07-zapatillas-nino-aZ9sSm.png",
        "https://assets.adidas.com/images/w_600,f_auto,q_auto/5e94c43c4f8d4d61b6d7adab00e63a33_9366/Ultraboost_1.0_Zapatillas_Blanco_HP6343_01_standard.jpg",
        "https://images.puma.com/image/upload/f_auto,q_auto,b_rgb:fafafa/global/369666/02/sv01/fnd/PNA/fmt/png",
        "https://www.converse.com.co/media/catalog/product/c/t/ctas_ox_black_m7652c_01_1_2.jpg",
        "https://reebok.com.co/media/catalog/product/1/0/100074355_01.jpg",
        "https://images.vans.com/is/image/VansEU/VN000D3HY28-HERO?$PDP-FULL-IMAGE$",
        "https://nb.scene7.com/is/image/NB/bb550wt1_nb_02_i?$pdpflexf2$&wid=440&hei=440"
    ]
})

# Codificación de atributos
encoder = OneHotEncoder()
encoded_features = encoder.fit_transform(shoe_data[["Tipo", "Color"]]).toarray()
encoded_df = pd.DataFrame(encoded_features, index=shoes, columns=encoder.get_feature_names_out(["Tipo", "Color"]))

# -----------------------
# Capa Única (Kappa Stream)
# -----------------------
DATA_PATH = "ratings_stream.csv"

if not os.path.exists(DATA_PATH):
    ratings = pd.DataFrame(np.random.randint(1, 6, size=(len(users), len(shoes))), index=users, columns=shoes)
    ratings.to_csv(DATA_PATH)
else:
    ratings = pd.read_csv(DATA_PATH, index_col=0)

st.header("⚡ Flujo de datos en tiempo real (Kappa Stream)")

user = st.selectbox("Selecciona un usuario:", users)
shoe = st.selectbox("Selecciona un calzado:", shoes)
rating = st.slider("Nueva calificación", 1, 5, 3)

if st.button("➕ Enviar Calificación en Streaming"):
    ratings.loc[user, shoe] = rating
    ratings.to_csv(DATA_PATH)
    st.success(f"✅ {user} calificó '{shoe}' con {rating} estrellas (almacenado en flujo).")

# -----------------------
# Procesamiento en tiempo real
# -----------------------
st.subheader("📈 Actualización en tiempo real del modelo de similitud")

rating_similarity = cosine_similarity(ratings.T)
feature_similarity = cosine_similarity(encoded_df)
combined_similarity = (rating_similarity + feature_similarity) / 2
similarity = pd.DataFrame(combined_similarity, index=shoes, columns=shoes)

selected_shoe = st.selectbox("Selecciona un calzado para recomendar:", shoes)
recommendations = similarity[selected_shoe].sort_values(ascending=False)[1:4]

st.write(f"🔍 Calzados similares a: **{selected_shoe}**")
for rec in recommendations.index:
    info = shoe_data[shoe_data["Calzado"] == rec].iloc[0]
    col1, col2 = st.columns([1, 3])
    with col1:
        st.image(info["Imagen"], width=130)
    with col2:
        st.markdown(f"**{info['Calzado']}**  \nTipo: {info['Tipo']}  \nColor: {info['Color']}  \nSimilitud: {recommendations[rec]:.2f}")

st.info("💡 Cada nueva calificación actualiza el modelo en el flujo sin procesar datos históricos por separado.")
