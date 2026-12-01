import streamlit as st
import pandas as pd
import requests
import joblib

st.title("🎵 ¿Llegará al top de Billboard?")
st.write("Escribe una canción y su artista, y el modelo Random Forest predice si llegará al top.")

# Cargar el modelo y la base limpia
paquete = joblib.load("modelo_random_forest.joblib")
modelo = paquete["modelo"]
columnas = paquete["columnas"]
df = pd.read_csv("billboard_limpio.csv")

# Géneros de iTunes -> géneros de la base Billboard
generos = {"Pop": "Pop", "Hip-Hop/Rap": "Urban", "R&B/Soul": "Urban", "Country": "Traditional",
           "Rock": "Rock", "Alternative": "Alternative & Punk", "Dance": "Electronica",
           "Electronic": "Electronica", "Jazz": "Jazz", "Soundtrack": "Soundtrack"}

with st.form("formulario"):
    cancion = st.text_input("Nombre de la canción")
    artista = st.text_input("Nombre del artista")
    st.write("Si la canción no está en la base de Billboard, el modelo usa estos datos:")
    mood = st.selectbox("Mood", sorted(df["mood"].unique()))
    tempo = st.selectbox("Tempo", sorted(df["tempo"].unique()))
    artist_type = st.selectbox("Tipo de artista", sorted(df["artist_type"].unique()))
    anio_nac = st.number_input("Año de nacimiento del artista", 1920, 2015, 1990)
    boton = st.form_submit_button("Predecir")

if boton:
    # 1. Buscar la canción en iTunes (datos y preview)
    r = requests.get("https://itunes.apple.com/search",
                     params={"term": f"{cancion} {artista}", "entity": "song", "limit": 1})
    resultados = r.json()["results"]
    if not resultados:
        st.error("No encontré la canción. Revisa el nombre.")
        st.stop()
    info = resultados[0]

    # 2. Mostrar los datos consultados y el preview
    st.subheader("Datos de la canción")
    st.image(info["artworkUrl100"].replace("100x100", "300x300"))
    duracion = round(info["trackTimeMillis"] / 1000)
    st.write("**Canción:**", info["trackName"])
    st.write("**Artista:**", info["artistName"])
    st.write("**Álbum:**", info.get("collectionName", ""))
    st.write("**Fecha de lanzamiento:**", info["releaseDate"][:10])
    st.write("**Duración:**", f"{duracion // 60}:{duracion % 60:02d} min")
    st.write("**Género:**", info["primaryGenreName"])
    if info.get("previewUrl"):
        st.audio(info["previewUrl"])

    # 3. Si la canción está en la base de Billboard, uso sus datos
    en_base = df[(df["title"].str.upper() == cancion.strip().upper()) &
                 (df["artist"].str.upper().str.contains(artista.strip().upper(), regex=False))]
    if len(en_base) > 0:
        fila_base = en_base.iloc[0]
        st.info("Esta canción está en la base de Billboard, uso sus datos.")
        datos = {"mood": fila_base["mood"], "tempo": fila_base["tempo"],
                 "genre": fila_base["genre"], "artist_type": fila_base["artist_type"],
                 "durationSeg": fila_base["durationSeg"],
                 "anioNacimiento": fila_base["anioNacimiento"],
                 "chart_date": fila_base["chart_date"]}
    else:
        datos = {"mood": mood, "tempo": tempo, "artist_type": artist_type,
                 "genre": generos.get(info["primaryGenreName"], "Other"),
                 "durationSeg": duracion, "anioNacimiento": anio_nac,
                 "chart_date": int(info["releaseDate"][:10].replace("-", ""))}

    # 4. Armar la fila con las mismas columnas que usó el modelo
    fila = pd.DataFrame(0, index=[0], columns=columnas)
    fila["chart_date"] = datos["chart_date"]
    fila["durationSeg"] = datos["durationSeg"]
    fila["anioNacimiento"] = datos["anioNacimiento"]
    for col in ["mood", "tempo", "genre", "artist_type"]:
        nombre = f"{col}_{datos[col]}"
        if nombre in fila.columns:
            fila[nombre] = 1

    # 5. Predicción
    prob = modelo.predict_proba(fila)[0][1]
    st.subheader("Predicción")
    if prob >= 0.5:
        st.success(f"🏆 ¡Sí estaría en el top de Billboard! (probabilidad {prob:.0%})")
    else:
        st.warning(f"No llegaría al top de Billboard (probabilidad {prob:.0%})")
