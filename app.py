import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

st.title("Music Clustering Explorer")

df = pd.read_csv(r"C:\Users\Lenova\Desktop\Amazon_Music_Clustering\final_cluster_music_dataset.csv")
df = df[df["cluster"].isin([0, 1, 2, 3, 4])]  

selected_features = [
    "danceability", "energy", "acousticness", "instrumentalness",
    "speechiness", "tempo", "valence", "loudness"
]

st.sidebar.header("Filters")

cluster = st.sidebar.selectbox(
    "Select Cluster",
    sorted(df["cluster"].unique())   
)

show_pca = st.sidebar.checkbox("Show PCA Visualization", True)
show_profile = st.sidebar.checkbox("Show Cluster Profile", True)
show_data = st.sidebar.checkbox("Show Songs in Cluster", True)

cluster_descriptions = {
    0: "High energy & danceable — Party / Upbeat tracks",
    1: "Acoustic & calm — Chill / Relax songs",
    2: "Electronic / High tempo — EDM style",
    3: "Balanced modern pop — Mainstream style",
    4: "Low energy & emotional — Ambient / Deep mood tracks"
}

st.subheader(f"Cluster {cluster} — Overview")
st.write(cluster_descriptions.get(cluster, "No description available."))

if show_data:
    st.subheader("Songs in Cluster")
    st.dataframe(df[df["cluster"] == cluster].head(30))

if show_pca:
    st.subheader("PCA Scatter Plot")

    pca = PCA(n_components=2)
    pca_data = pca.fit_transform(df[selected_features])

    fig, ax = plt.subplots()
    scatter = ax.scatter(
        pca_data[:, 0],
        pca_data[:, 1],
        c=df["cluster"],
        s=12,
        cmap="tab10"
    )

    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    st.pyplot(fig)

if show_profile:
    st.subheader("Cluster Feature Profile")
    profile = df.groupby("cluster")[selected_features].mean()
    st.bar_chart(profile.loc[cluster])