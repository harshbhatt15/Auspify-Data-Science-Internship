import streamlit as st
import pandas as pd
from pathlib import Path
import plotly.express as px

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "netflix_cleaned.csv"

# Page configuration
st.set_page_config(
    page_title="Netflix Business Insights",
    page_icon="🎬",
    layout="wide"
)

# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df['date_added'] = pd.to_datetime(df['date_added'])
    return df

df = load_data()

# Dashboard title
st.title("🎬 Netflix Business Insights Dashboard")
st.markdown(
    "Explore Netflix content distribution, trends and business insights."
)

st.divider()

# Sidebar filters
st.sidebar.header("Dashboard Filters")

content_types = st.sidebar.multiselect(
    "Select Content Type",
    options=df['type'].dropna().unique(),
    default=df['type'].dropna().unique()
)

min_year = int(df['release_year'].min())
max_year = int(df['release_year'].max())

selected_years = st.sidebar.slider(
    "Select Release Year Range",
    min_value=min_year,
    max_value=max_year,
    value=(min_year, max_year)
)

# Apply filters
filtered_df = df[
    (df['type'].isin(content_types)) &
    (df['release_year'].between(
        selected_years[0],
        selected_years[1]
    ))
]

# KPI calculations
total_content = len(filtered_df)

total_movies = len(
    filtered_df[filtered_df['type'] == 'Movie']
)

total_shows = len(
    filtered_df[filtered_df['type'] == 'TV Show']
)

total_countries = filtered_df['country'].dropna().nunique()

# KPI cards
st.subheader("Netflix Catalogue Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Content", f"{total_content:,}")
col2.metric("Movies", f"{total_movies:,}")
col3.metric("TV Shows", f"{total_shows:,}")
col4.metric("Country Entries", f"{total_countries:,}")

st.success("Dashboard data loaded successfully!")


st.divider()
st.header("Content Distribution Analysis")

# Split countries and count them
country_data = (
    filtered_df.dropna(subset=['country'])
    .assign(country=lambda x: x['country'].str.split(','))
    .explode('country')
)

country_data['country'] = country_data['country'].str.strip()

top_countries = (
    country_data['country']
    .value_counts()
    .head(10)
    .reset_index()
)

top_countries.columns = ['Country', 'Titles']

# Split genres and count them
genre_data = (
    filtered_df.assign(genre=filtered_df['listed_in'].str.split(','))
    .explode('genre')
)

genre_data['genre'] = genre_data['genre'].str.strip()

top_genres = (
    genre_data['genre']
    .value_counts()
    .head(10)
    .reset_index()
)

top_genres.columns = ['Genre', 'Titles']

# Two-column chart layout
col1, col2 = st.columns(2)

with col1:
    st.subheader("Top 10 Countries")

    fig_country = px.bar(
        top_countries,
        x='Titles',
        y='Country',
        orientation='h',
        title="Country-wise Content"
    )

    fig_country.update_layout(yaxis={'categoryorder': 'total ascending'})

    st.plotly_chart(fig_country, use_container_width=True)

with col2:
    st.subheader("Top 10 Genres")

    fig_genre = px.bar(
        top_genres,
        x='Titles',
        y='Genre',
        orientation='h',
        title="Genre-wise Content"
    )

    fig_genre.update_layout(yaxis={'categoryorder': 'total ascending'})

    st.plotly_chart(fig_genre, use_container_width=True)

# Yearly content trend
st.subheader("Yearly Content Addition Trend")

trend_data = (
    filtered_df.dropna(subset=['date_added'])
    .assign(year_added=lambda x: x['date_added'].dt.year)
    .groupby('year_added')
    .size()
    .reset_index(name='Titles Added')
)

fig_trend = px.line(
    trend_data,
    x='year_added',
    y='Titles Added',
    markers=True,
    title="Netflix Content Addition Over the Years"
)

st.plotly_chart(fig_trend, use_container_width=True)