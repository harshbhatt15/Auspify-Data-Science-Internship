import html
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

st.set_page_config(page_title="Netflix Catalog Analytics", page_icon="🎬", layout="wide")

RED, DEEP, INK, PANEL, MUTED = "#E50914", "#8c0710", "#0b0b0c", "#161617", "#8a8a8f"
SHADES = [RED, "#b20710", "#f5f5f1", "#5c5c60", "#2e2e31"]

# ---------- styling ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Sans:wght@400;500;700&display=swap');
html, body, [class*="css"], .stMarkdown, p, label { font-family: 'DM Sans', sans-serif; }
h1, h2, h3, .display { font-family: 'Bebas Neue', sans-serif !important; letter-spacing: .04em; font-weight: 400 !important; }
.block-container { padding: 2rem 3rem 4rem; max-width: 1500px; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { border-right: 1px solid #242427; }

.hero { padding: 2.2rem 2.4rem; border-radius: 6px; margin-bottom: 1.6rem;
  background: radial-gradient(120% 140% at 0% 0%, rgba(229,9,20,.35) 0%, rgba(11,11,12,0) 55%), #121213;
  border: 1px solid #242427; }
.hero .brand { font-family:'Bebas Neue'; color:#E50914; font-size:2.4rem; letter-spacing:.12em; line-height:1; }
.hero h1 { font-size: 3.4rem; margin: .3rem 0 .2rem; line-height: 1; }
.hero p { color:#a5a5aa; margin:0; max-width: 60ch; }

/* KPI tiles styled like a ticket stub */
.kpi { background:#161617; border:1px solid #242427; border-left:4px solid #E50914;
  padding: 1rem 1.2rem; border-radius: 4px; }
.kpi .v { font-family:'Bebas Neue'; font-size:2.6rem; line-height:1; color:#fff; }
.kpi .l { color:#8a8a8f; font-size:.85rem; margin-top:.2rem; }

.section { font-family:'Bebas Neue'; font-size:1.6rem; letter-spacing:.06em; margin: 1.6rem 0 .2rem; }
.section small { font-family:'DM Sans'; font-size:.85rem; color:#8a8a8f; letter-spacing:0; margin-left:.6rem; }
div[data-testid="stPlotlyChart"] { background:#161617; border:1px solid #242427; border-radius:4px; padding:.4rem; }
.rec { background:#161617; border:1px solid #242427; border-radius:4px; padding:1rem 1.2rem; margin-bottom:.8rem; }
.rec .t { font-family:'Bebas Neue'; font-size:1.6rem; letter-spacing:.04em; line-height:1.1; }
.rec .m { color:#8a8a8f; font-size:.85rem; margin:.15rem 0 .5rem; }
.rec .d { color:#c9c9cd; font-size:.92rem; max-width:80ch; }
.rec .score { float:right; font-family:'Bebas Neue'; font-size:1.8rem; color:#E50914; }
.bar { height:3px; background:#242427; margin-top:.7rem; } .bar > div { height:3px; background:#E50914; }
.stTabs [data-baseweb="tab"] { font-family:'Bebas Neue'; font-size:1.2rem; letter-spacing:.06em; }
@media (max-width: 768px) {
  .block-container { padding: 1rem 1rem 3rem; }
  .hero { padding: 1.2rem; }
  .hero h1 { font-size: 2.2rem; }
  .hero .brand { font-size: 1.8rem; }
  .kpi .v { font-size: 2rem; }
  .rec .score { font-size: 1.3rem; }
}
</style>
""", unsafe_allow_html=True)

# ---------- data ----------
def find_csv():
    """Look for the dataset next to app.py and in nearby data folders (works locally and on Streamlit Cloud)."""
    here = Path(__file__).resolve().parent
    names = ["netflix_cleaned.csv"]
    folders = [here, here / "data", here.parent, here.parent / "data", here.parent.parent / "data",
               here.parent.parent / "Task_01_Data_Cleaning" / "data"]
    for folder in folders:
        for name in names:
            if (folder / name).exists():
                return folder / name
    # last resort: any netflix csv anywhere under the project
    for hit in here.parent.rglob("netflix_cleaned.csv"):
        return hit
    raise FileNotFoundError("netflix_cleaned.csv not found")

@st.cache_data
def load():
    df = pd.read_csv(find_csv())
    df["date_added"] = pd.to_datetime(df["date_added"].str.strip(), errors="coerce")
    df["year_added"] = df["date_added"].dt.year
    df["country"] = df["country"].fillna("Unknown")
    df["rating"] = df["rating"].fillna("Not rated")
    df["minutes"] = pd.to_numeric(df["duration"].where(df["type"] == "Movie").str.extract(r"(\d+)")[0], errors="coerce")
    df["seasons"] = pd.to_numeric(df["duration"].where(df["type"] == "TV Show").str.extract(r"(\d+)")[0], errors="coerce")
    return df

try:
    df = load()
except FileNotFoundError:
    st.error("Could not find `netflix_cleaned.csv`. Commit it to your repo inside the dashboard folder (or a `data` folder next to it).")
    st.stop()

@st.cache_resource(show_spinner="Building the recommendation model...")
def build_models(_df):
    d = _df.copy()
    # Columns the cleaned CSV may not have are created empty, so nothing crashes
    for col in ["type", "director", "country", "listed_in", "release_year", "rating", "description", "cast"]:
        if col not in d.columns:
            d[col] = ""
        d[col] = d[col].fillna("").astype(str).str.lower().str.strip()

    # Task 3 notebook model: same features and settings as 01_recommendation_system.ipynb
    base = d["type"] + " " + d["director"] + " " + d["country"] + " " + d["listed_in"] + " " + d["release_year"] + " " + d["rating"]
    m_base = TfidfVectorizer(stop_words="english").fit_transform(base)

    # Enhanced model: adds plot description and top cast, and weights genres more heavily
    cast = d["cast"].apply(lambda c: " ".join(x.strip().replace(" ", "_") for x in c.split(",")[:4]))
    rich = (d["listed_in"].str.replace(",", " ") + " ") * 3 + d["description"] + " " + cast + " " + base
    m_rich = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit_transform(rich)
    models = {"Task 3 model": m_base}
    if (d["description"] != "").any() or (d["cast"] != "").any():
        models["Enhanced (plot + cast)"] = m_rich
    return models

MODELS = build_models(df)

def recommend(idx, n=8, same_type=True, min_year=None, model="Task 3 model"):
    M = MODELS[model]
    # TF-IDF rows are L2-normalised, so this equals cosine_similarity but only computes one row
    sims = linear_kernel(M[idx], M).ravel()
    out = df.assign(score=sims).drop(index=idx)
    if same_type: out = out[out["type"] == df.loc[idx, "type"]]
    if min_year: out = out[out["release_year"] >= min_year]
    return out.nlargest(n, "score")

def style(fig, h=360, legend=False):
    fig.update_layout(height=h, paper_bgcolor=PANEL, plot_bgcolor=PANEL, showlegend=legend,
        font=dict(family="DM Sans", color="#d7d7da"), margin=dict(l=16, r=16, t=16, b=16),
        xaxis=dict(gridcolor="#242427", zeroline=False), yaxis=dict(gridcolor="#242427", zeroline=False),
        legend=dict(orientation="h", y=1.08, x=0))
    return fig

# ---------- sidebar ----------
with st.sidebar:
    st.markdown("<div class='display' style='font-size:1.8rem;color:#E50914'>FILTERS</div>", unsafe_allow_html=True)
    types = st.multiselect("Type", df["type"].unique(), default=list(df["type"].unique()))
    yr_min, yr_max = int(df["release_year"].min()), int(df["release_year"].max())
    years = st.slider("Release year", yr_min, yr_max, (1990, yr_max))
    ratings = st.multiselect("Rating", sorted(df["rating"].unique()))
    countries = st.multiselect("Country", sorted({c.strip() for s in df["country"] for c in s.split(",") if c.strip()}))

f = df[df["type"].isin(types) & df["release_year"].between(*years)]
if ratings: f = f[f["rating"].isin(ratings)]
if countries:
    f = f[f["country"].apply(lambda s: bool({c.strip() for c in s.split(",")} & set(countries)))]

if f.empty:
    st.warning("No titles match these filters. Widen the release-year range or remove a filter in the sidebar.")
    st.stop()

# ---------- hero ----------
st.markdown("""
<div class="hero">
  <div class="brand">NETFLIX</div>
  <h1>Catalog Analytics</h1>
  <p>What Netflix adds, where it comes from, and how the library has changed over time.</p>
</div>""", unsafe_allow_html=True)

# ---------- KPIs ----------
n_movies = (f["type"] == "Movie").sum(); n_tv = (f["type"] == "TV Show").sum()
n_countries = len({c.strip() for s in f["country"] for c in s.split(",") if c.strip() != "Unknown"})
k = st.columns(5)
kpis = [(f"{len(f):,}", "Titles"), (f"{n_movies:,}", "Movies"), (f"{n_tv:,}", "TV shows"),
        (f"{n_countries}", "Countries"), (f"{f['minutes'].median():.0f} min" if n_movies else "–", "Median movie length")]
for col, (v, l) in zip(k, kpis):
    col.markdown(f"<div class='kpi'><div class='v'>{v}</div><div class='l'>{l}</div></div>", unsafe_allow_html=True)

st.caption(f"Showing {len(f):,} of {len(df):,} titles. Change the filters in the sidebar to narrow it down.")

# ---------- growth + split ----------
st.markdown("<div class='section'>Library growth<small>Titles added per year, by type</small></div>", unsafe_allow_html=True)
c1, c2 = st.columns([2.2, 1])
g = f.dropna(subset=["year_added"]).groupby(["year_added", "type"]).size().reset_index(name="n")
fig = px.area(g, x="year_added", y="n", color="type", color_discrete_sequence=[RED, "#f5f5f1"],
              labels={"year_added": "Year added to Netflix", "n": "Titles added", "type": "Type"})
fig.update_traces(line_width=2)
c1.plotly_chart(style(fig, legend=True), width="stretch")

split = f["type"].value_counts()
fig = go.Figure(go.Pie(labels=split.index, values=split.values, hole=.68, marker=dict(colors=[RED, "#4a4a50"]),
                       textinfo="label+percent", textposition="outside", sort=False))
fig.add_annotation(text=f"<b>{len(f):,}</b><br>titles", showarrow=False, font=dict(size=18))
c2.plotly_chart(style(fig), width="stretch")

# ---------- genres + countries ----------
st.markdown("<div class='section'>Where it comes from<small>Genres and countries</small></div>", unsafe_allow_html=True)
c1, c2 = st.columns(2)
genres = (f["listed_in"].dropna().str.split(",").explode().str.strip().value_counts().head(12).iloc[::-1]
          .rename_axis("genre").reset_index(name="titles"))
fig = px.bar(genres, x="titles", y="genre", orientation="h", color="titles",
             color_continuous_scale=[DEEP, RED, "#ff4d55"], labels={"titles": "Number of titles", "genre": ""})
fig.update_layout(coloraxis_showscale=False)
c1.plotly_chart(style(fig, 420), width="stretch")

cn = f[f["country"] != "Unknown"]["country"].str.split(",").explode().str.strip()
cn = cn[cn != ""].value_counts().head(10).rename_axis("country").reset_index(name="titles")
fig = px.choropleth(cn, locations="country", locationmode="country names", color="titles", hover_name="country",
                    color_continuous_scale=["#7a0d14", RED], labels={"titles": "Titles"})
fig.update_geos(
    projection_type="natural earth", showframe=False, bgcolor="#0d0d0f",
    showocean=True, oceancolor="#0d0d0f",
    showland=True, landcolor="#2b2b2f",
    showcountries=True, countrycolor="#4b4b51", countrywidth=0.6,
    showcoastlines=True, coastlinecolor="#5a5a60", coastlinewidth=0.6,
    showlakes=True, lakecolor="#0d0d0f",
    lataxis_showgrid=True, lonaxis_showgrid=True, lataxis_gridcolor="#1c1c1f", lonaxis_gridcolor="#1c1c1f")
fig.update_layout(coloraxis_showscale=False)
c2.plotly_chart(style(fig, 420), width="stretch")
c2.caption("Top 10 countries by number of titles. Brighter red means more titles; hover a country for its count.")

# ---------- deep dive ----------
st.markdown("<div class='section'>Deep dive</div>", unsafe_allow_html=True)
t1, t2, t3, t4, t5 = st.tabs(["Ratings", "Movie length", "Release vs. added", "Browse titles", "Recommend"])

with t1:
    r = f.groupby(["rating", "type"]).size().reset_index(name="n")
    order = f["rating"].value_counts().index
    fig = px.bar(r, x="rating", y="n", color="type", barmode="stack", category_orders={"rating": list(order)},
                 color_discrete_sequence=[RED, "#f5f5f1"], labels={"rating": "Rating", "n": "Number of titles", "type": "Type"})
    st.plotly_chart(style(fig, legend=True), width="stretch")

with t2:
    m = f.dropna(subset=["minutes"])
    m = m[m["minutes"] < 250]
    fig = px.histogram(m, x="minutes", nbins=40, color_discrete_sequence=[RED],
                       labels={"minutes": "Movie length (minutes)"})
    fig.update_yaxes(title_text="Number of movies")
    fig.add_vline(x=m["minutes"].median(), line_dash="dot", line_color="#f5f5f1",
                  annotation_text=f"median {m['minutes'].median():.0f} min", annotation_font_color="#f5f5f1")
    st.plotly_chart(style(fig), width="stretch")

with t3:
    h = f.dropna(subset=["year_added"])
    fig = px.density_heatmap(h, x="release_year", y="year_added", nbinsx=40,
                             color_continuous_scale=["#0b0b0c", DEEP, RED, "#ffd6d8"],
                             labels={"release_year": "Release year", "year_added": "Year added to Netflix"})
    fig.update_layout(coloraxis_showscale=False)
    st.caption("Bright cells = many titles. Bright cells far above the diagonal are older titles Netflix added later.")
    st.plotly_chart(style(fig, 400), width="stretch")

with t4:
    q = st.text_input("Search title, cast or director")
    view = f
    if q:
        cols = [c for c in ["title", "cast", "director"] if c in f.columns]
        mask = f[cols].fillna("").apply(lambda c: c.astype(str).str.contains(q, case=False, regex=False)).any(axis=1)
        view = f[mask]
    st.dataframe(view[["title", "type", "release_year", "rating", "country", "listed_in", "duration"]].head(500),
                 width="stretch", hide_index=True, height=420)

with t5:
    st.markdown("Pick something you liked and get similar titles, ranked by shared genres, cast, director, country and plot keywords.")
    a, b, c = st.columns([2.4, 1, 1])
    pick = a.selectbox("A title you liked", sorted(df["title"].unique()), index=None, placeholder="Start typing a title...")
    n = b.slider("How many", 3, 15, 8)
    same = c.toggle("Same type only", value=True)
    d1, d2 = st.columns([1.4, 1])
    model = d1.radio("Model", list(MODELS), horizontal=True,
                     help="Task 3 model = type, director, country, genre, year, rating (your notebook). Enhanced also uses plot text and cast.")
    recent = d2.checkbox("Only titles released since 2010", value=False)
    if pick:
        idx = df.index[df["title"] == pick][0]
        src = df.loc[idx]
        st.markdown(f"<div class='section'>Because you liked {html.escape(str(src['title']))}<small>{html.escape(str(src['type']))} | {src['release_year']} | {html.escape(str(src['listed_in']))}</small></div>", unsafe_allow_html=True)
        recs = recommend(idx, n, same, 2010 if recent else None, model)
        for _, r in recs.iterrows():
            pct = int(round(100 * r["score"]))
            desc = r.get("description", "")
            desc = html.escape(desc) if isinstance(desc, str) else ""
            e = lambda v: html.escape(str(v))
            st.markdown(f"""<div class="rec"><span class="score">{pct}% similar</span>
              <div class="t">{e(r['title'])}</div>
              <div class="m">{e(r['type'])} | {e(r['release_year'])} | {e(r['rating'])} | {e(r['listed_in'])}</div>
              <div class="d">{desc}</div><div class="bar"><div style="width:{pct}%"></div></div></div>""", unsafe_allow_html=True)
    else:
        st.info("Choose a title above to see recommendations.")
