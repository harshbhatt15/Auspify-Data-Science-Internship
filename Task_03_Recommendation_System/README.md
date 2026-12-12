# Task 03 – Netflix Content-Based Recommendation System

## Project Overview

This project develops a Content-Based Recommendation System using Netflix titles and their metadata.

The system recommends similar movies and TV shows by comparing features such as content type, director, country, genre, release year, and audience rating.

The recommendation engine uses TF-IDF vectorization and Cosine Similarity to identify similar Netflix titles.

## Objectives

- Extract relevant features from Netflix metadata.
- Perform text preprocessing.
- Convert text data into numerical vectors using TF-IDF.
- Calculate similarity between Netflix titles.
- Generate recommendations for selected titles.
- Evaluate recommendation results and identify model limitations.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Jupyter Notebook
- TF-IDF Vectorizer
- Cosine Similarity

## Dataset Information

The project uses the cleaned Netflix dataset prepared in Task 01.

- Total records: 8,786
- Selected features:
  - Type
  - Director
  - Country
  - Listed In (Genres)
  - Release Year
  - Rating

## Project Workflow

### 1. Data Loading

Loaded the cleaned Netflix dataset using Pandas.

### 2. Feature Extraction

Selected relevant metadata features for content similarity.

### 3. Text Preprocessing

- Handled missing values.
- Converted text into lowercase.
- Removed unnecessary whitespace.

### 4. Feature Combination

Combined selected metadata columns into a single `combined_features` column.

### 5. TF-IDF Vectorization

Used `TfidfVectorizer` to convert text features into numerical representations.

TF-IDF Matrix Shape: **(8786, 6558)**

### 6. Cosine Similarity

Calculated cosine similarity between all Netflix titles.

Similarity Matrix Shape: **(8786, 8786)**

### 7. Recommendation Generation

Created a recommendation function that accepts a Netflix title and returns the five most similar titles.

### 8. Model Evaluation

Tested recommendations using titles such as Stranger Things and The Witcher.

Investigated identical feature combinations that resulted in similarity scores of 1.0.

## Sample Recommendation Results

### Stranger Things

| Recommended Title | Similarity Score |
|---|---:|
| Chilling Adventures of Sabrina | 0.937283 |
| Nightflyers | 0.909631 |
| The OA | 0.903838 |
| Helix | 0.895885 |
| The Vampire Diaries | 0.869615 |

### The Witcher

| Recommended Title | Similarity Score |
|---|---:|
| Van Helsing | 1.000000 |
| Bard of Blood | 0.908671 |
| Marvel's Jessica Jones | 0.907127 |
| Another Life | 0.869377 |
| V Wars | 0.863942 |

## Key Findings

- The recommendation system successfully generates five recommendations for a selected title.
- Adding release year and rating changed the recommendation rankings and similarity scores.
- Some titles have identical metadata combinations, resulting in a cosine similarity score of 1.0.
- Similar metadata does not necessarily mean identical storylines.

## Model Limitations

- The dataset does not contain cast or description information.
- Recommendations are based on metadata rather than storyline understanding.
- Titles with identical feature combinations can receive a similarity score of 1.0.
- Similarity scores measure metadata similarity, not actual user preference or recommendation accuracy.

## Project Structure

```text
Task_03_Recommendation_System/
│
├── dataset/
│   └── netflix_cleaned.csv
│
├── notebooks/
│   └── 01_recommendation_system.ipynb
│
├── README.md
└── requirements.txt
```

## Conclusion

This project demonstrates how content-based recommendation systems work using NLP and machine learning techniques.

By combining metadata, applying TF-IDF vectorization, and calculating cosine similarity, the system can identify and recommend Netflix titles with similar features.

The project also highlights the importance of evaluating recommendation quality and understanding model limitations.