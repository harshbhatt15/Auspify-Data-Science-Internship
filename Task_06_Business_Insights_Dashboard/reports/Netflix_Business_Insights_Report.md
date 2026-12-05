# Netflix Business Insights Dashboard

## 1. Project Overview

This project is an end-to-end Data Science project developed
using the Netflix Movies and TV Shows dataset.

The main objective is to analyze Netflix's content catalogue,
identify important business insights, develop predictive
models, and build an interactive dashboard.

Technologies Used:
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Plotly
- Joblib

## 2. Business Problem

The objective is to understand the distribution of Netflix
content across countries, genres, ratings, and release years.

The project also explores historical content addition trends
and uses machine learning to estimate future monthly additions.

## 3. Dataset Description

The project uses the cleaned Netflix dataset prepared during
Task 1.

Dataset Shape:
- Total Records: 8,786
- Total Columns: 12
- Movies: 6,123
- TV Shows: 2,663

Important Features:
- show_id
- type
- title
- director
- country
- date_added
- release_year
- rating
- duration
- listed_in

## 4. Data Analysis and Key Findings

### Content Distribution
- Total Content: 8,786
- Movies: 6,123 (69.69%)
- TV Shows: 2,663 (30.31%)

### Top Countries
- United States: 3,240
- India: 1,056
- United Kingdom: 638
- Pakistan: 420
- Canada: 271

Country counts represent title-country associations.
A title associated with multiple countries can be counted
under each country.

### Top Genres
- International Movies: 2,751
- Dramas: 2,423
- Comedies: 1,673
- International TV Shows: 1,348
- Documentaries: 869

### Content Ratings
- TV-MA: 3,204
- TV-14: 2,155
- TV-PG: 861
- R: 798
- PG-13: 490

### Yearly Content Addition
The highest recorded content additions occurred in 2019,
with 2,013 titles.

Other notable years:
- 2020: 1,879
- 2021: 1,498

The 2021 data covers only part of the year.

## 5. Machine Learning Models

The project uses historical monthly content additions
to develop a regression-based prediction system.

Three models were trained and compared:

1. Linear Regression
2. Random Forest Regressor
3. Gradient Boosting Regressor

The dataset contained 108 monthly observations.

Data was divided chronologically:
- Training Samples: 86
- Testing Samples: 22

Input Features:
- month_index
- month_sin
- month_cos

Target Variable:
- content_added

## 6. Model Evaluation

The models were evaluated using Mean Absolute Error (MAE)
and Root Mean Squared Error (RMSE).

| Model | MAE | RMSE |
|---|---:|---:|
| Linear Regression | 40.31 | 47.77 |
| Random Forest | 52.92 | 61.16 |
| Gradient Boosting | 78.95 | 86.03 |

Linear Regression achieved the lowest MAE and RMSE
among the three tested models.

Therefore, Linear Regression was selected for integration
into the dashboard.

## 7. Interactive Dashboard

An interactive dashboard was developed using Streamlit
and Plotly.

Dashboard Features:

- Total content KPI
- Movies and TV Shows distribution
- Release year filters
- Country-wise content visualization
- Genre-wise content visualization
- Yearly content addition trend
- Future monthly content addition estimates

The dashboard allows users to explore the catalogue
through interactive filters and charts.

## 8. Business Recommendations

1. Explore opportunities for international and regional
   content expansion.

2. Maintain genre diversity while monitoring the strong
   representation of International Movies and Dramas.

3. Evaluate regional content opportunities in markets
   such as India, Japan, and South Korea.

4. Maintain a diverse catalogue across maturity ratings.

5. Use historical content addition trends as one input
   for preliminary content acquisition planning.

6. Regularly update the dataset and dashboard to support
   future analysis.

## 9. Limitations

- The dataset contains historical information ending in
  September 2021.
- The predictive model uses only 108 monthly observations.
- Linear Regression does not capture all sudden fluctuations.
- Predictions are experimental historical trend estimates.
- The dataset does not contain revenue, viewership,
  customer retention, or subscription information.
- Country counts can include the same title in multiple
  countries.

## 10. Conclusion

This project demonstrates an end-to-end Data Science
workflow, including data preparation, exploratory analysis,
machine learning, model evaluation, and interactive
dashboard development.

The final dashboard provides an accessible way to explore
Netflix catalogue patterns and historical content trends.

The project also demonstrates how machine learning
predictions can be integrated into a business analytics
dashboard.