# Netflix Recommendation System

A collaborative-filtering movie recommendation system built with the **Netflix Prize dataset**, **Singular Value Decomposition (SVD)**, and **Streamlit**. The application recommends movies a selected user has not watched, ranks them by predicted rating, and displays the top 10 recommendations.

<p align="center">
  <a href="https://netflixrecommendationsystem-jcfp3txsm2tkawdmkspwwc.streamlit.app/">
    <strong>🚀 Try the Live App</strong>
  </a>
  &nbsp; | &nbsp;
  <a href="https://github.com/kavyajeergi/Netflix_Recommendation_System">
    <strong>📂 View Source Code</strong>
  </a>
</p>

---

## Project Overview

Streaming platforms have large movie catalogs, so helping users discover relevant movies is an important recommendation problem. This project uses historical user ratings to learn user–movie preferences and predict how a user may rate movies they have not watched.

The project covers the end-to-end workflow:

1. Load and prepare the Netflix Prize rating data.
2. Explore and preprocess user–movie ratings.
3. Train a collaborative-filtering model using SVD.
4. Evaluate rating prediction and top-N recommendation quality.
5. Save the trained model and supporting data artifacts.
6. Serve recommendations through an interactive Streamlit application.

## Live Demo

**[Open the Netflix Recommendation App](https://netflixrecommendationsystem-jcfp3txsm2tkawdmkspwwc.streamlit.app/)**

In the app, select an available user ID to see a ranked list of recommended movies. The application uses the selected user's rating history, excludes movies already watched by that user, predicts ratings for eligible movies, and displays the top 10 recommendations.

## Features

- **Personalized recommendations:** Generates recommendations for a selected user based on historical ratings.
- **Collaborative filtering:** Learns patterns from user–movie rating interactions.
- **SVD model:** Uses matrix factorization to estimate missing user–movie ratings.
- **Top-10 ranking:** Sorts eligible movies by predicted rating.
- **Watched-movie filtering:** Avoids recommending movies already present in the selected user's history.
- **Interactive web app:** Makes the recommendation workflow accessible through Streamlit.

## Dataset

This project uses the **Netflix Prize dataset**, including:

- `movie_titles.csv` — movie ID, release year, and movie title.
- `combined_data_1.txt` — user ratings grouped by movie ID.
- https://www.kaggle.com/datasets/netflix-inc/netflix-prize-data?resource=download&select=movie_titles.csv

The ratings file uses a movie-oriented format: a line ending in `:` identifies a movie ID, and the following lines contain user IDs and ratings for that movie. The data-loading process associates each rating with its corresponding movie.

The project initially worked with a sample of approximately **2 million ratings** to make experimentation and model development more manageable.

> The Netflix Prize dataset is large. Download the required files from the dataset source and follow the repository's data-loading instructions. Do not commit large raw dataset files to GitHub unless you intentionally want to store them there and have checked GitHub's file-size limits.

## Methodology

### 1. Data preparation

- Read movie metadata and rating records.
- Parse the movie-grouped rating file and associate each rating with its movie ID.
- Combine ratings with movie metadata so recommendations can be displayed with readable movie titles and release years.
- Build user rating histories to identify movies each user has already rated.

When parsing movie titles, preserve commas that may occur inside a title. A split limited to the first two delimiters (for example, `split(',', 2)`) helps retain the remaining title text.

### 2. Collaborative filtering

Collaborative filtering recommends items based on patterns in user behavior. Rather than relying only on movie descriptions or genres, it learns from rating relationships across users and movies.

### 3. Singular Value Decomposition (SVD)

SVD is a matrix-factorization technique used by the Surprise recommendation library. It represents users and movies using learned latent factors. The model uses these factors to estimate a rating for a user–movie pair.

At a high level:

1. The model receives historical user–movie ratings.
2. It learns latent representations for users and movies.
3. It predicts ratings for user–movie pairs that are not in the training history.
4. The application ranks unseen movies by predicted rating and returns the highest-ranked results.

### 4. Recommendation generation

For a selected user, the application:

1. Retrieves the user's known rating history.
2. Identifies movies the user has not rated.
3. Predicts a rating for each eligible movie using the trained SVD model.
4. Sorts movies by predicted rating.
5. Displays the top 10 recommendations with movie title, release year, and predicted rating.

## Model Evaluation

A recommendation system should be evaluated both on how accurately it predicts ratings and on how useful its ranked recommendations may be.

| Metric | What it measures |
|---|---|
| **RMSE** (Root Mean Squared Error) | Average prediction error, with larger errors penalized more heavily. Lower is better. |
| **MAE** (Mean Absolute Error) | Average absolute difference between actual and predicted ratings. Lower is better. |
| **Precision@10** | Among the top 10 recommended movies, the proportion considered relevant. Higher is better. |
| **Recall@10** | The proportion of relevant movies retrieved in the top 10. Higher is better. |
| **NDCG@10** | Ranking quality that gives more credit when relevant movies appear nearer the top. Higher is better. |

The project explores SVD model configurations, including baseline/default and tuned settings. **Insert the measured values from your model evaluation output here** if you want to publish a results table; metric values are intentionally not fabricated in this README.

| Model configuration | RMSE | MAE |
|---|---:|---:|
| Baseline / default SVD | Add measured value | Add measured value |
| Tuned SVD | Add measured value | Add measured value |

If you have calculated ranking metrics, you can add them in a separate table:

| Model configuration | Precision@10 | Recall@10 | NDCG@10 |
|---|---:|---:|---:|
| Evaluated model | Add measured value | Add measured value | Add measured value |

## Tech Stack

- **Python** — data processing and model development
- **Pandas / NumPy** — data manipulation
- **Surprise** — collaborative-filtering algorithms and SVD
- **Joblib / Pickle** — model and artifact persistence
- **Streamlit** — interactive application
- **GitHub** — source-code version control
- **Streamlit Community Cloud** — application deployment

## Repository Artifacts

The application uses saved artifacts so that it can load the trained model instead of training it every time it starts. The project artifacts include:

| Artifact | Purpose |
|---|---|
| `svd_model.pkl` | Trained SVD recommendation model |
| `movies.pkl` | Movie metadata used to display recommendation details |
| `user_history.pkl` | User rating history used to exclude already-watched movies |
| `model_metrics.json` | Saved model evaluation metrics, if generated by the training workflow |

The exact files present in the repository may vary as the project evolves.

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/kavyajeergi/Netflix_Recommendation_System.git
cd Netflix_Recommendation_System
```

### 2. Create and activate a virtual environment

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows**

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

If the repository does not contain a `requirements.txt` file, install the packages listed in the project setup instead. Use a Python and package-version combination compatible with the saved Surprise model artifact.

### 4. Add the required data and model files

Make sure the files expected by `app.py` are available in the locations referenced by the code. Depending on the repository setup, these may include:

- `svd_model.pkl`
- `movies.pkl`
- `user_history.pkl`
- The Netflix Prize source data files, if required by the app or preprocessing workflow

### 5. Start the Streamlit app

```bash
streamlit run app.py
```

Streamlit will print a local URL, usually:

```text
http://localhost:8501
```

## Important Notes

- **Model compatibility:** Surprise models are serialized Python objects. Keep the Surprise and related dependency versions compatible between training and deployment. If a saved model fails to load after a dependency upgrade, retrain and save it using the deployment environment's compatible versions.
- **Dataset availability:** Raw Netflix Prize files may not be included in the Git repository because of their size.
- **Recommendation scope:** Recommendations are based on the rating data and users available to the trained model. A user or movie absent from the model's training data may require a separate cold-start strategy.
- **Evaluation:** Offline metrics indicate performance on the chosen evaluation split; they do not guarantee that every recommendation will match an individual user's current interests.

## Future Improvements

- Add movie posters and richer movie details.
- Add genre- or content-based recommendations to complement collaborative filtering.
- Build a hybrid recommendation model.
- Add a strategy for new users with little or no rating history.
- Allow users to provide ratings and refresh their recommendations.
- Compare additional algorithms and evaluate ranking quality across different user groups.

## Acknowledgements

- **Netflix Prize dataset** for the movie-rating data.
- **Surprise** for recommendation-system algorithms and SVD implementation.
- **Streamlit** for the interactive application framework.

---

## Author

**Kavya Jeergi**

- GitHub: [kavyajeergi](https://github.com/kavyajeergi)
- Project repository: [Netflix Recommendation System](https://github.com/kavyajeergi/Netflix_Recommendation_System)
- Live application: [Netflix Recommendation System – Streamlit](https://netflixrecommendationsystem-jcfp3txsm2tkawdmkspwwc.streamlit.app/)
