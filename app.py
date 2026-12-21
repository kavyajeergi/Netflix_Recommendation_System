
import streamlit as st
import pandas as pd
import joblib
import os

# ----------------------------------
# 1. PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="Netflix Recommendation Engine",
    page_icon="🎬",
    layout="wide"
)

# ----------------------------------
# 2. CUSTOM CSS
# ----------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #141414;
    color: white;
}

h1, h2, h3, p, label {
    color: white !important;
}

.stButton button {
    background-color: #E50914;
    color: white;
    border-radius: 8px;
    border: none;
    font-weight: bold;
    width: 100%;
}

.stButton button:hover {
    background-color: #B20710;
    color: white;
}

.movie-card {
    background-color: #292929;
    padding: 18px;
    border-radius: 10px;
    min-height: 150px;
    margin-bottom: 12px;
}

</style>
""", unsafe_allow_html=True)


# ----------------------------------
# 3. LOAD MODEL AND ARTIFACTS
# ----------------------------------

@st.cache_resource
def load_artifacts():

    base_path = "netflix_artifacts"

    model = joblib.load(
        os.path.join(base_path, "svd_model.pkl")
    )

    movies = pd.read_pickle(
        os.path.join(base_path, "movies.pkl")
    )

    user_history = joblib.load(
        os.path.join(base_path, "user_history.pkl")
    )

    user_ids = joblib.load(
        os.path.join(base_path, "user_ids.pkl")
    )

    return model, movies, user_history, user_ids


model, movies, user_history, user_ids = load_artifacts()


# ----------------------------------
# 4. RECOMMENDATION FUNCTION
# ----------------------------------

def recommend_movies(user_id, top_n=10):

    watched_movies = set(
        user_history.get(user_id, [])
    )

    all_movies = movies["movie_id"].unique()

    unseen_movies = [
        movie_id
        for movie_id in all_movies
        if movie_id not in watched_movies
    ]

    recommendations = []

    for movie_id in unseen_movies:

        predicted_rating = model.predict(
            user_id,
            int(movie_id)
        ).est

        recommendations.append(
            (movie_id, predicted_rating)
        )

    recommendations.sort(
        key=lambda x: x[1],
        reverse=True
    )

    top_movies = pd.DataFrame(
        recommendations[:top_n],
        columns=["movie_id", "predicted_rating"]
    )

    result = top_movies.merge(
        movies[["movie_id", "title", "year"]],
        on="movie_id",
        how="left"
    )

    return result


# ----------------------------------
# 5. HEADER
# ----------------------------------

st.markdown(
    "<h1 style='color:#E50914;'>NETFLIX</h1>",
    unsafe_allow_html=True
)

st.title("Discover Your Next Favourite Movie 🍿")

st.write(
    "Personalized movie recommendations "
    "powered by Machine Learning."
)

st.divider()


# ----------------------------------
# 6. USER SELECTION
# ----------------------------------

st.subheader("Select Your User Profile")

selected_user = st.selectbox(
    "Choose a user ID",
    user_ids
)

st.caption(
    "Choose an existing user from the training dataset."
)


# ----------------------------------
# 7. GENERATE RECOMMENDATIONS
# ----------------------------------

if st.button("Get My Recommendations"):

    with st.spinner("Finding movies for you..."):

        result = recommend_movies(
            selected_user,
            top_n=10
        )

    st.success("Your recommendations are ready!")

    st.subheader("Recommended For You ❤️")

    if result.empty:

        st.warning("No recommendations available.")

    else:

        columns = st.columns(2)

        for index, movie in result.iterrows():

            with columns[index % 2]:

                st.markdown(
                    f"""
                    <div class="movie-card">
                        <h3>{movie['title']}</h3>
                        <p>Release year: {movie['year']}</p>
                        <p style="color:#F5C518;">
                            ⭐ Predicted rating:
                            {movie['predicted_rating']:.2f}/5
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

st.divider()

st.caption(
    "Recommendation Engine | "
    "Collaborative Filtering | SVD"
)
