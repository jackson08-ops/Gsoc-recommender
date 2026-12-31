
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import ast

from pathlib import Path
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity
import os

# ======================================================
# 1. PAGE CONFIGURATION
# ======================================================

st.set_page_config(
    page_title="GSoC Finder",
    page_icon="🚀",
    layout="wide"
)


# ======================================================
# 2. LOAD TRAINED MODEL
# ======================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models" / "advanced_recommender"

DATA_PATH = (
    BASE_DIR / "data" / "processed"
    / "advanced_organisation_data.csv"
)


@st.cache_resource
def load_model():
    print("MODEL DIR:", MODEL_DIR)
    print("FILES:", os.listdir(MODEL_DIR))
    tfidf = joblib.load(
        MODEL_DIR / "tfidf_vectorizer.pkl"
    )

    skill_encoder = joblib.load(
        MODEL_DIR / "skill_encoder.pkl"
    )

    topic_encoder = joblib.load(
        MODEL_DIR / "topic_encoder.pkl"
    )

    org_tfidf = load_npz(
        MODEL_DIR / "organisation_tfidf.npz"
    )

    orgs = pd.read_csv(DATA_PATH)

    def parse_list(value):

        if isinstance(value, list):
            return value

        if pd.isna(value):
            return []

        try:
            return ast.literal_eval(value)

        except (ValueError, SyntaxError):
            return []

    orgs["TECH_SKILLS"] = (
        orgs["TECH_SKILLS"].apply(parse_list)
    )

    orgs["TOPICS"] = (
        orgs["TOPICS"].apply(parse_list)
    )

    # Reconstruct exact-match feature matrices
    skill_matrix = skill_encoder.transform(
        orgs["TECH_SKILLS"]
    )

    topic_matrix = topic_encoder.transform(
        orgs["TOPICS"]
    )

    return (
        tfidf,
        skill_encoder,
        topic_encoder,
        org_tfidf,
        orgs,
        skill_matrix,
        topic_matrix
    )


try:

    (
        tfidf,
        skill_encoder,
        topic_encoder,
        org_tfidf,
        orgs,
        skill_matrix,
        topic_matrix

    ) = load_model()

except Exception as e:

    st.error(
        "Unable to load the model. "
        "Check your model and data paths."
    )

    st.exception(e)

    st.stop()


# ======================================================
# 3. RECOMMENDATION FUNCTION
# ======================================================

def recommend_orgs(student_skills, student_topics, top_n):

    student_skills = [
        x.lower().strip()
        for x in student_skills
    ]

    student_topics = [
        x.lower().strip()
        for x in student_topics
    ]

    if not student_skills and not student_topics:
        return pd.DataFrame()

    # TF-IDF similarity

    student_document = (
        "technologies "
        + " ".join(student_skills)
        + " topics "
        + " ".join(student_topics)
    )

    student_vector = tfidf.transform(
        [student_document]
    )

    tfidf_scores = cosine_similarity(
        student_vector,
        org_tfidf
    ).flatten()

    # Skill overlap

    known_skills = set(skill_encoder.classes_)

    matched_skills = [
        s for s in student_skills
        if s in known_skills
    ]

    if matched_skills:

        skill_vector = skill_encoder.transform(
            [matched_skills]
        )[0]

        skill_scores = (
            skill_matrix @ skill_vector
        ) / len(matched_skills)

    else:

        skill_scores = np.zeros(len(orgs))

    # Topic overlap

    known_topics = set(topic_encoder.classes_)

    matched_topics = [
        t for t in student_topics
        if t in known_topics
    ]

    if matched_topics:

        topic_vector = topic_encoder.transform(
            [matched_topics]
        )[0]

        topic_scores = (
            topic_matrix @ topic_vector
        ) / len(matched_topics)

    else:

        topic_scores = np.zeros(len(orgs))

    # Hybrid score
    # Semantic model is not loaded in this app yet.
    # Redistribute its weight to TF-IDF.

    final_scores = (
        0.50 * tfidf_scores
        + 0.35 * skill_scores
        + 0.15 * topic_scores
    )

    results = orgs[
        ["NAME", "TECH_SKILLS", "TOPICS"]
    ].copy()

    results["TFIDF_SCORE"] = tfidf_scores

    results["SKILL_SCORE"] = skill_scores

    results["TOPIC_SCORE"] = topic_scores

    results["FINAL_SCORE"] = final_scores

    results["MATCHED_SKILLS"] = results[
        "TECH_SKILLS"
    ].apply(
        lambda x: [
            s for s in x
            if s.lower() in student_skills
        ]
    )

    results["MATCHED_TOPICS"] = results[
        "TOPICS"
    ].apply(
        lambda x: [
            t for t in x
            if t.lower() in student_topics
        ]
    )

    return (
        results
        .sort_values("FINAL_SCORE", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


# ======================================================
# 4. FRONTEND DESIGN
# ======================================================

st.title("🚀 GSoC Finder")

st.markdown(
    """
    ### Find the right Google Summer of Code organisations.

    Enter your technical skills and interests.
    Our hybrid recommendation model will find organisations
    matching your profile.
    """
)

st.divider()


# ======================================================
# 5. STUDENT INPUT
# ======================================================

st.subheader("👩‍💻 Build your student profile")

col1, col2 = st.columns(2)

with col1:

    st.markdown("#### Technical Skills")

    skill_options = sorted(
        skill_encoder.classes_.tolist()
    )

    selected_skills = st.multiselect(
        "Select your skills",
        options=skill_options,
        placeholder="Choose Python, ML, C++..."
    )

    custom_skills = st.text_input(
        "Other skills (comma separated)",
        placeholder="Example: React, SQL"
    )

with col2:

    st.markdown("#### Areas of Interest")

    topic_options = sorted(
        topic_encoder.classes_.tolist()
    )

    selected_topics = st.multiselect(
        "Select your interests",
        options=topic_options,
        placeholder="Choose AI, data science..."
    )

    top_n = st.slider(
        "Number of recommendations",
        min_value=3,
        max_value=20,
        value=10
    )


# ======================================================
# 6. GENERATE RECOMMENDATIONS
# ======================================================

st.divider()

if st.button(
    "Find My GSoC Organisations 🚀",
    type="primary",
    use_container_width=True
):

    extra_skills = [
        x.strip().lower()
        for x in custom_skills.split(",")
        if x.strip()
    ]

    student_skills = (
        selected_skills + extra_skills
    )

    student_topics = selected_topics

    if not student_skills and not student_topics:

        st.warning(
            "Please select at least one skill or topic."
        )

    else:

        with st.spinner("Finding your best matches..."):

            recommendations = recommend_orgs(
                student_skills,
                student_topics,
                top_n
            )

        st.session_state["recommendations"] = (
            recommendations
        )


# ======================================================
# 7. DISPLAY RESULTS
# ======================================================

if "recommendations" in st.session_state:

    recommendations = st.session_state[
        "recommendations"
    ]

    st.divider()

    st.subheader("🎯 Your Recommended Organisations")

    st.caption(
        "Ranked by hybrid content similarity. "
        "Scores are not admission probabilities."
    )

    if recommendations.empty:

        st.info("No recommendations found.")

    else:

        for i, row in recommendations.iterrows():

            with st.container(border=True):

                col1, col2 = st.columns([4, 1])

                with col1:

                    st.markdown(
                        f"### {i+1}. {row['NAME']}"
                    )

                    st.write(
                        "**Matched skills:**",
                        ", ".join(row["MATCHED_SKILLS"])
                        or "No exact skill match"
                    )

                    st.write(
                        "**Matched topics:**",
                        ", ".join(row["MATCHED_TOPICS"])
                        or "No exact topic match"
                    )

                with col2:

                    st.metric(
                        "Match score",
                        f"{row['FINAL_SCORE'] * 100:.1f}%"
                    )

                st.progress(
                    float(
                        np.clip(row["FINAL_SCORE"], 0, 1)
                    )
                )

                with st.expander("View score breakdown"):

                    st.write(
                        "TF-IDF similarity:",
                        round(float(row["TFIDF_SCORE"]), 3)
                    )

                    st.write(
                        "Skill overlap:",
                        round(float(row["SKILL_SCORE"]), 3)
                    )

                    st.write(
                        "Topic overlap:",
                        round(float(row["TOPIC_SCORE"]), 3)
                    )

                    st.write(
                        "Technologies:",
                        ", ".join(row["TECH_SKILLS"])
                    )

                    st.write(
                        "Organisation topics:",
                        ", ".join(row["TOPICS"])
                    )

        csv = recommendations.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download recommendations CSV",
            data=csv,
            file_name="my_gsoc_recommendations.csv",
            mime="text/csv"
        )


# ======================================================
# 8. FOOTER
# ======================================================

st.divider()

st.caption(
    "GSoC Finder | Built with Python, Scikit-learn and Streamlit"
)
