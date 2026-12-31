# GSoC Organisation Recommender System

An intelligent Machine Learning-based recommendation system that helps students discover suitable Google Summer of Code (GSoC) organisations based on their technical skills and areas of interest.

## Project Overview

Finding the right GSoC organisation can be challenging, especially for beginners. This project aims to simplify the process by recommending organisations based on a student's technical skill set and preferred topics.

The system uses a hybrid recommendation approach combining TF-IDF similarity, skill matching and topic matching.

## Objectives

- Analyse historical GSoC organisation data.
- Explore technologies and topics associated with participating organisations.
- Build a content-based recommendation system.
- Develop a hybrid recommendation model.
- Create an interactive web application using Streamlit.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- TF-IDF Vectorization
- MultiLabelBinarizer
- Cosine Similarity
- Streamlit
- Matplotlib

## Recommendation Methodology

The hybrid recommender combines three similarity components:

1. **TF-IDF Similarity:** Measures similarity between student interests and organisation descriptions.
2. **Skill Matching:** Measures overlap between student skills and organisation technologies.
3. **Topic Matching:** Measures overlap between student interests and organisation topics.

The current hybrid scoring formula is:

`Hybrid Score = 0.50 × TF-IDF + 0.35 × Skill Match + 0.15 × Topic Match`

## Project Structure

```text
Gsoc_recommender/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   └── processed/
│
├── models/
│   └── advanced_recommender/
│
└── notebooks/
    ├── Gsoc_Scrapped.ipynb
    ├── Data_clean_and_EDA.ipynb
    ├── feature_engineering.ipynb
    ├── 05_Content_Based_Recommender.ipynb
    ├── 06_Student_Profile_Recommender.ipynb
    ├── 07_Model_Evaluation.ipynb
    └── advanced.ipynb
```

## How to Run

1. Clone this repository.
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

3. Run the Streamlit application:

```bash
streamlit run app.py
```

## Evaluation

The project includes an offline proxy evaluation using simulated student profiles and metrics such as Precision@K, Recall@K and NDCG@K.



*This is an ongoing project. Recommendations are intended as guidance and do not guarantee GSoC selection.*
