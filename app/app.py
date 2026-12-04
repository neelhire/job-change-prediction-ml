
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Talent Insight | Job Change Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "job_change_prediction_model.pkl"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load the prediction model: {e}")
    st.stop()

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------


st.markdown("""
<style>
    /* Main application background */
    .stApp {
        background-color: #F4F7FB;
        color: #243746;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #142B3B;
    }

    [data-testid="stSidebar"] * {
        color: #FFFFFF;
    }

    /* Hero banner */
    .hero {
        background: linear-gradient(120deg, #142B3B, #176B72);
        padding: 35px;
        border-radius: 16px;
        color: #FFFFFF;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: #FFFFFF !important;
        font-size: 34px;
        margin-bottom: 8px;
    }

    .hero p {
        color: #D9E8EC !important;
        font-size: 16px;
    }

    /* Main headings */
    .main h1, .main h2, .main h3,
    .main h4, .main h5, .main h6 {
        color: #142B3B !important;
    }

    .section-heading {
        color: #142B3B !important;
        font-size: 21px;
        font-weight: 700;
        margin-top: 15px;
        margin-bottom: 12px;
    }

    /* General main-page text */
    .main p, .main span {
        color: #243746;
    }

    /* Input labels */
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label,
    .main label {
        color: #243746 !important;
        font-weight: 600;
    }

    /* Input fields */
    .stSelectbox div[data-baseweb="select"] > div {
        border-radius: 9px;
    }

    /* Prediction result card */
    .result-card {
        background: #FFFFFF;
        border-radius: 14px;
        padding: 25px;
        border: 1px solid #E2E8F0;
        text-align: center;
        margin-top: 20px;
    }

    .result-card h2,
    .result-card h3,
    .result-card p {
        color: #142B3B !important;
    }

    /* Prediction button */
    div.stButton > button {
        background-color: #176B72;
        color: #FFFFFF !important;
        border-radius: 9px;
        border: none;
        height: 48px;
        font-size: 16px;
        font-weight: 600;
        width: 100%;
    }

    div.stButton > button:hover {
        background-color: #12565C;
        color: #FFFFFF !important;
    }

    /* Hide Streamlit footer */
    footer {
        visibility: hidden;
    }
    /* Keep prediction button text readable */
    div.stButton > button,
    div.stButton > button p {
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }

    /* Form submit button */
    [data-testid="stFormSubmitButton"] button {
        background-color: #176B72 !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 9px !important;
        font-weight: 700 !important;
        min-height: 48px;
    }

    [data-testid="stFormSubmitButton"] button p,
    [data-testid="stFormSubmitButton"] button span {
        color: #FFFFFF !important;
    }

    [data-testid="stFormSubmitButton"] button:hover {
        background-color: #12565C !important;
        color: #FFFFFF !important;
    }

    /* Job change probability metric */
    [data-testid="stMetric"] {
        background-color: #FFFFFF !important;
        border: 1px solid #DCE5ED;
        border-radius: 12px;
        padding: 18px;
    }

    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p {
        color: #243746 !important;
        font-weight: 600 !important;
    }

    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] div {
        color: #176B72 !important;
        font-weight: 800 !important;
    }

    [data-testid="stCaptionContainer"] p {
        color: #526575 !important;
    }

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.markdown("## 📊 Talent Insight")
    st.caption("Machine Learning Application")

    st.divider()

    st.markdown("### About the Project")
    st.write(
        "An employee job-change prediction application "
        "powered by a Soft Voting Ensemble Classifier."
    )

    st.divider()

    st.markdown("### Model Information")
    st.write("**Algorithm:** Soft Voting Ensemble")
    st.write("**Validation F1-score:** 65.29%")
    st.write("**Validation ROC-AUC:** 82.01%")

    st.divider()

    st.caption("Developed using Python, Scikit-learn and Streamlit.")

# --------------------------------------------------
# HERO SECTION
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>Employee Job Change Predictor</h1>
    <p>
        Discover potential job-change intentions through
        machine learning. Enter candidate information
        to generate a prediction.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="section-heading">👤 Candidate Information</div>',
    unsafe_allow_html=True
)

st.write(
    "Complete the following information about the candidate."
)

# --------------------------------------------------
# INPUT OPTIONS
# --------------------------------------------------

missing_option = "Not provided"

experience_options = (
    [missing_option] +
    [str(i) for i in range(1, 21)] +
    [">20"]
)

last_job_options = [
    missing_option, "never", "1", "2", "3", "4", ">4"
]

company_size_options = [
    missing_option, "<10", "10/49", "50-99",
    "100-500", "500-999", "1000-4999",
    "5000-9999", "10000+"
]

# --------------------------------------------------
# CANDIDATE INPUT FORM
# --------------------------------------------------

with st.form("prediction_form"):

    # PERSONAL AND EDUCATIONAL DETAILS

    st.markdown("### 🎓 Education & Personal Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox(
            "Gender",
            [missing_option, "Male", "Female", "Other"]
        )

    with col2:
        education_level = st.selectbox(
            "Education Level",
            [
                missing_option,
                "Graduate",
                "Masters",
                "High School",
                "Phd",
                "Primary School"
            ]
        )

    with col3:
        major_discipline = st.selectbox(
            "Major Discipline",
            [
                missing_option,
                "STEM",
                "Business Degree",
                "Arts",
                "Humanities",
                "No Major",
                "Other"
            ]
        )

    st.divider()

    # PROFESSIONAL DETAILS

    st.markdown("### 💼 Professional Experience")

    col1, col2, col3 = st.columns(3)

    with col1:
        experience = st.selectbox(
            "Total Experience (Years)",
            experience_options
        )

    with col2:
        relevent_experience = st.selectbox(
            "Relevant Experience",
            [
                missing_option,
                "Has relevent experience",
                "No relevent experience"
            ]
        )

    with col3:
        last_new_job = st.selectbox(
            "Years Since Last Job Change",
            last_job_options
        )

    st.divider()

    # COMPANY DETAILS

    st.markdown("### 🏢 Company & Employment Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        company_size = st.selectbox(
            "Company Size",
            company_size_options
        )

    with col2:
        company_type = st.selectbox(
            "Company Type",
            [
                missing_option,
                "Pvt Ltd",
                "Funded Startup",
                "Early Stage Startup",
                "Other",
                "Public Sector",
                "NGO"
            ]
        )

    with col3:
        enrolled_university = st.selectbox(
            "University Enrollment",
            [
                missing_option,
                "no_enrollment",
                "Full time course",
                "Part time course"
            ]
        )

    st.divider()

    # LOCATION AND TRAINING DETAILS

    st.markdown("### 📍 Location & Training Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        city = st.selectbox(
            "City",
            [missing_option] + [
                f"city_{i}" for i in range(1, 124)
            ]
        )

    with col2:
        city_development_index = st.number_input(
            "City Development Index",
            min_value=0.0,
            max_value=1.0,
            value=0.920,
            step=0.001,
            format="%.3f"
        )

    with col3:
        training_hours = st.number_input(
            "Training Hours",
            min_value=0,
            max_value=500,
            value=50,
            step=1
        )

    st.divider()

    predict_button = st.form_submit_button(
        "🔍 Predict Job Change"
    )

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if predict_button:

    def clean_value(value):
        return np.nan if value == missing_option else value

    # Convert numerical fields

    if experience == missing_option:
        experience_value = np.nan
    elif experience == ">20":
        experience_value = ">20"
    else:
        experience_value = experience

    if last_new_job == missing_option:
        last_job_value = np.nan
    else:
        last_job_value = last_new_job

    candidate_data = pd.DataFrame([{
        "city": clean_value(city),
        "city_development_index": city_development_index,
        "gender": clean_value(gender),
        "relevent_experience": clean_value(relevent_experience),
        "enrolled_university": clean_value(enrolled_university),
        "education_level": clean_value(education_level),
        "major_discipline": clean_value(major_discipline),
        "experience": experience_value,
        "company_size": clean_value(company_size),
        "company_type": clean_value(company_type),
        "last_new_job": last_job_value,
        "training_hours": training_hours
    }])

    try:
        prediction = int(model.predict(candidate_data)[0])

        probability = float(
            model.predict_proba(candidate_data)[0][1]
        )

        st.divider()

        st.markdown(
            '<div class="section-heading">📈 Prediction Results</div>',
            unsafe_allow_html=True
        )

        col1, col2 = st.columns(2)

        with col1:
            if prediction == 1:
                st.success("Potential Job Seeker")
                st.markdown(
                    "### The candidate is predicted to be looking "
                    "for a job change."
                )
            else:
                st.info("Not Predicted to Seek a Job Change")
                st.markdown(
                    "### The candidate is predicted to be "
                    "less likely to seek a job change."
                )

        with col2:
            st.metric(
                "Job Change Probability",
                f"{probability:.2%}"
            )

            st.progress(probability)

            st.caption(
                "Estimated probability of belonging to class 1."
            )

        st.caption(
            "Predictions are model estimates, not confirmed "
            "future employment decisions."
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    "<center>Built with ❤️ using Python and Streamlit | "
    "Employee Job Change Prediction Project</center>",
    unsafe_allow_html=True
)

