import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="World Happiness Predictor", page_icon="🌍", layout="centered"
)

# Custom CSS styling (does not alter Python prediction or feature logic)
st.markdown(
    """
    <style>
        .main .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
        }
        div.stButton > button:first-child {
            width: 100%;
            background-color: #1f6feb;
            color: #ffffff;
            font-weight: 600;
            border-radius: 8px;
            padding: 0.6rem 1rem;
            border: none;
        }
        div.stButton > button:first-child:hover {
            background-color: #1558c0;
            color: #ffffff;
        }
        div[data-testid="stAlert"] {
            border-radius: 8px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("World Happiness Score Predictor")
st.write(
    "Enter national indicators below to predict a country's happiness score using the trained Scikit-Learn pipeline."
)


# Load the serialized pipeline once and cache it
@st.cache_resource
def load_model():
  return joblib.load("happiness_model.joblib")


model_pipeline = load_model()

# Expected training feature order from Task 8
FEATURE_ORDER = [
    "social_support",
    "freedom",
    "corruption",
    "generosity",
    "gdp_per_cap",
    "life_exp",
    "gdp_per_life_year",
    "social_wellbeing_index",
]

st.subheader("Economic & Health Inputs")
gdp_per_cap = st.number_input(
    "GDP per Capita (gdp_per_cap)",
    min_value=0.0,
    value=10000.0,
    step=500.0,
)
life_exp = st.number_input(
    "Healthy Life Expectancy (life_exp)",
    min_value=1.0,
    max_value=120.0,
    value=65.0,
    step=0.5,
)

st.subheader("Rank Indicators (1 = Best, 143 = Worst)")
col1, col2 = st.columns(2)
with col1:
  social_support = st.number_input(
      "Social Support Rank (1–143)", min_value=1, max_value=143, value=50
  )
  freedom = st.number_input(
      "Freedom Rank (1–143)", min_value=1, max_value=143, value=50
  )
with col2:
  generosity = st.number_input(
      "Generosity Rank (1–143)", min_value=1, max_value=143, value=50
  )
  corruption = st.number_input(
      "Corruption Rank (1–143)", min_value=1, max_value=143, value=50
  )

if st.button("Predict Happiness Score"):
  # 1. Engineered feature: gdp_per_life_year
  gdp_per_life_year = gdp_per_cap / life_exp

  # 2. Engineered feature: social_wellbeing_index
  # Normalize ranks onto a 0.0 - 1.0 scale where higher values mean stronger well-being
  norm_social = (143 - social_support) / (143 - 1)
  norm_freedom = (143 - freedom) / (143 - 1)
  norm_generosity = (143 - generosity) / (143 - 1)
  social_wellbeing_index = (norm_social + norm_freedom + norm_generosity) / 3.0

  # Build a single-row DataFrame in the exact training column order
  input_df = pd.DataFrame(
      [{
          "social_support": social_support,
          "freedom": freedom,
          "corruption": corruption,
          "generosity": generosity,
          "gdp_per_cap": gdp_per_cap,
          "life_exp": life_exp,
          "gdp_per_life_year": gdp_per_life_year,
          "social_wellbeing_index": social_wellbeing_index,
      }]
  )[FEATURE_ORDER]

  prediction = model_pipeline.predict(input_df)[0]

  st.success(f"Predicted Happiness Score: **{prediction:.2f}**")

  with st.expander("See engineered features & model input"):
    st.write(f"**gdp_per_life_year:** {gdp_per_life_year:.2f}")
    st.write(f"**social_wellbeing_index:** {social_wellbeing_index:.4f}")
    st.dataframe(input_df)
