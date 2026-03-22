import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# ---------------- TRAIN MODEL (avoids sklearn version mismatch) ----------------
@st.cache_resource
def train_model():
    DROP_COLS = ['user_id', 'session_id', 'last_active_date',
                 'account_creation_date', 'favorite_artists']
    IQR_COLS  = ['months_inactive', 'inactive_3_months_flag',
                 'avg_listening_hours_per_week', 'playlists_created', 'avg_skips_per_day']

    df = pd.read_csv('spotify_user_behavior_realistic_50000_rows.csv')
    df = df.drop(columns=DROP_COLS, errors='ignore')

    for col in IQR_COLS:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        df[col] = np.clip(df[col], Q1 - 1.5*(Q3-Q1), Q3 + 1.5*(Q3-Q1))

    X = df.drop(columns=['subscription_status'])
    y = df['subscription_status']

    cat_cols = ['country','signup_date','subscription_type','ad_interaction',
                'ad_conversion_to_subscription','favorite_genre',
                'most_liked_feature','desired_future_feature','primary_device']
    num_cols = ['age','months_inactive','inactive_3_months_flag',
                'music_suggestion_rating_1_to_5','avg_listening_hours_per_week',
                'playlists_created','avg_skips_per_day']

    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

    enc    = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    scaler = StandardScaler()

    X_train_enc = np.hstack([
        enc.fit_transform(X_train[cat_cols]),
        scaler.fit_transform(X_train[num_cols])
    ])

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_enc, y_train)

    return model, enc, scaler, cat_cols, num_cols

model, enc, scaler, CAT_COLS, NUM_COLS = train_model()

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Spotify Subscription Predictor", layout="centered")

st.title("🎵 Spotify Subscription Predictor")
st.write("Enter user details to predict subscription status")

st.sidebar.header("User Input Features")

# ---------------- INPUTS ----------------
country     = st.sidebar.selectbox("Country", ['Australia','Brazil','Canada','France','Germany','India','Indonesia','Italy','Mexico','Spain','UK','USA'])
age         = st.sidebar.number_input("Age", 13, 75, 25)
signup_date = st.sidebar.text_input("Signup Date (YYYY-MM-DD)", "2022-01-15")
sub_type    = st.sidebar.selectbox("Subscription Type", ['Free','Premium Duo','Premium Family','Premium Individual','Student'])
months_inac = st.sidebar.number_input("Months Inactive", 0, 24, 2)
inac_flag   = st.sidebar.selectbox("Inactive 3+ Months?", [0, 1])
ad_inter    = st.sidebar.selectbox("Ad Interaction", ["No", "Yes"])
ad_conv     = st.sidebar.selectbox("Ad Conversion to Subscription", ["No", "Yes"])
music_rtg   = st.sidebar.slider("Music Suggestion Rating (1-5)", 1, 5, 3)
avg_hrs     = st.sidebar.number_input("Avg Listening Hours/Week", 0.0, 168.0, 12.0)
fav_genre   = st.sidebar.selectbox("Favorite Genre", ['Bollywood','Classical','Country','Electronic','Hip-Hop','Indie','Jazz','K-Pop','Latin','Pop','R&B','Rock'])
liked_feat  = st.sidebar.selectbox("Most Liked Feature", ['AI DJ','Daily Mix','Discover Weekly','Lyrics','Offline Mode','Playlists','Podcasts','Radio'])
future_feat = st.sidebar.selectbox("Desired Future Feature", ['Better AI Recommendations','Concert Alerts','HiFi Audio','Lyrics Translation','Mood-based Auto Playlists','Social Listening'])
device      = st.sidebar.selectbox("Primary Device", ['Car System','Desktop','Mobile','Smart Speaker','Tablet'])
playlists   = st.sidebar.number_input("Playlists Created", 0, 500, 5)
avg_skips   = st.sidebar.number_input("Avg Skips/Day", 0, 200, 8)

# ---------------- CREATE INPUT DATA ----------------
input_data = {
    'country': country,           'signup_date': signup_date,
    'subscription_type': sub_type,'ad_interaction': ad_inter,
    'ad_conversion_to_subscription': ad_conv,
    'favorite_genre': fav_genre,  'most_liked_feature': liked_feat,
    'desired_future_feature': future_feat, 'primary_device': device,
    'age': age,                   'months_inactive': months_inac,
    'inactive_3_months_flag': inac_flag,
    'music_suggestion_rating_1_to_5': music_rtg,
    'avg_listening_hours_per_week': avg_hrs,
    'playlists_created': playlists,'avg_skips_per_day': avg_skips,
}

input_df = pd.DataFrame([input_data])

# ---------------- DISPLAY INPUT ----------------
st.subheader("Entered Details")
st.write(input_df)

# ---------------- PREDICTION ----------------
if st.button("Predict Subscription Status"):

    X_input = np.hstack([
        enc.transform(input_df[CAT_COLS]),
        scaler.transform(input_df[NUM_COLS].astype(float))
    ])

    prediction = model.predict(X_input)
    prob       = model.predict_proba(X_input)
    classes    = model.classes_

    st.subheader("Prediction Result")

    if prediction[0] == "Active":
        st.success("✅ Active Subscriber - User is likely to keep their subscription")
    else:
        st.error("⚠️ Inactive / At Risk - User may cancel. Consider re-engagement")

    # ---------------- PROBABILITY ----------------
    st.subheader("Prediction Probability")

    active_prob   = prob[0][list(classes).index("Active")]
    inactive_prob = prob[0][list(classes).index("Inactive")]

    st.write(f"Active Probability:   {active_prob:.2f}")
    st.write(f"Inactive Probability: {inactive_prob:.2f}")

    st.progress(int(inactive_prob * 100))
    st.write(f"Churn Risk: {inactive_prob * 100:.2f}%")