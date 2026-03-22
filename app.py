import streamlit as st
import pandas as pd
import numpy as np
import pickle

# load
model  = pickle.load(open('model_new.pkl',  'rb'))
enc    = pickle.load(open('enc_new.pkl',    'rb'))
scaler = pickle.load(open('scaler_new.pkl', 'rb'))

st.set_page_config(page_title="Spotify Predictor", layout="centered")
st.title("🎵 Spotify Subscription Predictor")

# inputs
country     = st.selectbox("Country", ['Australia','Brazil','Canada','France','Germany','India','Indonesia','Italy','Mexico','Spain','UK','USA'])
age         = st.number_input("Age", 13, 75, 25)
signup_date = st.text_input("Signup Date (YYYY-MM-DD)", "2022-01-15")
sub_type    = st.selectbox("Subscription Type", ['Free','Premium Duo','Premium Family','Premium Individual','Student'])
months_inac = st.number_input("Months Inactive", 0, 24, 2)
inac_flag   = st.selectbox("Inactive 3+ Months?", [0, 1])
ad_inter    = st.selectbox("Ad Interaction", ["No", "Yes"])
ad_conv     = st.selectbox("Ad Conversion to Subscription", ["No", "Yes"])
music_rtg   = st.slider("Music Suggestion Rating (1-5)", 1, 5, 3)
avg_hrs     = st.number_input("Avg Listening Hours/Week", 0.0, 168.0, 12.0)
fav_genre   = st.selectbox("Favorite Genre", ['Bollywood','Classical','Country','Electronic','Hip-Hop','Indie','Jazz','K-Pop','Latin','Pop','R&B','Rock'])
liked_feat  = st.selectbox("Most Liked Feature", ['AI DJ','Daily Mix','Discover Weekly','Lyrics','Offline Mode','Playlists','Podcasts','Radio'])
future_feat = st.selectbox("Desired Future Feature", ['Better AI Recommendations','Concert Alerts','HiFi Audio','Lyrics Translation','Mood-based Auto Playlists','Social Listening'])
device      = st.selectbox("Primary Device", ['Car System','Desktop','Mobile','Smart Speaker','Tablet'])
playlists   = st.number_input("Playlists Created", 0, 500, 5)
avg_skips   = st.number_input("Avg Skips/Day", 0, 200, 8)

# predict
if st.button("Predict"):

    CAT = ['country','signup_date','subscription_type','ad_interaction',
           'ad_conversion_to_subscription','favorite_genre',
           'most_liked_feature','desired_future_feature','primary_device']
    NUM = ['age','months_inactive','inactive_3_months_flag',
           'music_suggestion_rating_1_to_5','avg_listening_hours_per_week',
           'playlists_created','avg_skips_per_day']

    row = pd.DataFrame([{
        'country': country, 'signup_date': signup_date,
        'subscription_type': sub_type, 'ad_interaction': ad_inter,
        'ad_conversion_to_subscription': ad_conv, 'favorite_genre': fav_genre,
        'most_liked_feature': liked_feat, 'desired_future_feature': future_feat,
        'primary_device': device, 'age': age,
        'months_inactive': months_inac, 'inactive_3_months_flag': inac_flag,
        'music_suggestion_rating_1_to_5': music_rtg,
        'avg_listening_hours_per_week': avg_hrs,
        'playlists_created': playlists, 'avg_skips_per_day': avg_skips
    }])

    X = np.hstack([enc.transform(row[CAT]), scaler.transform(row[NUM].astype(float))])

    pred  = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    classes = model.classes_

    active_prob   = proba[list(classes).index("Active")]
    inactive_prob = proba[list(classes).index("Inactive")]

    st.subheader("Result")

    if pred == "Active":
        st.success(f"✅ Active Subscriber")
    else:
        st.error(f"⚠️ Inactive / At Risk")

    st.write(f"Active Probability:   {active_prob:.2f}")
    st.write(f"Inactive Probability: {inactive_prob:.2f}")
    st.progress(int(inactive_prob * 100))
    st.write(f"Churn Risk: {inactive_prob * 100:.2f}%")
