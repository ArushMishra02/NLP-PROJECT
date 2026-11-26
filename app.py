import streamlit as st
import pickle
from preprocess import clean_text, lemmatize_text

st.sidebar.title("About")
st.sidebar.write("This app uses a Logistic Regression model\n"
                "trained on 200,000 tweets from the Sentiment140 dataset (2009 tweets)"
                )

st.sidebar.markdown("---")
st.sidebar.write("**Author:** Satva Patel")
st.sidebar.write("**Version:** 1.0")

with open('vectorizer.pkl', 'rb') as vf:
    vectorizer = pickle.load(vf)
with open('sentiment_model.pkl', 'rb') as mf:
    model = pickle.load(mf)


st.title("Social Media Sentiment Analyzer")
st.write("Enter any text below to see its sentiment (Positive or Negative)")

user_input = st.text_area("Your text here:", height=200)


if st.button("Analyze Sentiment"):
    if not user_input or not user_input.strip():
        st.warning("Please enter text before analyzing")
    else:
        try:
            cleaned = clean_text(user_input)
            lemm = lemmatize_text(cleaned)

            features = vectorizer.transform([lemm])
            prediction = model.predict_proba(features)[0]
            pred = prediction.argmax()
            if pred == 1:
                st.success("Positive")
            else:
                st.error("Negative")

            st.subheader("Prediction Confidence")
            st.bar_chart({
                "Negative": prediction[0].round(4)*100,
                "Positive": prediction[1].round(4)*100

            })
            with st.expander("Show preprocessing steps"):
                st.markdown("**Cleaned Text:**")
                st.write(cleaned)
                st.markdown("**Lemmatized Text:**")
                st.write(lemm)
        except Exception as e:
            st.error(f"Oops, something went wrong: {e}")