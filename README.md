# Social Media Sentiment Analyzer

## Overview
This project is a Python based Natural Language Processing (NLP) app that classifies social media posts as either positive or negative. It uses a part of machine learning called classification and logisitical regression. The data I used to train the model is the Sentiment140 dataset. The implementation is shown in an interactive web app using Streamlit, allowing users to input text and recieve predictions and other useful info.

## Setup
1. Clone this repo
2. `conda activate sentiment`
3. `pip install -r requirements.txt`
4. `streamlit run app.py`

## Features
- Text preprocess by cleaning, tokenizating, removing stop words, and lemmatizing it.
- TF-IDF vectorization to turn features into numbers
- Logistic regression model training on a massive dataset
- Interactive web interface 

## Usage
- Type text into the text box
- Click **Analyze Sentiment**
- View the prediction and confidence chart
- View the processing steps to see the clean and lemmatized text

## Inside the Project
- `preprocess.py`: holds both the text cleaning & lemmatization functions
- `vectorizer.pkl`: holds the TD-IDF version of the training set to build the logisitc regression model
- `sentiment_model.pkl`: holds the trained logistic regression model
- `app.py`: Streamlit UI application code
- `requirementsNLP.txt`: dependencies for the project to work

## Model Performance
- Base accuracy: ~72%
Tried using bi-grams but didnt help much
- Final model with fine tuning: ~79%

## Future Improvements
- Add other options other than just Positive or Negative
- Enhance the model to be able to detect sarcasm and trending/nuanced language

## Contributing
This model is open-sourced under the MIT Licence. Cotributions are welcome! Fork the repo and submit a pull request.


