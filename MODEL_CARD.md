# Model Card — Fake/Real News Text Classifier

## Summary

This project is an educational binary text classifier that predicts whether an article's wording resembles the **Fake** or **Real** class in the Kaggle Fake and Real News Dataset. The notebook compares five algorithms and selects the model with the highest Fake-class F1-score on the notebook's held-out test split.

## Intended use

- Learning and demonstrating an end-to-end NLP classification workflow.
- Exploring text preprocessing, CountVectorizer, TF-IDF and supervised classifiers.
- Non-critical experimentation on English-language news text.

## Out-of-scope use

- Treating predictions as factual verdicts.
- Moderation, censorship, employment, legal, financial or other high-impact decisions.
- Accusing a journalist, publisher or individual of deliberately spreading misinformation.
- Replacing human review or independent fact-checking.

## Training data

- Source: [Kaggle Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset).
- Files: Fake.csv and True.csv.
- Original loaded size in the recorded run: 44,898 rows.
- After repeated title/body text removal: 39,105 rows.
- After excluding five empty processed records: 39,100 rows.
- Split: 31,280 training rows and 7,820 test rows (80:20, stratified).

## Input and output

- **Input:** English news headline and article body.
- **Output:** Fake or Real.
- The label is a prediction from learned dataset patterns, not a verified statement about the truth of the article.

## Preprocessing and features

The experiment lowercases text, removes URLs and HTML, removes punctuation/digits, tokenizes, removes NLTK English stopwords and applies Porter stemming. CountVectorizer is explored; TF-IDF with unigrams and bigrams is used for model comparison. The vectorizer is fitted on training data only and then applied to the test set.

## Algorithms evaluated

Logistic Regression, Multinomial Naive Bayes, Decision Tree, Random Forest and Linear Support Vector Machine (LinearSVC).

## Recorded evaluation

The Colab run selected Linear SVM. Reported test metrics for the Fake class:

| Metric | Recorded value |
|---|---:|
| Accuracy | 99.7698% |
| Precision | 99.8043% |
| Recall | 99.6928% |
| F1-score | 99.7485% |

SVM confusion matrix (actual labels in rows, predicted labels in columns; label order Fake, Real):

| Actual / Predicted | Fake | Real |
|---|---:|---:|
| Fake | 3,570 | 11 |
| Real | 7 | 4,232 |

These results are from one random split of one dataset. They are not a validated estimate of performance on current real-world news.

## Known limitations and risks

- Dataset-specific source, publisher, topic, writing-style or date patterns may be predictive shortcuts.
- Near-duplicate content or source overlap can make a random split optimistic.
- Labels may contain errors or reflect the dataset collection process.
- Performance on new publishers, recent stories, other languages, satire, opinion and manipulated media is unknown.
- A model can misclassify both true and false stories. The app displays no confidence score because the selected LinearSVC model is not calibrated.
- The saved model uses Python Pickle. Pickle files must only be loaded from trusted sources and compatible library versions.

## Recommendations

Use independent, newer and time-based evaluation; audit near-duplicates and publisher overlap; add human review; and compare predictions with multiple credible, independent sources. Never present this model as an automated fact-checking authority.
