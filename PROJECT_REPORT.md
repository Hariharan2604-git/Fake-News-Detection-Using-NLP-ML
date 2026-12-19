# Project Report: Fake News Detection Using NLP and Machine Learning

## Abstract
This project develops an educational binary text-classification system that predicts whether a news article resembles the Real or Fake examples in a labelled dataset. It uses Natural Language Processing (NLP) to normalize text and represent it numerically, then compares five supervised machine-learning classifiers.

## Problem statement
The volume of online news makes it difficult to manually assess every article. This project investigates whether textual patterns in a labelled dataset can be learned to classify articles into two dataset labels: Real and Fake.

## Objectives
1. Load and explore the Kaggle Fake and Real News Dataset.
2. Visualize class balance, article lengths, frequent words and subject categories.
3. Clean text using lowercasing, URL/HTML/punctuation removal, tokenization, stopword removal and stemming.
4. Extract numerical features using CountVectorizer and TF-IDF.
5. Train and compare Logistic Regression, Multinomial Naive Bayes, Decision Tree, Random Forest and Linear SVM.
6. Evaluate models using accuracy, precision, recall, F1-score, classification reports and confusion matrices.
7. Predict a label for user-entered news text and save the fitted model/vectorizer with Pickle.

## Dataset
Source: [Kaggle Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset). The files are `Fake.csv` and `True.csv`. The original combined dataset loaded in the Colab session contained 44,898 rows: 23,481 Fake and 21,417 Real. Duplicate title/text combinations were examined; no conflicting label groups were found. Removing duplicate article content resulted in 39,105 rows. Five empty processed rows were then excluded before the 80/20 split, giving 39,100 modelling samples (31,280 train and 7,820 test).

## Methodology
1. Import Python data-science, visualization, NLP and scikit-learn libraries.
2. Load both CSV files and assign labels from their source files.
3. Inspect columns, data types, descriptive statistics, missing values and duplicate records.
4. Combine headline and article body where available.
5. Lowercase, remove URLs/HTML/punctuation/digits, tokenize, remove English stopwords and apply Porter stemming.
6. Use stratified train/test splitting with an 80/20 ratio.
7. Demonstrate CountVectorizer and TF-IDF. Fit the predictive TF-IDF vocabulary/IDF on training data only, then transform test data.
8. Train and compare five classifiers.
9. Evaluate using accuracy, Fake-class precision/recall/F1, classification reports and confusion matrices.
10. Export the selected estimator and fitted vectorizer using Pickle.

## Algorithms
- **Logistic Regression:** linear classifier suitable for sparse text features.
- **Multinomial Naive Bayes:** probabilistic baseline commonly used for text classification.
- **Decision Tree:** learns rule-based splits on feature values.
- **Random Forest:** combines multiple decision trees.
- **Linear SVM:** learns a separating hyperplane and is effective for high-dimensional sparse text features.

## Recorded results from the Colab run
The test set contained 7,820 articles. The confusion matrices and comparison table recorded the following metrics (precision, recall and F1 are for the Fake class):

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 99.17% | 99.44% | 98.74% | 99.09% |
| Naive Bayes | 95.86% | 95.35% | 95.62% | 95.48% |
| Decision Tree | 99.60% | 99.55% | 99.58% | 99.57% |
| Random Forest | 99.23% | 99.58% | 98.74% | 99.16% |
| Linear SVM | 99.7698% | 99.8043% | 99.6928% | 99.7485% |

The selected model was Linear SVM based on the highest Fake-class F1-score in this run. The SVM confusion matrix was:

| Actual / Predicted | Fake | Real |
|---|---:|---:|
| Fake | 3,570 | 11 |
| Real | 7 | 4,232 |

One held-out article was also checked: its known label was Fake and the model predicted Fake. A manually entered neutral-sounding sample about renewable-energy research was classified as Fake; this illustrates that predictions can be wrong and must not be interpreted as factual verification.

## Conclusion
NLP converts unstructured news text into a numerical representation that machine-learning algorithms can use. Preprocessing reduces some textual variation, while TF-IDF represents terms according to their importance in the training corpus. Comparing several classifiers provides a more informative baseline than relying on one algorithm. In the recorded experiment, Linear SVM achieved the highest test F1-score.

## Limitations
- The model learns correlations in one historical dataset; it may learn publisher, formatting, date or topic clues rather than factual truth.
- A random split can overestimate performance when near-duplicate or source-related patterns occur across train and test sets.
- Dataset labels may be noisy or biased, and news language changes over time.
- Satire, opinion, partial truths, manipulated media and misleading headlines are difficult to assess from text alone.
- The reported 99.77% accuracy is not a claim of 99.77% real-world fake-news detection accuracy.
- The output is a model classification, not independent fact-checking.

## Optional interactive interface
The repository also includes a Streamlit demonstration interface in app.py. It loads the locally generated model/vectorizer bundle, applies the shared preprocessing module and displays the classifier's Fake or Real output. The app is an optional presentation layer; it requires the model bundle generated by the notebook and is not a separate fact-checking system. Setup instructions are provided in DEPLOYMENT.md.

## Future scope
- Evaluate with a newer, independent dataset and time-based split.
- Audit near-duplicates and publisher/source leakage.
- Add calibrated confidence, model explanations and human review.
- Extend to multilingual articles and claim-level evidence verification.
- Integrate trusted fact-checking sources without treating any single source as infallible.

## References
1. Kaggle, [Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset).
2. [scikit-learn documentation](https://scikit-learn.org/stable/).
3. [NLTK documentation](https://www.nltk.org/).
