# System Architecture

The project contains an offline training/evaluation workflow and an optional local Streamlit inference interface.

~~~mermaid
flowchart TD
    A[Fake.csv and True.csv] --> B[Combine and label]
    B --> C[Explore and clean duplicates]
    C --> D[Headline + article body]
    D --> E[NLP preprocessing]
    E --> F[Stratified train/test split]
    F --> G[Fit TF-IDF on train only]
    G --> H[Train five classifiers]
    H --> I[Evaluate and compare]
    I --> J[Select best model by Fake-class F1]
    J --> K[Save model + vectorizer bundle]
    K --> L[Streamlit app loads bundle]
    M[User article text] --> N[Same NLP preprocessing]
    N --> O[Loaded TF-IDF vectorizer]
    O --> P[Selected classifier]
    P --> Q[Fake / Real model label]
~~~

## Training path

1. Load the Kaggle CSV files and assign labels from file origin.
2. Combine title and article body into one text field.
3. Explore class balance, missing values, duplicates and text patterns.
4. Remove repeated article content and preprocess text.
5. Split into train and test partitions with stratification.
6. Fit the TF-IDF vectorizer on training text only.
7. Train five classifiers on the same TF-IDF representation.
8. Compare metrics and inspect confusion matrices.
9. Serialize the selected classifier and fitted vectorizer together.

## Inference path

1. User pastes a news headline/article into the Streamlit text area.
2. The same text normalization is applied.
3. The saved TF-IDF vectorizer transforms the cleaned text.
4. The selected classifier returns a Fake or Real dataset label.
5. The interface explains that the output is not a fact-check.

The preprocessing implementation in src/preprocessing.py is aligned with the notebook's lowercase, URL/HTML removal, alphabetic filtering, English stopword removal and Porter stemming operations. After changing notebook preprocessing, update this module and run the tests.
