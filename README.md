# Fake News Detection Using NLP and Machine Learning

An educational machine-learning project that classifies news article text as **Real** or **Fake** using Natural Language Processing (NLP), text vectorization, and five supervised classifiers.

> **Important:** This is a dataset-based text classifier, not a fact-checking service. A prediction is not proof that a story is true or false. Verify important claims with reliable, independent sources.

## Project highlights

- Dataset exploration and data-quality checks
- Text cleaning, tokenization, stopword removal, and Porter stemming
- Exploratory visualizations for class distribution, article length, frequent words, word-frequency comparison, and subject categories
- CountVectorizer and TF-IDF feature extraction
- Stratified train/test split
- Comparison of Logistic Regression, Multinomial Naive Bayes, Decision Tree, Random Forest, and Linear SVM
- Accuracy, precision, recall, F1-score, classification reports, and confusion matrices
- Interactive article prediction and Pickle model export

## Dataset

This project uses the [Kaggle Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset), containing `Fake.csv` and `True.csv`.

Download the dataset from Kaggle and provide both files when prompted by the notebook. Do not commit the raw CSVs unless you have checked the dataset's redistribution terms and file size.

## Repository files

- `Fake_News_Detection_NLP_ML.ipynb` — reproducible end-to-end notebook.
- `PROJECT_REPORT.md` — project report summary, methodology, results recorded during the Colab run, and limitations.
- `requirements.txt` — Python dependencies.

## Run the notebook

Recommended: Google Colab or Jupyter Notebook with Python 3.10+.

1. Clone or download this repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Open `Fake_News_Detection_NLP_ML.ipynb`.
4. Run cells from top to bottom and provide the Kaggle CSV files when requested. The notebook can also download the public Kaggle dataset using KaggleHub.
5. Review the metrics produced by your own run. Results can vary with dataset versions, preprocessing, and model settings.

## Results recorded in the author's Colab session

The reported best model was **Linear SVM**:

| Metric | Recorded result |
|---|---:|
| Accuracy | 99.7698% |
| Precision (Fake class) | 99.8043% |
| Recall (Fake class) | 99.6928% |
| F1-score (Fake class) | 99.7485% |
| Training time | 2.38 seconds |

These are results from one random train/test split of this dataset. They should not be interpreted as real-world misinformation-detection accuracy. Publisher/topic artifacts, duplicates, and dataset bias can inflate performance. Independent, newer, source-aware and time-based evaluation is needed.

## Model artifacts

The notebook exports the best fitted pipeline and optional separate classifier/vectorizer files as `.pkl` files. Generate these by running the notebook; serialized models are environment/version-sensitive. Only load Pickle files from trusted sources.

## Limitations and future work

- The model learns associations in the training dataset; it does not reason about evidence or verify claims.
- New topics, publishers, writing styles, satire, and multilingual content may be misclassified.
- Dataset labels may be noisy or biased.
- A random split may overestimate generalization if related articles or source patterns appear in both subsets.
- Future work: independent and time-based evaluation, near-duplicate auditing, publisher leakage analysis, calibrated confidence, explainability, multilingual support, and human fact-check review.

## License

No license has been added. Unless a license is chosen, others do not automatically receive permission to reuse this repository's code.
