# Contributing

Contributions that improve reproducibility, evaluation quality, documentation or usability are welcome.

## Guidelines

1. Keep the project educational and transparent about its limitations.
2. Do not describe the classifier as a fact-checking authority.
3. Keep train/test separation intact: fit text vectorizers on training data only.
4. Add or update tests when changing preprocessing or inference behavior.
5. Do not commit raw datasets, secrets, personal data or untrusted Pickle files.
6. Document dataset versions, preprocessing changes and evaluation splits.

## Local checks

~~~bash
pip install -r requirements.txt
python -m nltk.downloader stopwords
pytest -q
python -m compileall -q app.py src tests
~~~
