# Wine Quality Analyzer

## Run it
1. Install Python (3.12 or newer), then unzip this folder and open a terminal inside it.
2. `pip install -r requirements.txt`
3. `python app.py`  (the first run may train the models for about a minute)
4. Open http://127.0.0.1:5000 in your browser. Press Ctrl+C to stop.

Retrain: `python -m ml.train`    Tests: `python -m pytest`

## Folders
- app.py: web server and API
- config.py: settings, input ranges
- ml/: data cleaning, training, explainable AI, age and price rules
- templates/, static/: web pages and graphs
- tests/: unit tests
- LLD_Wine_Quality_Analyzer.pdf: design document

## Viva notes
- Why MAE and F1? Most wines score 5 or 6, so accuracy alone flatters a model.
- How is data balanced? Random oversampling of training data only, inside each CV fold.
- Why remove duplicates? So the same wine is never in both train and test.
- How is a model chosen? Best 5-fold cross-validation result on training data.
- Explainable AI: permutation importance (whole model) and Shapley values (one wine).
- Age and price: simple rules, not ML, because the data has no such columns.
  Price = base x quality factor x (1 + 0.05 x age).

## Deploy on Render
- Build command: `pip install -r requirements.txt`
- Start command: `gunicorn app:app`
- Environment variable: `PYTHON_VERSION` = `3.13.5`
