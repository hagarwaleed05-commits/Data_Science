# Retail Sales: From Raw Data to Predictive Insights (ISD211)
Dataset: Retail Store Sales (Kaggle). Track A: regression (predict Total Spent) and binary classification (High / Low sale).

| Folder | Content |
|---|---|
| Dataset/ | original, modified (with added errors) and cleaned CSV |
| Notebook/project.ipynb | the full project |
| Models/ | 4 saved models + preprocessors |
| Prediction/predict.py | predictions without retraining |
| GUI/app.py | Streamlit interface |
| Screenshots/ | charts and model evaluation images |

## How to run
    pip install -r requirements.txt
    cd Notebook && jupyter notebook project.ipynb
    python Prediction/predict.py --price 29 --quantity 9 --category food
    streamlit run GUI/app.py

## Google Colab
    !git clone <repo-url>
    %cd <repo-name>/Notebook
Then set `DATA_URL` (raw link of `Dataset/original_dataset.csv`) and choose Run all.

## Links
- Colab notebook: ADD LINK
- GitHub repository: ADD LINK
