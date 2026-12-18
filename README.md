# Retail Sales: From Raw Data to Predictive Insights (ISD211)

Dataset: Retail Store Sales (Kaggle). Track A: regression (predict Total Spent) and binary classification (High / Low sale).

## Links
- Google Colab notebook (view access): [https://colab.research.google.com/drive/1qf-tTgAU5VV5EIxSh4FLLslV2tOFhzU8?usp=sharing](url)
- GitHub repository: [https://github.com/hagarwaleed05-commits/Data_Science](url)

## Project structure

| Folder | Content |
|---|---|
| Dataset/ | original, modified (with added errors) and cleaned CSV |
| Notebook/project.ipynb | the full project |
| Models/ | 4 saved models + preprocessors |
| Prediction/predict.py | predictions without retraining |
| GUI/app.py | Streamlit interface |
| Screenshots/ | charts, model evaluation and prediction images |

## How to run

### On Google Colab
Open the Colab link above and choose Runtime > Run all. The notebook loads the dataset from this GitHub repository.

### On your own computer
```
git clone https://github.com/hagarwaleed05-commits/Data_Science.git
cd Data_Science
pip install -r requirements.txt
cd Notebook
jupyter notebook project.ipynb
```

### Predictions with the saved models
```
python Prediction/predict.py --price 29 --quantity 9 --category food
```

### GUI
```
streamlit run GUI/app.py
```
