"""Run from the project folder:  streamlit run GUI/app.py"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score

sys.path.append(str(Path(__file__).resolve().parent.parent / 'Prediction'))
from predict import predict

HIGH_LIMIT = 108.5   # the median used for High / Low in the notebook

def clean(df):
    """Same idea as the notebook cleaning, in a shorter form."""
    steps = []
    n = len(df)
    df = df.drop_duplicates()
    steps.append(f'Removed {n - len(df)} duplicate rows')
    df = df.drop(columns=['Transaction ID', 'Customer ID', 'Item', 'Store Note'], errors='ignore')
    steps.append('Dropped ID / Item / note columns if present')
    for col in ['Category', 'Payment Method', 'Location']:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.lower().str.replace('-', ' ')
    steps.append('Made text labels consistent (lower case, no extra spaces)')
    for col in ['Price Per Unit', 'Quantity', 'Total Spent']:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(' USD', ''), errors='coerce')
    df.loc[~df['Quantity'].between(1, 10), 'Quantity'] = np.nan
    df.loc[~df['Price Per Unit'].between(5, 41), 'Price Per Unit'] = np.nan
    steps.append('Converted text to numbers and removed impossible values')
    df['Price Per Unit'] = df['Price Per Unit'].fillna(df['Total Spent'] / df['Quantity'])
    df['Quantity'] = df['Quantity'].fillna(df['Total Spent'] / df['Price Per Unit'])
    df['Total Spent'] = df['Total Spent'].fillna(df['Price Per Unit'] * df['Quantity'])
    n = len(df)
    df = df.dropna(subset=['Price Per Unit', 'Quantity', 'Total Spent'])
    steps.append(f'Recomputed missing numbers (Total = Price x Quantity); dropped {n - len(df)} rows that could not be fixed')
    if 'Discount Applied' in df.columns:
        df['Discount Applied'] = df['Discount Applied'].map({True: 'Yes', False: 'No', 'True': 'Yes', 'False': 'No'}).fillna('Unknown')
    return df.reset_index(drop=True), steps

st.title('Retail Sales Analyzer')
file = st.file_uploader('Choose a sales CSV file', type=None)

if file is None:
    st.info('Please upload a CSV file to start.')
    st.stop()
if not file.name.lower().endswith('.csv'):
    st.error('Wrong format: please upload a .csv file.')
    st.stop()
try:
    raw = pd.read_csv(file)
except pd.errors.EmptyDataError:
    st.error('The file is empty.')
    st.stop()
except (pd.errors.ParserError, UnicodeDecodeError):
    st.error('The file could not be read as a CSV.')
    st.stop()

needed = ['Price Per Unit', 'Quantity', 'Total Spent']
missing = [c for c in needed if c not in raw.columns]
if raw.empty or missing:
    st.error('The file has no rows.' if raw.empty else 'Missing columns: ' + ', '.join(missing))
    st.stop()

st.subheader('Data preview')
st.dataframe(raw.head(20))

data, steps = clean(raw)
if len(data) < 10:
    st.error('Fewer than 10 usable rows after cleaning.')
    st.stop()
st.subheader('Cleaning steps')
for s in steps:
    st.write('- ' + s)
st.write(f'Rows: {len(raw)} before, {len(data)} after.')

st.subheader('Descriptive statistics')
st.dataframe(data[needed].describe().round(2))

st.subheader('Charts')
st.write('Number of sales by total spent')
bins = pd.cut(data['Total Spent'], range(0, 451, 50)).value_counts(sort=False)
st.bar_chart(pd.DataFrame({'Sales': bins.values}, index=[str(i.right) for i in bins.index]), x_label='Total spent (upper limit)', y_label='Sales')
if 'Category' in data.columns:
    st.write('Revenue by category')
    st.bar_chart(data.groupby('Category')['Total Spent'].sum(), x_label='Category', y_label='Revenue')

st.subheader('Model results')
try:
    out = predict(data)
except (OSError, ValueError) as e:
    st.error('Could not run the models: ' + str(e))
    st.stop()
actual_class = (data['Total Spent'] >= HIGH_LIMIT).astype(int)
rows = []
for name in ['Linear Regression', 'Decision Tree']:
    rows.append({'Model': name, 'MAE': round(mean_absolute_error(data['Total Spent'], out[name + ': total']), 2),
                 'R2': round(r2_score(data['Total Spent'], out[name + ': total']), 3)})
st.write('Regression (predict the total)')
st.dataframe(pd.DataFrame(rows))
rows = []
for name in ['Logistic Regression', 'Decision Tree']:
    predicted = (out[name + ': class'] == 'High sale').astype(int)
    rows.append({'Model': name, 'Accuracy': round(accuracy_score(actual_class, predicted), 3)})
st.write('Classification (High / Low sale)')
st.dataframe(pd.DataFrame(rows))
st.write('First predictions')
st.dataframe(out.head(30))
st.caption('These scores are on the uploaded file, which may include rows used in training.')
