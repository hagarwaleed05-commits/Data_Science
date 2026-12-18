"""Predict with the saved models (no training).
Examples:
    python predict.py --price 29 --quantity 9 --category food
    python predict.py --file new_sales.csv     (columns: Price Per Unit, Quantity, and optionally the others)
"""
import argparse
import sys
from pathlib import Path
import joblib
import pandas as pd

MODELS = Path(__file__).resolve().parent.parent / 'Models'
DEFAULTS = {'Category': 'food', 'Payment Method': 'cash', 'Location': 'online', 'Discount Applied': 'Unknown'}

def predict(data):
    data = data.copy()
    for col in ['Price Per Unit', 'Quantity']:
        if col not in data.columns:
            raise ValueError('Missing column: ' + col)
        data[col] = pd.to_numeric(data[col], errors='coerce')
    # fill the optional columns, and write labels the same way as in training
    for col, default in DEFAULTS.items():
        data[col] = data[col].fillna(default) if col in data.columns else default
        if col != 'Discount Applied':
            data[col] = data[col].astype(str).str.strip().str.lower()
    if data.empty or data[['Price Per Unit', 'Quantity']].isna().any().any():
        raise ValueError('Price and Quantity must be numbers.')

    prep = joblib.load(MODELS / 'preprocessors.joblib')
    X = prep.transform(data)
    out = data[['Price Per Unit', 'Quantity']].copy()
    out['Linear Regression: total'] = joblib.load(MODELS / 'problem1_lecture.joblib').predict(X).round(2)
    out['Decision Tree: total'] = joblib.load(MODELS / 'problem1_selfstudy.joblib').predict(X).round(2)
    label = {0: 'Low sale', 1: 'High sale'}
    out['Logistic Regression: class'] = [label[i] for i in joblib.load(MODELS / 'problem2_lecture.joblib').predict(X)]
    out['Decision Tree: class'] = [label[i] for i in joblib.load(MODELS / 'problem2_selfstudy.joblib').predict(X)]
    return out

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--file')
    parser.add_argument('--price', type=float)
    parser.add_argument('--quantity', type=float)
    parser.add_argument('--category', default='food')
    args = parser.parse_args()
    try:
        if args.file:
            new = pd.read_csv(args.file)
        else:
            price = args.price if args.price is not None else float(input('Price per unit (5-41): '))
            qty = args.quantity if args.quantity is not None else float(input('Quantity (1-10): '))
            new = pd.DataFrame([{'Price Per Unit': price, 'Quantity': qty, 'Category': args.category}])
        for _, row in predict(new).iterrows():
            print(row.to_string(), end='\n\n')
    except (OSError, ValueError, pd.errors.ParserError) as e:
        sys.exit('Error: ' + str(e))
