"""
Defect Failure Predictor — 2025
================================
Trains a Random Forest model on the Defects2025 dataset to predict and prevent
high-defect (failure) events before they occur in production.

Usage:
    python defect_failure_predictor.py                  # Train + evaluate
    python defect_failure_predictor.py --predict         # Predict on new sample
    python defect_failure_predictor.py --report          # Full risk report

Requirements:
    pip install pandas scikit-learn openpyxl
"""

import pandas as pd
import numpy as np
import pickle
import json
import argparse
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, precision_recall_curve, average_precision_score
)
import warnings
warnings.filterwarnings('ignore')

DATA_PATH   = r"excel_sheet.xlsx"
MODEL_PATH  = "defect_model.pkl"
ENCODER_PATH= "defect_encoders.pkl"
REPORT_PATH = "defect_risk_report.csv"

FEATURES = ['StageName', 'SubWorkCenter', 'ReasonId', 'DefectType',
            'hour', 'weekday', 'month', 'ProductPartNo']
CAT_COLS  = ['StageName', 'SubWorkCenter', 'ReasonId', 'ProductPartNo']
TARGET    = 'high_defect'

HIGH_DEFECT_THRESHOLD = 1   # NoOfDefects > this = "high defect" (failure risk)


def load_and_engineer(path=DATA_PATH):
    df = pd.read_excel(path)
    df['Inspectiondate'] = pd.to_datetime(df['Inspectiondate'])
    df['hour']    = df['Inspectiondate'].dt.hour
    df['weekday'] = df['Inspectiondate'].dt.dayofweek
    df['month']   = df['Inspectiondate'].dt.month
    df[TARGET]    = (df['NoOfDefects'] > HIGH_DEFECT_THRESHOLD).astype(int)
    return df


def encode_features(df, le_dict=None, fit=True):
    df = df.copy()
    if fit:
        le_dict = {}
        for col in CAT_COLS:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            le_dict[col] = le
    else:
        for col in CAT_COLS:
            le = le_dict[col]
            known = set(le.classes_)
            df[col] = df[col].astype(str).apply(lambda x: x if x in known else '__unknown__')
            if '__unknown__' not in known:
                le.classes_ = np.append(le.classes_, '__unknown__')
            df[col] = le.transform(df[col])
    return df, le_dict


def train(df):
    df_model = df[FEATURES + [TARGET]].dropna()
    df_model, le_dict = encode_features(df_model)

    X = df_model[FEATURES]
    y = df_model[TARGET]

    print(f"Dataset: {len(df_model):,} rows | "
          f"Failure rate: {y.mean()*100:.1f}% ({y.sum():,} high-defect events)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=15,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred,
                                target_names=['Normal', 'High Defect']))
    print(f"ROC-AUC:  {roc_auc_score(y_test, y_proba):.4f}")
    print(f"Avg Precision: {average_precision_score(y_test, y_proba):.4f}")

    print("\n=== Feature Importances ===")
    fi = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
    for feat, imp in fi.items():
        print(f"  {feat:<22} {imp*100:.1f}%")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_roc = cross_val_score(model, X, y, cv=cv, scoring='roc_auc')
    print(f"\n5-Fold CV ROC-AUC: {cv_roc.mean():.4f} ± {cv_roc.std():.4f}")

    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    with open(ENCODER_PATH, 'wb') as f:
        pickle.dump(le_dict, f)
    print(f"\nModel saved → {MODEL_PATH}")
    print(f"Encoders saved → {ENCODER_PATH}")
    return model, le_dict


def predict(records: list[dict]):
    """
    Predict failure probability for new inspection records.
    records: list of dicts with keys matching FEATURES (minus derived time cols).
             Include 'Inspectiondate' (ISO string) or pre-set hour/weekday/month.
    Returns: DataFrame with failure probability and risk level.
    """
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    with open(ENCODER_PATH, 'rb') as f:
        le_dict = pickle.load(f)

    df = pd.DataFrame(records)
    if 'Inspectiondate' in df.columns:
        df['Inspectiondate'] = pd.to_datetime(df['Inspectiondate'])
        df['hour']    = df['Inspectiondate'].dt.hour
        df['weekday'] = df['Inspectiondate'].dt.dayofweek
        df['month']   = df['Inspectiondate'].dt.month

    df, _ = encode_features(df[FEATURES], le_dict=le_dict, fit=False)
    proba = model.predict_proba(df)[:, 1]
    df_out = pd.DataFrame(records)
    df_out['failure_probability'] = (proba * 100).round(1)
    df_out['risk_level'] = pd.cut(
        proba,
        bins=[0, 0.15, 0.40, 1.0],
        labels=['Low', 'Medium', 'High']
    )
    return df_out


def risk_report(df):
    """Generate a product + stage level risk summary CSV."""
    product_risk = df.groupby('ProductPartNo').agg(
        total_inspections=('NoOfDefects', 'count'),
        total_defects=('NoOfDefects', 'sum'),
        high_defect_incidents=(TARGET, 'sum'),
        failure_rate=(TARGET, 'mean'),
        avg_defects_per_inspection=('NoOfDefects', 'mean')
    ).query('total_inspections >= 30').sort_values('failure_rate', ascending=False)
    product_risk['failure_rate_pct'] = (product_risk['failure_rate'] * 100).round(2)
    product_risk['risk_tier'] = pd.cut(
        product_risk['failure_rate'],
        bins=[0, 0.05, 0.15, 1.0],
        labels=['Green', 'Amber', 'Red']
    )

    stage_risk = df.groupby('StageName').agg(
        total_inspections=('NoOfDefects', 'count'),
        total_defects=('NoOfDefects', 'sum'),
        high_defect_incidents=(TARGET, 'sum'),
        failure_rate=(TARGET, 'mean')
    ).sort_values('failure_rate', ascending=False)
    stage_risk['failure_rate_pct'] = (stage_risk['failure_rate'] * 100).round(2)

    reason_risk = df.groupby('ReasonId').agg(
        count=('NoOfDefects', 'count'),
        high_defect_rate=(TARGET, 'mean')
    ).query('count >= 30').sort_values('high_defect_rate', ascending=False)

    with pd.ExcelWriter(REPORT_PATH.replace('.csv', '.xlsx'), engine='openpyxl') as writer:
        product_risk.to_excel(writer, sheet_name='Product Risk')
        stage_risk.to_excel(writer, sheet_name='Stage Risk')
        reason_risk.to_excel(writer, sheet_name='Reason Risk')

    print(f"Risk report saved → {REPORT_PATH.replace('.csv', '.xlsx')}")
    print("\nTop 10 High-Risk Products:")
    print(product_risk[['total_inspections', 'total_defects',
                          'failure_rate_pct', 'risk_tier']].head(10).to_string())
    print("\nTop 10 High-Risk Stages:")
    print(stage_risk[['total_inspections', 'total_defects',
                        'failure_rate_pct']].head(10).to_string())


def main():
    parser = argparse.ArgumentParser(description="Defect Failure Predictor")
    parser.add_argument('--predict', action='store_true',
                        help='Run prediction on sample records')
    parser.add_argument('--report', action='store_true',
                        help='Generate risk report only (no retraining)')
    args = parser.parse_args()

    print("Loading data...")
    df = load_and_engineer(DATA_PATH)

    if args.report:
        risk_report(df)
        return

    model, le_dict = train(df)

    if args.predict:
        sample_records = [
            {
                'StageName': 'QA INSPECTION',
                'SubWorkCenter': 'QA INSPECTION',
                'ReasonId': 'P-SB',
                'DefectType': 4,
                'hour': 5,
                'weekday': 0,
                'month': 5,
                'ProductPartNo': '459801791013'
            },
            {
                'StageName': 'AOI',
                'SubWorkCenter': 'AOI-2',
                'ReasonId': 'TESTING DEFECT',
                'DefectType': 2,
                'hour': 10,
                'weekday': 2,
                'month': 9,
                'ProductPartNo': '8001131547'
            }
        ]
        results = predict(sample_records)
        print("\n=== Prediction Results ===")
        print(results[['ProductPartNo', 'StageName', 'ReasonId',
                        'failure_probability', 'risk_level']].to_string())

    risk_report(df)


if __name__ == '__main__':
    main()
