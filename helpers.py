
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score, roc_curve, auc)
from sklearn.preprocessing import label_binarize

def smart_detect_columns(df):
    '''Detect plausible 'job role' and 'satisfaction' columns. Return names or None.'''
    cols = [c.lower() for c in df.columns]
    job_candidates = [c for c in df.columns if any(k in c.lower() for k in ['job','role','designation','position','title'])]
    sat_candidates = [c for c in df.columns if any(k in c.lower() for k in ['satisf','sat','happiness','score','rating'])]
    job_col = job_candidates[0] if job_candidates else None
    sat_col = sat_candidates[0] if sat_candidates else None
    return job_col, sat_col

def preprocess_for_modeling(df, target_col):
    '''Handle nulls, encode categoricals. Return X, y, encoders, feature_names.'''
    df = df.copy()
    df = df.dropna(subset=[target_col])
    id_cols = [c for c in df.columns if 'id' in c.lower() or 'policy_no' == c.lower() or 'policyno'==c.lower()]
    df = df.drop(columns=[c for c in id_cols if c in df.columns], errors='ignore')
    y_raw = df[target_col].astype(str)
    X = df.drop(columns=[target_col])
    num_cols = X.select_dtypes(include=['number']).columns.tolist()
    cat_cols = X.select_dtypes(include=['object','category']).columns.tolist()
    if num_cols:
        imp_num = SimpleImputer(strategy='median')
        X[num_cols] = imp_num.fit_transform(X[num_cols])
    for c in cat_cols:
        X[c] = X[c].fillna(X[c].mode().iloc[0] if not X[c].mode().empty else "missing")
    X = pd.get_dummies(X, drop_first=True)
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    return X, y, le

def train_models(X_train, y_train):
    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, random_state=42)
    }
    for m in models.values():
        m.fit(X_train, y_train)
    return models

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    metrics = {}
    metrics['confusion_matrix'] = confusion_matrix(y_test, y_pred)
    metrics['accuracy'] = accuracy_score(y_test, y_pred)
    if len(np.unique(y_test)) == 2:
        metrics['precision'] = precision_score(y_test, y_pred)
        metrics['recall'] = recall_score(y_test, y_pred)
        metrics['f1'] = f1_score(y_test, y_pred)
        try:
            prob = model.predict_proba(X_test)[:,1]
            metrics['auc'] = roc_auc_score(y_test, prob)
            fpr, tpr, _ = roc_curve(y_test, prob)
            metrics['roc_curve'] = (fpr, tpr)
        except Exception:
            metrics['auc'] = np.nan
            metrics['roc_curve'] = None
    else:
        metrics['precision'] = precision_score(y_test, y_pred, average='macro', zero_division=0)
        metrics['recall'] = recall_score(y_test, y_pred, average='macro', zero_division=0)
        metrics['f1'] = f1_score(y_test, y_pred, average='macro', zero_division=0)
        try:
            prob = model.predict_proba(X_test)
            y_test_b = label_binarize(y_test, classes=range(prob.shape[1]))
            metrics['auc'] = roc_auc_score(y_test_b, prob, average='macro', multi_class='ovr')
            fpr, tpr, _ = roc_curve(y_test_b.ravel(), prob.ravel())
            metrics['roc_curve'] = (fpr, tpr)
        except Exception:
            metrics['auc'] = np.nan
            metrics['roc_curve'] = None
    if hasattr(model, "feature_importances_"):
        metrics['feature_importances'] = model.feature_importances_
    else:
        metrics['feature_importances'] = None
    return metrics

def cross_val_scores(model, X, y, cv=5):
    cvf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=cvf, scoring='accuracy')
    return scores.mean(), scores.std()
