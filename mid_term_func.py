import warnings
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Union
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, classification_report, roc_curve, auc
from scipy.stats import chi2_contingency
from sklearn.metrics import confusion_matrix

def dist_box(dataset, column, target='y'):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        plt.figure(figsize=(16,6))

        plt.subplot(1,2,1)
        sns.distplot(dataset[column], color = 'purple')
        pltname = 'Графік розподілу для ' + column
        plt.ticklabel_format(style='plain', axis='x')
        plt.title(pltname)
 
        # Боксплоти для target=0 и target=1
        plt.subplot(1,2,2)
        red_diamond = dict(markerfacecolor='r', marker='D')
        sns.boxplot(x=target, y=column, data=dataset, flierprops=red_diamond)
        pltname = f'Боксплот для {column} по {target}'
        plt.title(pltname)

        plt.tight_layout()
        plt.show()
        
def bi_cat_countplot(df, column, hue_column):
    unique_hue_values = df[hue_column].unique()
    fig, axes = plt.subplots(nrows=1, ncols=2)
    fig.set_size_inches(14,6)

    pltname = f'Нормалізований розподіл значень за категорією: {column}'
    proportions = df.groupby(hue_column)[column].value_counts(normalize=True)
    proportions = (proportions*100).round(2)
    ax = proportions.unstack(hue_column).sort_values(
        by=unique_hue_values[0], ascending=False
        ).plot.bar(ax=axes[0], title=pltname)

    # анотація значень в барплоті
    for container in ax.containers:
        ax.bar_label(container, fmt='{:,.1f}%')

    pltname = f'Кількість даних за категорією: {column}'
    counts = df.groupby(hue_column)[column].value_counts()
    ax = counts.unstack(hue_column).sort_values(
        by=unique_hue_values[0], ascending=False
        ).plot.bar(ax=axes[1], title=pltname)

    for container in ax.containers:
      ax.bar_label(container)


def uni_cat_target_compare(df, column):
    bi_cat_countplot(df, column, hue_column='y')

def bi_countplot_target(df0, df1, column, hue_column):
    group_name = f'Нормалізований розподіл значень за категорією: {column}'
    print(group_name.upper())

    pltname = 'Клієнти що підписали строковий депозит'
    unique_hue_values = df1[hue_column].unique()
    fig, axes = plt.subplots(nrows=1, ncols=2)
    fig.set_size_inches(14,4)

    proportions = df1.groupby(hue_column)[column].value_counts(normalize=True)
    proportions = (proportions*100).round(2)
    ax = proportions.unstack(hue_column).sort_values(
      by=unique_hue_values[0], ascending=False
      ).plot.bar(ax=axes[0], title=pltname)

    # анотація значень в барплоті
    for container in ax.containers:
      ax.bar_label(container, fmt='{:,.1f}%')

    pltname = 'Клієнти що НЕ підписали строковий депозит'
    unique_hue_values = df0[hue_column].unique()

    proportions = df0.groupby(hue_column)[column].value_counts (normalize=True)
    proportions = (proportions*100).round(2)
    ax = proportions.unstack(hue_column).sort_values(
    by=unique_hue_values[0], ascending=False
      ).plot.bar(ax=axes[1], title=pltname)

    for container in ax.containers:
      ax.bar_label(container, fmt='{:,.1f}%')

    plt.show()


    #------------
    group_name = f'Кількість значень за категорією {column}'
    print(group_name.upper())

    pltname = 'Клієнти що підписали строковий депозит'
    unique_hue_values = df1[hue_column].unique()
    fig, axes = plt.subplots(nrows=1, ncols=2)
    fig.set_size_inches(14,4)
    counts = df1.groupby(hue_column)[column].value_counts()
    ax = counts.unstack(hue_column).sort_values(
      by=unique_hue_values [0], ascending=False
      ).plot.bar(ax=axes [0], title=pltname )

    for container in ax.containers:
      ax.bar_label(container)

    pltname = 'Клієнти що НЕ підписали строковий депозит'
    unique_hue_values = df0[hue_column].unique()
    counts = df0.groupby(hue_column)[column].value_counts()
    ax = counts.unstack(hue_column).sort_values (
      by=unique_hue_values[0], ascending=False
      ).plot.bar(ax=axes[1], title=pltname)

    for container in ax. containers:
      ax.bar_label(container)

    plt.show()

    
def kde_no_outliers(df0, df1, Max_value0, Max_value1, column):
  plt.figure(figsize = (14,6))
  sns.kdeplot(df1[df1[column] <= Max_value1][column],label = 'Підписали депозит')
  sns.kdeplot(df0[df0[column] <= Max_value0][column],label = 'Не підписали депозит')
  plt.ticklabel_format(style='plain', axis='x')
  plt.xticks(rotation = 45)
  plt.legend()
  plt.show()

def chi2_for_categoricals(df, target_col, alpha=0.05):
    results = []
    for col in df.select_dtypes(include=["object", "category"]).columns:
        if col == target_col:
            continue
        table = pd.crosstab(df[col], df[target_col])
        chi2, p, dof, ex = chi2_contingency(table)
        results.append({
            "column": col,
            "p-value": p,
            "significant": p < alpha
        })
    return pd.DataFrame(results).sort_values("p-value")

##########################preprocess
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler,PolynomialFeatures, OrdinalEncoder,LabelEncoder
from typing import Dict
from typing import Tuple, List, Union

def remove_unnecessary_columns(df: pd.DataFrame, cols_for_drop: List[str]) -> pd.DataFrame:
    return df.drop(columns=cols_for_drop, errors='ignore')

def split_data(df: pd.DataFrame, target_col: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return train_test_split(df, test_size=0.2, random_state=42, stratify=df[target_col])

def encode_categorical_features(train_df: pd.DataFrame, val_df: pd.DataFrame, categorical_cols: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], OneHotEncoder]:
    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    encoder.fit(train_df[categorical_cols])

    encoded_cols = list(encoder.get_feature_names_out(categorical_cols))

    train_encoded = pd.DataFrame(encoder.transform(train_df[categorical_cols]), columns=encoded_cols, index=train_df.index).astype(int)
    val_encoded = pd.DataFrame(encoder.transform(val_df[categorical_cols]), columns=encoded_cols, index=val_df.index).astype(int)

    train_df = train_df.drop(columns=categorical_cols).join(train_encoded)
    val_df = val_df.drop(columns=categorical_cols).join(val_encoded)

    return train_df, val_df, encoded_cols, encoder


def create_new_features(df: pd.DataFrame, ) -> pd.DataFrame:
    df = df.copy()

    df['loan'] = df['loan'].map({'no': 0, 'yes': 1})
    df['contact'] = df['contact'].map({'telephone': 0, 'cellular': 1})

    # Флаг чи відомий вид занятості
    df['job_is_known'] = (df['job'] == 'unknown').astype(int)
    
    # Флаг чи відомий рівень освіти
    df['education_is_known'] = (df['education'] == 'unknown').astype(int)

    # Флаг чи відомо про наявність простроченого кредиту
    df['default_is_known'] = (df['default'] == 'unknown').astype(int)
    
    # Флаг чи вік < 30 та > 58 
    df['young_or_old'] = df['age'].apply(lambda x: 1 if x <= 30 or x >= 58 else 0)

    # Розбиваю age на біни
    bins = [0, 30, 40, 58, 100]  
    labels = ['<30', '30-39', '40-57', '58+']
    df['age_group'] = pd.cut(df['age'], bins=bins, labels=labels, right=False)

    # Логарифмування duration (використовую якщо не видаляю колонку)
    #df["duration"] = np.log1p(df["duration"])

    # Флаг чи це перший дзвінок в поточній кампанії
    df['first_campaign'] = (df['campaign'] == 1).astype(int)
    
    # Розбиваю campaign на біни
    bins = [0, 2, 4, 7, 12, 50]  
    labels = ['1', '2-3', '4-6', '7-11', '12+']
    df['campaign_bin'] = pd.cut(df['campaign'], bins=bins, labels=labels, right=False)

    # Флаг чи не було попередньої кампанії
    df['if_pdays'] = (df['pdays'] == 999).astype(int)
    
    # Розбиваю pdays на біни
    bins = [0, 8, 900, 1000]  
    labels = ['recent_contact', 'old_contact', 'never_contacted']
    df['pdays_bin'] = pd.cut(df['pdays'], bins=bins, labels=labels, right=False)
    
    # campaign_x_pdays 
    df['campaign_x_pdays'] = df['campaign'] * (df['pdays'].replace(999, 0))  
    
    # Замінюю 999 на -1
    df['pdays'] = df['pdays'].replace(999, -1)
 
    # Розбиваю previous на біни
    bins = [0, 1, 3, 100]  
    labels = ['0', '1-2', '3+']
    df['previous_bin'] = pd.cut(df['previous'], bins=bins, labels=labels, right=False)

    # Розбиваю emp.var.rate на біни
    bins = [-100, -2, -1, 0, 100]  
    labels = ['very low', 'low', 'medium', 'high']
    df['emp.var.rate_bin'] = pd.cut(df['emp.var.rate'], bins=bins, labels=labels, right=True)

    # Флаг cons.price.id чи доля підписавших вища
    df['cons.price.idx_flag'] = df['cons.price.idx'].apply(lambda x: 1 if x <= 92.85 or x >= 94 else 0)

    # Флаг cons.conf.idx чи доля підписавших вища
    df['cons.conf.idx_flag'] = df['cons.conf.idx'].apply(lambda x: 1 if x <= -48 or x >= -35 else 0)

    # Флаг чи euribor3m < 3
    df['euribor3m_less_3'] = (df['euribor3m'] <3).astype(int)

    # Індекс економічної стабільності
    df['stability_idx'] = df['emp.var.rate'] + df['cons.conf.idx']

    # Інфляція - при високому значенні економічна середа може бути менш стабільною
    df['inflation_proxy'] = (df['cons.price.idx'] / df['euribor3m'].replace(0, np.nan)).fillna(0)

    # Відношення зайнятості - мало працюючих чи висока ставка - економіка менш стабільна
    df['employment_ratio'] = df['nr.employed'] / df['euribor3m']

    # Розрахунок різниці між тримісячним Euribor і індексом довіри споживачів
    df['euribor_minus_conf'] = df['euribor3m'] - df['cons.conf.idx']
    
    # Різниця між індексом цін споживачів і індексом довіри споживачів
    df['price_minus_conf'] = df['cons.price.idx'] - df['cons.conf.idx']

    # Різниця між тримісячним Euribor і індексом цін споживачів
    df['euribor_minus_price'] = df['euribor3m'] - df['cons.price.idx']

    # Ефективність кампанії: кількість контактів у поточній кампанії на попередні контакти
    df['campaign_efficiency'] = df['campaign'] / (df['previous'] + 1)

    # Повертаю датафрейм з доданими фічами
    return df


def generate_polynomial_features(train_df: pd.DataFrame, val_df: pd.DataFrame, numeric_cols: List[str], degree: int = 4) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], PolynomialFeatures]:
    poly = PolynomialFeatures(degree=degree)
    poly.fit(train_df[numeric_cols])

    poly_cols = list(poly.get_feature_names_out(numeric_cols))

    train_poly_df = pd.DataFrame(poly.transform(train_df[numeric_cols]), columns=poly_cols, index=train_df.index)
    val_poly_df = pd.DataFrame(poly.transform(val_df[numeric_cols]), columns=poly_cols, index=val_df.index)

    train_df = train_df.drop(columns=numeric_cols).join(train_poly_df)
    val_df = val_df.drop(columns=numeric_cols).join(val_poly_df)

    return train_df, val_df, poly_cols, poly

def scale_numeric_features(train_df: pd.DataFrame, val_df: pd.DataFrame, numeric_cols: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    numeric_cols = [c for c in numeric_cols if not set(train_df[c].unique()).issubset({0, 1})]
    scaler = StandardScaler()
    scaler.fit(train_df[numeric_cols])

    train_df[numeric_cols] = scaler.transform(train_df[numeric_cols])
    val_df[numeric_cols] = scaler.transform(val_df[numeric_cols])

    return train_df, val_df, scaler


def evaluate_model_with_threshold(model, train_X, train_y, val_X, val_y, step=0.01):
    """
    Функція для максимізації f1-score
    
    model       : навчена модель з методом predict_proba
    train_X/Y   : навчальні дані
    val_X/Y     : валідаційні дані
    step        : шаг перебору порогів 
    """
    # Ймовірності позитивного класу
    val_probs = model.predict_proba(val_X)[:, 1]
    train_probs = model.predict_proba(train_X)[:, 1]
    
    # Трешхолди
    thresholds = np.arange(0, 1 + step, step)
    
    # Метрики для кожного трешхолду
    metrics_list = []
    for t in thresholds:
        y_pred_thresh = (val_probs >= t).astype(int)
        f1 = f1_score(val_y, y_pred_thresh,zero_division=0)
        precision = precision_score(val_y, y_pred_thresh,zero_division=0)
        recall = recall_score(val_y, y_pred_thresh,zero_division=0)
        roc_auc = roc_auc_score(val_y, y_pred_thresh)
        metrics_list.append([t, precision, recall, f1, roc_auc])
    
    metrics_df = pd.DataFrame(metrics_list, columns=['Threshold','Precision','Recall','F1-score','ROC AUC'])
    
    # Оптимальний поріг
    best_idx = metrics_df['F1-score'].idxmax()
    best_threshold = metrics_df.loc[best_idx, 'Threshold']
    
    # Передбачення з обраним порогом
    val_pred_opt = (val_probs >= best_threshold).astype(int)
    train_pred_opt = (train_probs >= best_threshold).astype(int)
    
    # Результати
    print(f"Оптимальний поріг для максимального F1: {best_threshold:.2f}")
    print(f"Максимальний F1 на валідації: {metrics_df.loc[best_idx, 'F1-score']:.4f}\n")
    
    print("Метрики на train при оптимальному трешхолді:\n")
    print(classification_report(train_y, train_pred_opt, digits=4))
    print(f"ROC AUC: {roc_auc_score(train_y, train_pred_opt):.4f}\n")

    print("Метрики на validation при оптимальному трешхолді:\n")
    print(classification_report(val_y, val_pred_opt, digits=4))
    print(f"ROC AUC: {roc_auc_score(val_y, val_pred_opt):.4f}\n")
    
    return best_threshold


def compute_auroc_and_build_roc(model, inputs, targets, name=''):
    """
    Будує ROC-криву та рахує AUROC.
    
    Parameters:
    - model: навчена модель з методом predict_proba
    - inputs: ознаки (X)
    - targets: таргет (y)
    - name: назва моделі 
    """
    y_pred_proba = model.predict_proba(inputs)[:, 1]

    fpr, tpr, thresholds = roc_curve(targets, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    print(f'AUCROC for {name}: {roc_auc:.3f}')

    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'Receiver Operating Characteristic (ROC) Curve for {name}')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.show()

def plot_confusion_matrix(y_true, y_pred, labels=["0", "1"], figsize=(12,5), cmap="Blues"):
    """
    Малює поряд звичайну та нормалізовану матриці помилок.

    Параметри:
    y_true : array-like, істинні мітки
    y_pred : array-like, передбачені мітки
    labels : list, підписи для класів
    figsize : tuple, розмір фігури
    cmap : str, кольорова схема
    """
    # Звичайна матриця
    cm = confusion_matrix(y_true, y_pred)
    # Нормалізована по рядках
    cm_norm = confusion_matrix(y_true, y_pred, normalize='true')

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Звичайна
    sns.heatmap(cm, annot=True, fmt="d", cmap=cmap,
                xticklabels=[f"Прогноз {l}" for l in labels],
                yticklabels=[f"Істина {l}" for l in labels], ax=axes[0])
    axes[0].set_title("Матриця помилок")
    axes[0].set_xlabel("Прогноз")
    axes[0].set_ylabel("Істина")

    # Нормалізована
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap=cmap,
                xticklabels=[f"Прогноз {l}" for l in labels],
                yticklabels=[f"Істина {l}" for l in labels], ax=axes[1])
    axes[1].set_title("Нормалізована матриця помилок")
    axes[1].set_xlabel("Прогноз")
    axes[1].set_ylabel("Істина")

    plt.tight_layout()
    plt.show()
    
####### Функції для порівняння моделей
def format_params(params_dict):
    lines = []
    for k, v in params_dict.items():
        if isinstance(v, float):
            v = round(v, 2)
        lines.append(f"{k}: {v}")
    return "<br>".join(lines)

def add_model_results(model_comparison, model_name, model, train_X, train_y, val_X, val_y, comment=''):
    train_pred = model.predict_proba(train_X)[:, 1]
    val_pred = model.predict_proba(val_X)[:, 1]
    
    train_auc = round(roc_auc_score(train_y, train_pred), 4)
    val_auc = round(roc_auc_score(val_y, val_pred), 4)
    
    if hasattr(model, 'get_params'):
        params_str = format_params(model.get_params())
    else:
        params_str = "N/A"
        
    new_row = pd.DataFrame([{
        'Model': model_name,
        'Hyperparameters': params_str,
        'Train AUC': train_auc,
        'Validation AUC': val_auc,
        'Comment': comment
    }])
    return pd.concat([model_comparison, new_row], ignore_index=True)

