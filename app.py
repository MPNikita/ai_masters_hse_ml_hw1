# LLM Codex Max 5.1 "Refactor code and build nice looking streamlit app"
import io
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from matplotlib import pyplot as plt
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

BUNDLE_PATH = Path(__file__).resolve().parent / "model_final_bundle.pickle"
TRAIN_URL = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"


def extract_first_number(text):
    value = str(text).replace(",", ".")
    nums = re.findall(r"[0-9.]+", value)
    return float(nums[0]) if nums else np.nan


def parse_torque(text):
    value = str(text).replace(",", "")
    nums = re.findall(r"[0-9.]+", value)
    torque = float(nums[0]) if nums else np.nan
    rpm_match = re.search(r"@\s*([0-9.]+)", value) or re.search(r"([0-9.]+)\s*rpm", value)
    rpm = float(rpm_match.group(1)) if rpm_match else np.nan
    return torque, rpm


def simplify_name(text):
    parts = str(text).split()
    return " ".join(parts[:2]) if parts else "unknown"


class LogTargetRidge(BaseEstimator, RegressorMixin):
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.scaler_ = None
        self.model_ = None

    def fit(self, X, y):
        self.scaler_ = StandardScaler()
        scaled = self.scaler_.fit_transform(X)
        self.model_ = Ridge(alpha=self.alpha, random_state=42)
        self.model_.fit(scaled, np.log1p(y))
        return self

    def predict(self, X):
        scaled = self.scaler_.transform(X)
        preds = self.model_.predict(scaled)
        return np.expm1(preds)


LogTargetRidge.__module__ = "__main__"


class CarPriceService:
    def __init__(self, bundle_path: Path):
        with open(bundle_path, "rb") as file:
            self.bundle = pickle.load(file)
        self.model = self.bundle["model"]
        self.columns_with_na = self.bundle["columns_with_na"]
        self.medians = pd.Series(self.bundle["median_values"])
        self.ratio_cols = self.bundle["ratio_cols"]
        self.ratio_fill = pd.Series(self.bundle["ratio_fill_values"])
        self.numeric_features = self.bundle["numeric_features"]
        self.categorical_features = self.bundle["categorical_features"]
        self.reference_year = self.bundle["reference_year"]
        self.ohe_columns = self.bundle["ohe_columns"]
        self.top_brands = set(self.bundle["top_brands"])
        self.input_columns = self.bundle["input_columns"]
        self.input_defaults = self.bundle["input_defaults"]
        self.value_columns = self.bundle["value_columns"]
        self.numeric_fallbacks = self.bundle["numeric_fallbacks"]

    def _to_float(self, value):
        if isinstance(value, (int, float, np.number)):
            return float(value)
        text = str(value)
        if text.strip() == "":
            return np.nan
        cleaned = text.replace(",", ".")
        nums = re.findall(r"[0-9.]+", cleaned)
        return float(nums[0]) if nums else np.nan

    def _prepare_inputs(self, frame: pd.DataFrame) -> pd.DataFrame:
        df = frame.copy()
        for column in self.input_columns:
            if column not in df.columns:
                df[column] = np.nan
        df = df[self.input_columns]
        for column in ["name", "fuel", "seller_type", "transmission", "owner"]:
            df[column] = df[column].fillna("unknown").astype(str)
        df["year"] = df["year"].apply(self._to_float).fillna(self.numeric_fallbacks["year"])
        df["km_driven"] = df["km_driven"].apply(self._to_float).fillna(self.numeric_fallbacks["km_driven"])
        df["seats"] = df["seats"].apply(self._to_float).fillna(self.medians["seats"])
        for column in self.value_columns:
            df[column] = df[column].apply(extract_first_number)
        torque_pairs = df["torque"].apply(parse_torque)
        df["torque"] = torque_pairs.apply(lambda pair: pair[0])
        df["max_torque_rpm"] = torque_pairs.apply(lambda pair: pair[1])
        for column in self.columns_with_na:
            df[column] = df[column].fillna(self.medians[column])
        df["km_driven"] = df["km_driven"].round().astype(int)
        df["year"] = df["year"].round().astype(int)
        df["engine"] = df["engine"].round().astype(int)
        df["seats"] = df["seats"].round().astype(int)
        return df

    def prepare_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        df = self._prepare_inputs(frame)
        df["name_simple"] = df["name"].apply(simplify_name)
        df["brand_token"] = df["name"].fillna("unknown").str.split().str[0]
        df["is_top_brand"] = df["brand_token"].isin(self.top_brands).astype(int)
        df["car_age"] = np.clip(self.reference_year - df["year"], 1, None)
        df["km_per_year"] = df["km_driven"] / df["car_age"]
        df["power_per_liter"] = df["max_power"] / df["engine"].replace(0, np.nan)
        df["torque_per_rpm"] = df["torque"] / df["max_torque_rpm"].replace(0, np.nan)
        for column in self.ratio_cols:
            df[column] = df[column].fillna(self.ratio_fill[column])
        base = df[self.numeric_features + self.categorical_features].copy()
        base = pd.get_dummies(base, columns=self.categorical_features, drop_first=True)
        base = base.reindex(columns=self.ohe_columns, fill_value=0)
        return base

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        features = self.prepare_frame(frame)
        return self.model.predict(features)

    def predict_one(self, row: dict) -> float:
        frame = pd.DataFrame([row])
        return float(self.predict(frame)[0])

    def weights(self) -> pd.DataFrame:
        coef = self.model.model_.coef_
        return pd.DataFrame({"feature": self.ohe_columns, "weight": coef})


@st.cache_resource
def get_service() -> CarPriceService:
    return CarPriceService(BUNDLE_PATH)


@st.cache_data
def load_train() -> pd.DataFrame:
    return pd.read_csv(TRAIN_URL)


def format_price(value: float) -> str:
    return f"{value:,.0f}".replace(",", " ")


def render_eda(df: pd.DataFrame):
    st.subheader("Простейший EDA")
    work = df.copy()
    work["max_power_num"] = work["max_power"].apply(extract_first_number)
    work["mileage_num"] = work["mileage"].apply(extract_first_number)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    sns.histplot(work["selling_price"], bins=40, color="#457b9d", ax=axes[0, 0])
    axes[0, 0].set_title("Целевая переменная")
    sns.scatterplot(data=work, x="year", y="selling_price", hue="fuel", ax=axes[0, 1], palette="Set2", legend=False)
    axes[0, 1].set_title("Год выпуска и цена")
    sns.boxplot(
        data=work,
        x="fuel",
        y="selling_price",
        hue="fuel",
        ax=axes[1, 0],
        palette="pastel",
    )
    if axes[1, 0].get_legend():
        axes[1, 0].get_legend().remove()
    axes[1, 0].set_title("Цена по топливу")
    axes[1, 0].tick_params(axis="x", rotation=15)
    sns.scatterplot(data=work, x="max_power_num", y="selling_price", hue="transmission", ax=axes[1, 1], palette="coolwarm", legend=False)
    axes[1, 1].set_title("Мощность и цена")
    plt.tight_layout()
    st.pyplot(fig)


def render_manual_form(service: CarPriceService, train_df: pd.DataFrame):
    st.subheader("Ручной ввод")
    st.caption(
        "В каждое поле вводи значение так же, как в исходном датасете: например, "
        "27.4 kmpl для расхода или 83.1 bhp для мощности. Подсказки ниже."
    )
    defaults = service.input_defaults

    def prepare_options(column: str) -> list[str]:
        values = train_df[column].dropna().astype(str)
        top = [val for val in values.value_counts().head(5).index.tolist() if val]
        unique = []
        for value in top:
            if value not in unique:
                unique.append(value)
        default_value = str(defaults.get(column, "") or "")
        if default_value and default_value not in unique:
            unique.append(default_value)
        unique.append("Свой вариант")
        return unique

    def select_with_custom(label: str, column: str, placeholder: str, help_text: str) -> str:
        options = prepare_options(column)
        if not options:
            return st.text_input(label, value=str(defaults.get(column, "") or ""), placeholder=placeholder, help=help_text)
        default_value = str(defaults.get(column, "") or "")
        default_index = options.index(default_value) if default_value in options else len(options) - 1
        choice = st.selectbox(label, options=options, index=default_index, help=help_text)
        if choice == "Свой вариант":
            manual_value = st.text_input(
                f"{label} (свой вариант)",
                value=default_value,
                placeholder=placeholder,
                help=help_text + " Впиши значение вручную.",
            )
            return manual_value.strip() or default_value
        return choice

    with st.form("manual_form"):
        name = st.text_input(
            "Название",
            value=str(defaults["name"]),
            placeholder="Maruti Swift VDI",
            help="Первые два слова названия модели",
        )
        year = st.number_input(
            "Год",
            min_value=1990,
            max_value=2035,
            value=int(defaults["year"]),
            help="Целое число, например 2015",
        )
        km_driven = st.number_input(
            "Пробег",
            min_value=0.0,
            value=float(defaults["km_driven"]),
            step=500.0,
            help="Укажи пробег в километрах",
        )
        fuel = select_with_custom(
            "Топливо",
            "fuel",
            "Diesel / Petrol / CNG",
            "Выбери один из вариантов топлива",
        )
        seller_type = select_with_custom(
            "Тип продавца",
            "seller_type",
            "Dealer / Individual",
            "Dealer, Individual или Trustmark Dealer",
        )
        transmission = select_with_custom(
            "Коробка",
            "transmission",
            "Manual / Automatic",
            "Manual или Automatic",
        )
        owner = select_with_custom(
            "Владельцы",
            "owner",
            "First Owner",
            "Например First Owner",
        )
        mileage = st.text_input(
            "Расход",
            value=str(defaults["mileage"]),
            placeholder="21.4 kmpl",
            help="Укажи число и единицы, как в исходном датасете",
        )
        engine = st.text_input(
            "Объем",
            value=str(defaults["engine"]),
            placeholder="1197 CC",
            help="Число + CC",
        )
        max_power = st.text_input(
            "Мощность",
            value=str(defaults["max_power"]),
            placeholder="83.1 bhp",
            help="Число + bhp",
        )
        torque = st.text_input(
            "Крутящий момент",
            value=str(defaults["torque"]),
            placeholder="113Nm@ 4000rpm",
            help="Число с единицами и rpm после @",
        )
        seats = st.number_input(
            "Сиденья",
            min_value=2,
            max_value=10,
            value=int(defaults["seats"]),
            help="От 2 до 10 мест",
        )
        submitted = st.form_submit_button("Сделать прогноз")
    if submitted:
        row = {
            "name": name,
            "year": year,
            "km_driven": km_driven,
            "fuel": fuel,
            "seller_type": seller_type,
            "transmission": transmission,
            "owner": owner,
            "mileage": mileage,
            "engine": engine,
            "max_power": max_power,
            "torque": torque,
            "seats": seats,
        }
        pred = service.predict_one(row)
        st.success(format_price(pred))


def render_csv_block(service: CarPriceService):
    st.subheader("CSV загрузка")
    template = ", ".join(service.input_columns)
    st.caption(f"Нужны столбцы: {template}")
    uploaded = st.file_uploader("Файл в CSV", type=["csv"])
    if uploaded is None:
        return
    try:
        frame = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Не смог прочитать файл: {exc}")
        return
    missing = [col for col in service.input_columns if col not in frame.columns]
    if missing:
        st.error(f"Нет колонок: {', '.join(missing)}")
        return
    work = frame[service.input_columns].copy()
    preds = service.predict(work)
    frame["predicted_price"] = preds
    st.dataframe(frame.head(25))
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False)
    st.download_button("Скачать прогнозы", buffer.getvalue(), "predictions.csv", "text/csv")


def render_weights(service: CarPriceService):
    st.subheader("Веса модели")
    weights = service.weights().sort_values("weight", ascending=False)
    st.dataframe(weights.head(15))
    st.dataframe(weights.tail(15))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].barh(weights.head(10)["feature"], weights.head(10)["weight"], color="#2a9d8f")
    axes[0].invert_yaxis()
    axes[0].set_title("Положительные")
    axes[1].barh(weights.tail(10)["feature"], weights.tail(10)["weight"], color="#e76f51")
    axes[1].invert_yaxis()
    axes[1].set_title("Отрицательные")
    plt.tight_layout()
    st.pyplot(fig)


def main():
    st.set_page_config(page_title="Car price", layout="wide")
    sns.set_theme(style="whitegrid")
    st.title("Сервис для оценки цены авто")
    service = get_service()
    train_df = load_train()
    render_eda(train_df)
    render_manual_form(service, train_df)
    render_csv_block(service)
    render_weights(service)


if __name__ == "__main__":
    main()
