import streamlit as st
import pandas as pd
import pickle
import sklearn
import zipfile
import io
import os


# Загрузка модели
@st.cache_resource
def load_model():
    # Абсолютный путь к архиву относительно этого скрипта
    zip_path = os.path.join(os.path.dirname(__file__), 'rfc_classifier.zip')
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        model_files = [f for f in zip_ref.namelist() if f.endswith('.pkl')]
        model_file = model_files[0]
        with zip_ref.open(model_file) as f:
            model = pickle.load(f)
            return model


model = load_model()

st.title("🔮 Предсказание оттока клиентов")

# Drug & Drop загрузка файла
uploaded_file = st.file_uploader("Перетащите сюда файл Excel/csv с данными клиента",
                                 type=['xlsx', 'csv'])

df = None          # Исходные данные (для отображения)
df_features = None # Признаки для модели (8 колонок)

if uploaded_file:
    # Читаем файл
    if uploaded_file.name.endswith('.xlsx'):
        df = pd.read_excel(uploaded_file)
    elif uploaded_file.name.endswith('.csv'):
        df = pd.read_csv(uploaded_file)
    else:
        st.error("❌ Поддерживаются только файлы .xlsx и .csv")
        st.stop()

    st.write("Данные загружены!")
    st.dataframe(df)  # Показываем исходные данные

    # --- Подготовка признаков для модели ---
    # Модель обучена на 8 числовых признаках:
    #   ShopId, WorkerId, Price, NomenclatureId,
    #   PaymentTypeId, TransactionTypeId, Volume,
    #   Time (в часах)

    # Проверяем наличие обязательных колонок
    required_cols = ['ShopId', 'WorkerId', 'Price', 'NomenclatureId',
                     'PaymentTypeId', 'TransactionTypeId', 'Volume', 'Time']
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        st.error(f"❌ В файле отсутствуют обязательные колонки: {', '.join(missing)}")
        st.stop()

    # Извлекаем признаки
    df_features = pd.DataFrame()
    df_features['Последний(ая) АЗС перед оттоком'] = df['ShopId']
    df_features['Последний(ая) Оператор перед оттоком'] = df['WorkerId']
    df_features['Последний(ая) Цена перед оттоком'] = df['Price']
    df_features['Последний(ая) Нефтепродукт перед оттоком'] = df['NomenclatureId']
    df_features['Последний(ая) Вид оплаты перед оттоком'] = df['PaymentTypeId']
    df_features['Последний(ая) Тип транзакции перед оттоком'] = df['TransactionTypeId']
    df_features['Последний(ая) Объем (только для НП) перед оттоком'] = df['Volume']

    # Время суток: переводим "ЧЧ:ММ:СС" в часы (float)
    df['Time'] = df['Time'].astype(str)
    df_features['Последний(ая) Время суток часы перед оттоком'] = df['Time'].apply(
        lambda x: int(x.split(':')[0]) + int(x.split(':')[1]) / 60 + int(x.split(':')[2]) / 3600
        if ':' in x else 0.0
    )

# Предсказание
if st.button("Предсказать отток"):
    if df_features is None:
        st.warning("⚠️ Сначала загрузите данные!")
    else:
        try:
            with st.spinner('Выполняется предсказание оттока...'):
                probabilities = model.predict_proba(df_features)

                # Собираем результаты
                results = df_features.copy()
                results['Вероятность оттока'] = probabilities[:, 1]
                results['Вероятность удержания'] = probabilities[:, 0]

                # Заключение на основе порога 0.7
                results['Заключение'] = results['Вероятность оттока'].apply(
                    lambda p: 'Отток 🆘' if p >= 0.7 else 'Удержание ✅'
                )

                # Добавляем ID транзакции и бонусную карту (если есть) для выгрузки
                if 'Id' in df.columns:
                    results['Id транзакции'] = df['Id'].values
                if 'BonusCard' in df.columns:
                    results['№ бонусной карты'] = df['BonusCard'].values

                # Устанавливаем опцию pandas для увеличения лимита стилизации
                pd.set_option("styler.render.max_elements", max(300000, len(results) * 2))

                st.write("### Результаты предсказания:")
                st.dataframe(
                    results[['Id транзакции', 'Заключение', 'Вероятность оттока']].style.format({
                        'Вероятность оттока': '{:.2%}'
                    }).apply(lambda row: [
                        'background-color: #ffcccc' if row['Заключение'] == 'Отток 🆘'
                        else 'background-color: #ccffcc'
                        for _ in row
                    ], axis=1)
                )

                # Статистика
                total = len(results)
                churn_count = (results['Вероятность оттока'] >= 0.7).sum()
                st.info(f"📈 Из {total} клиентов предсказан отток у {churn_count} "
                        f"({churn_count / total:.2%}) "
                        f"(порог оттока: вероятность >= 70%)")

                # Подготовка данных для выгрузки
                export_cols = ['Id транзакции', 'Заключение', 'Вероятность оттока', 'Вероятность удержания']
                if '№ бонусной карты' in results.columns:
                    export_cols.append('№ бонусной карты')
                export_df = results[export_cols].copy()
                export_df['Вероятность оттока'] = export_df['Вероятность оттока'].apply(
                    lambda x: f"{x:.2%}"
                )
                export_df['Вероятность удержания'] = export_df['Вероятность удержания'].apply(
                    lambda x: f"{x:.2%}"
                )

                # Кнопка скачивания CSV
                csv_buffer = io.StringIO()
                export_df.to_csv(csv_buffer, index=False, encoding='utf-8-sig')
                st.download_button(
                    label="📥 Скачать результаты в CSV",
                    data=csv_buffer.getvalue(),
                    file_name="prediction_results.csv",
                    mime="text/csv"
                )

                # Кнопка скачивания Excel
                xlsx_buffer = io.BytesIO()
                with pd.ExcelWriter(xlsx_buffer, engine='openpyxl') as writer:
                    export_df.to_excel(writer, index=False, sheet_name='Predictions')
                st.download_button(
                    label="📥 Скачать результаты в Excel",
                    data=xlsx_buffer.getvalue(),
                    file_name="prediction_results.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )

        except Exception as e:
            st.error(f"❌ Ошибка при выполнении предсказания: {e}")
