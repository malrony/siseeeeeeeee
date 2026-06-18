import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from glob import glob

# Konfiguracja ścieżek
BASE_DIR = 'dane'
SENSOR_DIRS = {
    'f8': os.path.join(BASE_DIR, 'pomiary/F8/'),
    'f10': os.path.join(BASE_DIR, 'pomiary/F10/'),
}
DATA_COLUMNS = ['data__coordinates__x', 'data__coordinates__y', 'reference__x', 'reference__y']


def load_dataset(sensor, mode='stat', dynamic_file=None):
    folder = SENSOR_DIRS[sensor]
    if mode == 'stat':
        pattern = os.path.join(folder, f"{sensor}_stat_*.xlsx")
        files = glob(pattern)
        return pd.concat([pd.read_excel(f, usecols=DATA_COLUMNS) for f in files], ignore_index=True)
    else:
        return pd.read_excel(dynamic_file, usecols=DATA_COLUMNS)


def preprocess_data(df):
    df = df.fillna(0)
    return (df.astype('float32') + 2000) / 10000


def create_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(64, activation='relu', input_shape=(2,)),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(2, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='mse')
    return model


def calculate_cdf(errors):
    sorted_errors = np.sort(errors)
    y = np.arange(len(sorted_errors)) / float(len(sorted_errors) - 1)
    return sorted_errors, y


def plot_results(data, sensor):
    """Generuje wykresy na podstawie surowych danych."""

    # 1. Wykres Trajektorii
    plt.figure(figsize=(10, 6))
    plt.plot(data['ref_x'], data['ref_y'], 'k-', label='Trasa rzeczywista', alpha=0.6)
    plt.scatter(data['raw_x'], data['raw_y'], s=5, c='red', label='Surowy odczyt UWB', alpha=0.3)
    plt.scatter(data['nn_x'], data['nn_y'], s=5, c='blue', label='Trasa po filtracji MLP', alpha=0.3)
    plt.title(f'Trajektoria - {sensor.upper()}')
    plt.legend()
    plt.savefig(f'trajektoria_{sensor}.png')
    plt.close()

    # 2. Wykres Błędów
    plt.figure(figsize=(10, 4))
    plt.plot(data['err_unfiltered'], label='Błąd surowy', alpha=0.5)
    plt.plot(data['err_filtered'], label='Błąd po korekcie', color='red')
    plt.title(f'Historia błędu - {sensor.upper()}')
    plt.legend()
    plt.savefig(f'bledy_{sensor}.png')
    plt.close()

    # 3. Dystrybuanta błędu (CDF)
    plt.figure(figsize=(10, 6))
    for name, errs in [('Surowy', data['err_unfiltered']), ('Po korekcie', data['err_filtered'])]:
        sorted_err, cdf = calculate_cdf(errs)
        plt.plot(sorted_err, cdf, label=name)
    plt.title(f'Dystrybuanta błędu - {sensor.upper()}')
    plt.xlabel('Błąd [mm / jednostki]')
    plt.ylabel('Prawdopodobieństwo skumulowane (CDF)')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'cdf_{sensor}.png')
    plt.close()


def run_pipeline(sensor='f8'):
    print(f"--- Przetwarzanie: {sensor} ---")

    # Przygotowanie danych
    train_df = preprocess_data(load_dataset(sensor, mode='stat'))
    test_dyn_path = glob(os.path.join(SENSOR_DIRS[sensor], f"{sensor}_*p.xlsx"))[0]
    test_df = preprocess_data(load_dataset(sensor, mode='dyn', dynamic_file=test_dyn_path))

    # Uczenie
    model = create_model()
    model.fit(train_df[['data__coordinates__x', 'data__coordinates__y']].values, train_df[['reference__x', 'reference__y']].values, epochs=100, batch_size=256, verbose=0)

    # Predykcja
    preds = model.predict(test_df[['data__coordinates__x', 'data__coordinates__y']].values)

    # Przeliczenia
    data = {
        'raw_x': test_df['data__coordinates__x'].values * 10000 - 2000,
        'raw_y': test_df['data__coordinates__y'].values * 10000 - 2000,
        'ref_x': test_df['reference__x'].values * 10000 - 2000,
        'ref_y': test_df['reference__y'].values * 10000 - 2000,
        'nn_x': preds[:, 0] * 10000 - 2000,
        'nn_y': preds[:, 1] * 10000 - 2000
    }
    data['err_filtered'] = np.sqrt((data['nn_x'] - data['ref_x']) ** 2 + (data['nn_y'] - data['ref_y']) ** 2)
    data['err_unfiltered'] = np.sqrt((data['raw_x'] - data['ref_x']) ** 2 + (data['raw_y'] - data['ref_y']) ** 2)

    # Eksport dystrybuanty
    _, cdf_y = calculate_cdf(data['err_filtered'])
    pd.DataFrame(cdf_y, columns=['Dystrybuanta_Bledu_Po_Filtracji']).to_excel(f'dystrybuanta_{sensor}.xlsx', index=False)

    # Wykresy
    plot_results(data, sensor)
    print(f"Gotowe. Wygenerowano: dystrybuanta_{sensor}.xlsx oraz wykresy.")

if __name__ == "__main__":
    run_pipeline('f8')
    #run_pipeline('f10')