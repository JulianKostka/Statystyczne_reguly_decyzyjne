# ECB CES — Dashboard płynności finansowej gospodarstw domowych (Streamlit)

Samowystarczalna, lekka aplikacja analityczno-raportowa w **Streamlit** prezentująca wyniki analizy płynności finansowej gospodarstw domowych w 11 krajach strefy euro (Europejski Bank Centralny — *Consumer Expectations Survey*, grudzień 2025 r.).

Aplikacja działa w trybie **offline-artifact runtime** — korzysta wyłącznie z pre-obliczonych artefaktów w katalogu `artifacts/` (`.parquet`, `.joblib`, `.json`), bez wczytywania surowych plików CSV i bez trenowania modeli przy starcie serwera.

---

## Konfiguracja wdrożenia na Azure App Service (Linux Web App, Python, bez Dockera)

Po połączeniu repozytorium GitHub z usługą **Azure App Service** (Deployment Center → GitHub, gałąź `main`) ustaw poniższe parametry w **Azure Portal**:

| Sekcja w Azure Portal | Parametr | Wartość |
| :--- | :--- | :--- |
| **Basics / Configuration** | **Runtime stack** | `Python 3.13` *(lokalne środowisko generujące artefakty: `Python 3.13.9`)* |
| **Environment variables → App settings** | `WEBSITES_PORT` | `8000` |
| **Configuration → General settings** | **Web sockets** | `On` |
| **Configuration → General settings** | **Always on** | `On` *(zalecane dla planu Basic B1 i wyższych)* |

### Startup Command (Configuration → General settings → Startup Command)

```bash
python -m streamlit run app.py --server.port 8000 --server.address 0.0.0.0 --server.headless true --server.enableCORS false --server.enableXsrfProtection false
```

---

## Uruchomienie lokalne z tego folderu

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

Aby przetestować dokładną komendę startową Azure lokalnie na porcie `8000`:

```bash
python -m streamlit run app.py --server.port 8000 --server.address 0.0.0.0 --server.headless true --server.enableCORS false --server.enableXsrfProtection false
```

## Zawartość paczki wdrożeniowej

* `app.py` — główna aplikacja Streamlit (5 sekcji w panelu bocznym, wykresy Plotly, symulator ryzyka na żywo)
* `.streamlit/config.toml` — konfiguracja motywu kolorystycznego („Frankfurt Editorial”)
* `artifacts/` — gotowe artefakty runtime (`ces_clean.parquet`, `test_predictions.parquet`, `best_xgb.joblib`, `kmeans_pipeline.joblib`, `metrics.json`)
* `requirements.txt` — minimalne zależności runtime z dokładnie przypiętymi wersjami (`==`) dla systemu Linux
