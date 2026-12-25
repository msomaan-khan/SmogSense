# SmogSense dashboard

A local Streamlit app with three pages.

- **Results** shows the final test scores of [Notebook 17](../results/17/daily_test.csv), the transfer check on twelve stations, the hourly models, the ablations, the outage tests and the repair of our first warnings.
- **Daily warning** decides at 18:00 whether any of the next 24 hours will reach 270 µg/m³. Choose a station and a day from the public OpenAQ archive, or upload a CSV. Hide the last hours to imitate a sensor outage, then reveal what happened.
- **First hourly system** keeps the independent evaluation of [Notebook 13](../results/13/test_metrics.csv).

The public version needs no weights or GPU. Its Daily warning page uses the published logistic regression. With the private daily files it runs the LSTM, our main model, and adds a replay of the final test year. PyTorch is not needed for either.

## Start on Windows

Download and extract the **whole repository**. Install 64-bit Python 3.12. In the dashboard folder double-click `Start_SmogSense.bat`. First launch creates a virtual environment and downloads dependencies. Keep the terminal open and use the URL Streamlit prints.

If the browser cannot connect, open Command Prompt in the dashboard folder. Run each command and check its output before continuing.

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8517
```

Open http://127.0.0.1:8517 on the same computer after startup. If the terminal reports a busy port, choose another port in both places. If Python exits, address the terminal error first. The local server and Streamlit interface were tested on Linux. The Windows launcher still needs confirmation on the demonstration laptop.

## macOS and Linux

From the dashboard directory with Python 3.12 installed, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

## Private daily files

Copy the `data` and `weights` folders from `SmogSense_Demo_Private.zip` into the dashboard folder. They add three LSTM weight files and the readings of the V1 test year. The app compares their hashes with `daily_manifest.json` and ignores files that differ. Our NumPy version of the LSTM reproduces all 229 test scores of Notebook 17 within 0.000001. Keep these files out of Git.

The OpenAQ mode needs internet. New days reach the archive after about three days, so it is not a live alarm. All six AirGradient stations but Barki had no readings when we checked 18 December 2026.

Uploaded files need the columns `timestamp` (whole hours with a UTC offset) and `pm25` (µg/m³), with at least 72 hours. Leave missing hours blank.

## Private hourly demo

Authorized users with the original private SmogSense_14_Dashboard.zip can add two modes. In the dashboard folder activate the same virtual environment and run the following, replacing the path with the local ZIP location.

```bash
python import_private.py "/path/to/SmogSense_14_Dashboard.zip"
python -m pip install -r requirements-inference.txt
python verify.py
python -m streamlit run app.py --server.address 127.0.0.1
```

The importer checks twelve file hashes and copies only the required data and weights. It refuses to overwrite different files. Keep them out of Git. The original ZIP is private and is separate from GitHub's source download.

- **Historical replay** shows saved forecasts with all three observed targets available. Select Ravi Road at 23:00 PKT on 3 November 2026 for the sample event. Reveal outcomes and change the gap to compare matching issue times.
- **CSV forecast** runs seven frozen CPU networks. Use the sample CSV as a template with 144 hours of history, unique whole-hour timestamps including UTC offsets and sensor IDs as columns. Readings use µg/m³. Leave missing observations blank. The final 72 hours feed the model and earlier readings establish missing duration.
- **Model evaluation** includes all valid forecast records, including partial horizons. Run `python check_dashboard.py` to check the installed interface. Run `python verify.py` with private files for 48 replay comparisons across 12 stations.

The dashboard simulates one-hour neighbour delay and withholds forecasts beyond 24 hours of missing local readings. Its temporal warning precision was 14.20%. These experimental warnings are unsuitable for health decisions.
