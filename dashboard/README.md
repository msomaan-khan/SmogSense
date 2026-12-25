# Run the SmogSense dashboard

[Project overview](../README.md) · [Results](../results/README.md) · [Reproduction guide](../REPRODUCING.md)

The dashboard opens on **Daily warning**, which has the decision for one evening, the three days before it and the answer of each method. The haze over the skyline follows the measured mean PM2.5. Move between evenings, reveal what happened next, or hide the last 6, 12 or 18 hours to imitate a silent sensor. With the private files a calendar shows every evening of the test season, and a click opens it.

Two tools look inside a decision. One hides six hours at a time to show which readings the model relied on. The other changes the last 24 hours and asks the model again. They describe the model and not the causes of smog.

**City map** runs the same evening at twelve OpenAQ stations. **Results** compares all methods on the final test, with ablations and outages. **How it works** explains the inputs, the network, the data splits and the safeguards. **First hourly system** keeps the original 6-, 12- and 24-hour evaluation.

| Mode | Available with the repository | Optional private files |
|---|---|---|
| Results | Published tables and figures | None needed |
| Daily warning | Logistic regression on a CSV or archived OpenAQ readings | LSTM and final test replay |
| City map | Logistic regression at twelve stations | LSTM |
| First hourly system | Evaluation by date, station group and outage | Historical replay and seven-network inference |

The public app runs on CPU. The daily LSTM uses NumPy. The OpenAQ archive requires internet access and can lag behind the current day. Treat every output as a research demonstration.

## Try a daily CSV

Choose **My own file** and download the template. Supply at least 72 hours, one row per whole hour. Include the UTC offset in `timestamp` and use µg/m³ for `pm25`. Leave missing concentrations blank. A zero is an observed value. End at 18:00 Pakistan time to match the evaluation.

The hourly CSV has a different layout. See [private hourly demo](#private-hourly-demo) for its 144-hour format.

The typeface is Anek Latin (SIL Open Font License, in `assets`). The city outline and the river come from Natural Earth, which is in the public domain.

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
