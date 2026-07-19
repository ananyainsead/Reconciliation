# 🔄 Asset Register ↔ Physical Verification Reconciliation Tool

A Streamlit-based intelligent reconciliation engine that matches and compares **Asset Register (FAR)** data against **Physical Verification (PV)** data using a 3-tier matching algorithm — exact ID match, barcode/tag match, and fuzzy description match.

---

## ✨ Features

- 🎯 **3-tier matching engine** — prioritises exact ID → tag/barcode → fuzzy description matching in sequence
- 🔀 **Bidirectional reconciliation** — run PV→FAR or FAR→PV in a single pass
- 🧠 **Fuzzy matching** — uses RapidFuzz token set ratio + LCS scoring for description-level matching on messy, inconsistent asset names
- 📊 **Auto summary sheet** — generates a reconciliation overview with match rates, item count breakdowns, and source file metadata
- 🎛️ **Configurable thresholds** — filter results by minimum similarity score via an interactive slider
- 📁 **Excel export** — clean, formatted `.xlsx` output with colour-coded results and summary statistics
- 🧩 **Sample data included** — standard and extra-large test datasets bundled for immediate demo

---

## 🛠️ Tech Stack

| Library | Purpose |
|---|---|
| `streamlit` | Web UI |
| `pandas` + `numpy` | Data processing and matching logic |
| `rapidfuzz` / `fuzzywuzzy` | Fuzzy string matching (auto-detects available library) |
| `openpyxl` | Excel output with formatted summary sheets |
| `re` | Text normalisation and cleaning |

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.8+

### Install Dependencies

```bash
pip install streamlit pandas numpy openpyxl rapidfuzz
```

---

## 🚀 Running the App

```bash
streamlit run app.py
```

Opens in your browser at `http://localhost:8501`.

---

## 📂 Project Structure

```
Reconciliation/
│
├── app.py                          # Main application
├── AssetRegister_Sample.xlsx       # Sample asset register (small)
├── AssetRegister_Sample_ExtraLarge.xlsx  # Sample asset register (large)
├── PV_Sample.xlsx                  # Sample physical verification data (small)
├── PV_Sample_ExtraLarge.xlsx       # Sample physical verification data (large)
└── README.md
```

---

## 🧩 How It Works

### Matching Logic (3-Tier Priority)

| Tier | Method | Condition |
|---|---|---|
| **Tier 1** | Exact ID match | Asset ID / unique identifier columns match exactly |
| **Tier 2** | Exact tag/barcode match | Secondary identifier (barcode, tag number) matches exactly |
| **Tier 3** | Fuzzy description match | Asset description matched using RapidFuzz token set ratio + LCS scoring |

Each asset in File 1 is matched to the **best available** record in File 2, with uniqueness enforced (each FAR record can only be matched once).

### Output Columns

- **Match Status** — Reconciled / Not Reconciled
- **Match Tier** — which tier resolved the match
- **Best Match Score** — similarity score (0–100) for fuzzy matches
- **Matched Record Details** — the corresponding row from File 2
- **Remarks** — reconciliation outcome per row

---

## 📌 Usage Guide

1. Upload your **Physical Verification** file (File 1) and **Asset Register** file (File 2) via the sidebar
2. Select matching columns for each priority tier (ID, tag, description)
3. Optionally enable score filtering and set a minimum threshold
4. Click **Generate Combined Output**
5. Download the Excel report with full reconciliation results + summary sheet

---

*Built with Python and Streamlit. Sample data included for immediate testing.*

