#!/usr/bin/env python
# coding: utf-8

# Asset Register to Physical Verification Data Reconciliation
# Enhanced with dual outputs, TAT estimation, and 3-tier matching

import streamlit as st
import pandas as pd
import numpy as np
import io
import re
import time
import datetime
from typing import List, Tuple
from pathlib import Path

st.set_page_config(
    page_title="Asset Register to Physical Verification Data Reconciliation",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #00338D 0%, #0072CE 100%);
    color: white;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {
    color: black !important;
}

[data-testid="stSidebar"] input,
[data-testid="stSidebar"] textarea {
    color: black !important;
    background-color: white !important;
}

/* KPMG Brand Primary Button Styling */
.stButton>button {
    background: linear-gradient(135deg, #00338D 0%, #0072CE 100%);
    color: white !important;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    padding: 12px 28px;
    font-size: 15px;
    transition: all 0.3s ease;
    box-shadow: 0 4px 12px rgba(0, 51, 141, 0.3);
    text-transform: none;
    letter-spacing: 0.5px;
}

.stButton>button:hover {
    background: linear-gradient(135deg, #002266 0%, #005fa3 100%);
    transform: translateY(-2px);
    box-shadow: 0 6px 16px rgba(0, 51, 141, 0.4);
}

.stButton>button:active {
    transform: translateY(0px);
    box-shadow: 0 2px 8px rgba(0, 51, 141, 0.3);
}

/* KPMG Brand Download Button Styling - Consistent Size */
.stDownloadButton>button {
    background: linear-gradient(135deg, #00338D 0%, #005EB8 100%);
    color: white !important;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    padding: 12px 24px;
    font-size: 14px;
    transition: all 0.3s ease;
    box-shadow: 0 4px 12px rgba(0, 51, 141, 0.3);
    text-transform: none;
    letter-spacing: 0.5px;
    width: 100%;
    min-height: 50px;
}

.stDownloadButton>button:hover {
    background: linear-gradient(135deg, #002266 0%, #004a8f 100%);
    transform: translateY(-2px);
    box-shadow: 0 6px 16px rgba(0, 51, 141, 0.4);
}

.stDownloadButton>button:active {
    transform: translateY(0px);
}

/* Progress Bar */
.stProgress > div > div {
    background-color: #00338D !important;
}

h2 {
    color: #00338D;
    font-weight: bold;
}

.fixed-logo {
    position: fixed;
    right: 20px;
    top: 20px;
    z-index: 100;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

.block-container {padding-top: 1rem;}

/* Metric cards styling */
.metric-card {
    background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
    border-left: 4px solid #00338D;
    padding: 15px;
    border-radius: 8px;
    margin: 10px 0;
}
</style>

<div class="fixed-logo">
    <img src="https://kpmg.com/content/experience-fragments/kpmgpublic/in/en/site/header/master/_jcr_content/root/header/logo.coreimg.svg/1732260814565/logo.svg" width="80" height="80">
</div>
""", unsafe_allow_html=True)

st.markdown("""
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}
.block-container {padding-top: 1rem;}
</style>
""", unsafe_allow_html=True)

# Fuzzy Matching Setup
try:
    from rapidfuzz import fuzz, process as rfprocess
    LIB = "rapidfuzz"
except Exception:
    try:
        from fuzzywuzzy import fuzz
        rfprocess = None
        LIB = "fuzzywuzzy"
    except Exception:
        fuzz = None
        rfprocess = None
        LIB = "none"


# Helper functions
def clean_text(text: object) -> str:
    """Lowercase, remove punctuation, KEEP spaces, collapse whitespace."""
    if pd.isna(text):
        return ""
    s = str(text).lower()
    s = re.sub(r"[^\w\s]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def token_ratio(a: str, b: str) -> float:
    """Robust token scoring. Prefer token_set_ratio (order-insensitive)."""
    if not a and not b:
        return 100.0
    if not a or not b:
        return 0.0
    if fuzz:
        try:
            return float(fuzz.token_set_ratio(a, b))
        except Exception:
            pass
    ta, tb = set(a.split()), set(b.split())
    if not ta or not tb:
        return 0.0
    return 100.0 * len(ta & tb) / len(ta | tb)


def lcs_length(a: str, b: str) -> int:
    if not a or not b:
        return 0
    n, m = len(a), len(b)
    prev = [0] * (m + 1)
    for i in range(1, n + 1):
        cur = [0] * (m + 1)
        ai = a[i-1]
        for j in range(1, m + 1):
            if ai == b[j-1]:
                cur[j] = prev[j-1] + 1
            else:
                cur[j] = max(prev[j], cur[j-1])
        prev = cur
    return prev[m]


def lcs_score_normalized(a: str, b: str, method: str = "max_length") -> float:
    """Return a FLOAT 0..100 (not int) to avoid coarse buckets."""
    if not a and not b:
        return 100.0
    if not a or not b:
        return 0.0
    L = lcs_length(a, b)
    la, lb = len(a), len(b)
    if method == "harmonic":
        denom = (la + lb - L)
        return 100.0 * L / denom if denom else 100.0
    elif method == "item_length":
        denom = (la + lb)
        return 100.0 * (2.0 * L) / denom if denom else 100.0
    else:
        denom = max(la, lb)
        return 100.0 * L / denom if denom else 100.0


def top_k_candidates(item_clean: str, df2: pd.DataFrame, table2_id_col: str,
                     table2_desc_col: str,
                     top_k: int, max_desc_len: int = None, skip_ids: set = None, skip_indices: set = None):
    """Return top-k by token score. Respect skip sets for uniqueness."""
    scores = []
    for idx2, row2 in df2.iterrows():
        desc_id = row2[table2_id_col] if table2_id_col != "[None]" else ""
        if skip_ids and table2_id_col != "[None]" and desc_id in skip_ids:
            continue
        if skip_indices and table2_id_col == "[None]" and idx2 in skip_indices:
            continue
        desc_clean = row2["clean_desc"]
        if max_desc_len and max_desc_len > 0:
            desc_clean = desc_clean[:max_desc_len]
        score = token_ratio(item_clean, desc_clean)
        scores.append((score, idx2, desc_id, row2[table2_desc_col], desc_clean))
    scores.sort(key=lambda x: x[0], reverse=True)
    return scores[:min(top_k, len(scores))]


def create_summary_sheet_pv_to_far(writer, output_df, sheet_name, file1_name, file2_name,
                                   table1_id_col, table2_id_col, table1_tag_col="[None]",
                                   table2_tag_col="[None]", table1_desc_col="", table2_desc_col="",
                                   pv_item_counts=None, far_item_counts=None):
    """Create summary sheet for PV to FAR mapping direction."""
    from openpyxl.styles import Font, PatternFill, Border, Side, Alignment

    KPMG_BLUE = "00338D"
    KPMG_GRAY = "F2F2F2"
    KPMG_WHITE = "FFFFFF"
    TEXT_COLOR = "000000"
    VALUE_COLOR = "00338D"

    total_rows = len(output_df)

    remarks_col = output_df["Remarks"] if "Remarks" in output_df.columns else pd.Series()
    not_reconciled = len(remarks_col[remarks_col == "Not Reconciled"])
    reconciled = total_rows - not_reconciled
    reconciliation_rate = (reconciled / total_rows * 100) if total_rows > 0 else 0

    workbook = writer.book
    worksheet = workbook.create_sheet(sheet_name)

    header_font = Font(bold=True, color=KPMG_WHITE, size=14)
    header_fill = PatternFill(start_color=KPMG_BLUE, end_color=KPMG_BLUE, fill_type="solid")
    subheader_font = Font(bold=True, color=VALUE_COLOR, size=12)
    subheader_fill = PatternFill(start_color=KPMG_GRAY, end_color=KPMG_GRAY, fill_type="solid")
    normal_font = Font(size=11, color=TEXT_COLOR)
    value_font = Font(bold=True, size=11, color=VALUE_COLOR)
    thin_border = Border(
        left=Side(style='thin', color='CCCCCC'),
        right=Side(style='thin', color='CCCCCC'),
        top=Side(style='thin', color='CCCCCC'),
        bottom=Side(style='thin', color='CCCCCC')
    )
    center_align = Alignment(horizontal='center', vertical='center')
    left_align = Alignment(horizontal='left', vertical='center')

    worksheet.merge_cells('A1:E1')
    title_cell = worksheet['A1']
    title_cell.value = "PV TO FAR - RECONCILIATION SUMMARY REPORT"
    title_cell.font = Font(bold=True, color=KPMG_WHITE, size=18)
    title_cell.fill = header_fill
    title_cell.alignment = center_align
    worksheet.row_dimensions[1].height = 35

    worksheet.merge_cells('A2:E2')
    timestamp_cell = worksheet['A2']
    timestamp_cell.value = f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    timestamp_cell.font = Font(italic=True, size=10)
    timestamp_cell.alignment = center_align

    row = 4
    worksheet.merge_cells(f'A{row}:C{row}')
    worksheet[f'A{row}'].value = "RECONCILIATION OVERVIEW"
    worksheet[f'A{row}'].font = header_font
    worksheet[f'A{row}'].fill = header_fill
    worksheet[f'B{row}'].fill = header_fill
    worksheet[f'C{row}'].fill = header_fill
    worksheet.row_dimensions[row].height = 25

    row += 1
    headers = ["Metric", "Count", "Percentage"]
    for col, header in enumerate(headers, 1):
        cell = worksheet.cell(row=row, column=col, value=header)
        cell.font = subheader_font
        cell.fill = subheader_fill
        cell.border = thin_border
        cell.alignment = center_align

    pivot_data = [
        ("Total Records", total_rows, "100.00%"),
        ("Reconciled", reconciled, f"{reconciliation_rate:.2f}%"),
        ("Not Reconciled", not_reconciled, f"{(not_reconciled/total_rows*100) if total_rows > 0 else 0:.2f}%"),
    ]

    for metric, count, pct in pivot_data:
        row += 1
        worksheet.cell(row=row, column=1, value=metric).font = normal_font
        worksheet.cell(row=row, column=1).border = thin_border
        worksheet.cell(row=row, column=1).alignment = left_align
        worksheet.cell(row=row, column=2, value=count).font = value_font
        worksheet.cell(row=row, column=2).border = thin_border
        worksheet.cell(row=row, column=2).alignment = center_align
        worksheet.cell(row=row, column=3, value=pct).font = value_font
        worksheet.cell(row=row, column=3).border = thin_border
        worksheet.cell(row=row, column=3).alignment = center_align

    row += 2
    worksheet.merge_cells(f'A{row}:D{row}')
    worksheet[f'A{row}'].value = "ITEM COUNT BY DESCRIPTION"
    worksheet[f'A{row}'].font = header_font
    worksheet[f'A{row}'].fill = header_fill
    worksheet[f'B{row}'].fill = header_fill
    worksheet[f'C{row}'].fill = header_fill
    worksheet[f'D{row}'].fill = header_fill
    worksheet.row_dimensions[row].height = 25

    pv_display_name = file1_name.replace('.xlsx', '').replace('.xls', '')[:20]
    far_display_name = file2_name.replace('.xlsx', '').replace('.xls', '')[:20]

    row += 1
    pivot_headers = ["Description", f"{pv_display_name} (PV) Count", f"{far_display_name} (FAR) Count", "Diff (PV-FAR)"]
    for col, header in enumerate(pivot_headers, 1):
        cell = worksheet.cell(row=row, column=col, value=header)
        cell.font = subheader_font
        cell.fill = subheader_fill
        cell.border = thin_border
        cell.alignment = center_align

    if pv_item_counts is not None and far_item_counts is not None:
        all_descriptions = set(pv_item_counts.index.tolist()) | set(far_item_counts.index.tolist())
        for desc in sorted(all_descriptions, key=lambda x: pv_item_counts.get(x, 0), reverse=True):
            row += 1
            desc_display = str(desc)[:50] if desc else "(Empty)"
            pv_count = int(pv_item_counts.get(desc, 0))
            far_count = int(far_item_counts.get(desc, 0))
            diff = pv_count - far_count
            worksheet.cell(row=row, column=1, value=desc_display).font = normal_font
            worksheet.cell(row=row, column=1).border = thin_border
            worksheet.cell(row=row, column=1).alignment = left_align
            worksheet.cell(row=row, column=2, value=pv_count).font = value_font
            worksheet.cell(row=row, column=2).border = thin_border
            worksheet.cell(row=row, column=2).alignment = center_align
            worksheet.cell(row=row, column=3, value=far_count).font = value_font
            worksheet.cell(row=row, column=3).border = thin_border
            worksheet.cell(row=row, column=3).alignment = center_align
            worksheet.cell(row=row, column=4, value=diff).font = value_font
            worksheet.cell(row=row, column=4).border = thin_border
            worksheet.cell(row=row, column=4).alignment = center_align

    row += 2
    worksheet.merge_cells(f'A{row}:C{row}')
    worksheet[f'A{row}'].value = "SOURCE FILE INFORMATION"
    worksheet[f'A{row}'].font = header_font
    worksheet[f'A{row}'].fill = header_fill
    worksheet[f'B{row}'].fill = header_fill
    worksheet[f'C{row}'].fill = header_fill
    worksheet.row_dimensions[row].height = 25

    row += 1
    for col, header in enumerate(["Parameter", "Value", ""], 1):
        cell = worksheet.cell(row=row, column=col, value=header)
        cell.font = subheader_font
        cell.fill = subheader_fill
        cell.border = thin_border
        cell.alignment = center_align

    source_data = [
        ("Source File (File 1)", file1_name, ""),
        ("Target File (File 2)", file2_name, ""),
        ("Mapping Direction", "PV to FAR", ""),
        ("1st Priority Parameter (PV)", table1_id_col if table1_id_col != "[None]" else "Not Selected", ""),
        ("1st Priority Parameter (FAR)", table2_id_col if table2_id_col != "[None]" else "Not Selected", ""),
        ("2nd Priority Parameter (PV)", table1_tag_col if table1_tag_col != "[None]" else "Not Selected", ""),
        ("2nd Priority Parameter (FAR)", table2_tag_col if table2_tag_col != "[None]" else "Not Selected", ""),
        ("3rd Priority Parameter (PV)", table1_desc_col if table1_desc_col else "Not Selected", ""),
        ("3rd Priority Parameter (FAR)", table2_desc_col if table2_desc_col else "Not Selected", ""),
    ]

    for param, val, _ in source_data:
        row += 1
        worksheet.cell(row=row, column=1, value=param).font = normal_font
        worksheet.cell(row=row, column=1).border = thin_border
        worksheet.cell(row=row, column=1).alignment = left_align
        worksheet.cell(row=row, column=2, value=val).font = value_font
        worksheet.cell(row=row, column=2).border = thin_border
        worksheet.cell(row=row, column=2).alignment = left_align
        worksheet.cell(row=row, column=3).border = thin_border

    worksheet.column_dimensions['A'].width = 50
    worksheet.column_dimensions['B'].width = 30
    worksheet.column_dimensions['C'].width = 30
    worksheet.column_dimensions['D'].width = 15


def create_summary_sheet_far_to_pv(writer, output_df, sheet_name, file1_name, file2_name,
                                   table1_id_col, table2_id_col, table1_tag_col="[None]",
                                   table2_tag_col="[None]", table1_desc_col="", table2_desc_col="",
                                   far_item_counts=None, pv_item_counts=None):
    """Create summary sheet for FAR to PV mapping direction (swapped)."""
    from openpyxl.styles import Font, PatternFill, Border, Side, Alignment

    KPMG_BLUE = "00338D"
    KPMG_GRAY = "F2F2F2"
    KPMG_WHITE = "FFFFFF"
    TEXT_COLOR = "000000"
    VALUE_COLOR = "00338D"

    total_rows = len(output_df)

    remarks_col = output_df["Remarks"] if "Remarks" in output_df.columns else pd.Series()
    not_reconciled = len(remarks_col[remarks_col == "Not Reconciled"])
    reconciled = total_rows - not_reconciled
    reconciliation_rate = (reconciled / total_rows * 100) if total_rows > 0 else 0

    workbook = writer.book
    worksheet = workbook.create_sheet(sheet_name)

    header_font = Font(bold=True, color=KPMG_WHITE, size=14)
    header_fill = PatternFill(start_color=KPMG_BLUE, end_color=KPMG_BLUE, fill_type="solid")
    subheader_font = Font(bold=True, color=VALUE_COLOR, size=12)
    subheader_fill = PatternFill(start_color=KPMG_GRAY, end_color=KPMG_GRAY, fill_type="solid")
    normal_font = Font(size=11, color=TEXT_COLOR)
    value_font = Font(bold=True, size=11, color=VALUE_COLOR)
    thin_border = Border(
        left=Side(style='thin', color='CCCCCC'),
        right=Side(style='thin', color='CCCCCC'),
        top=Side(style='thin', color='CCCCCC'),
        bottom=Side(style='thin', color='CCCCCC')
    )
    center_align = Alignment(horizontal='center', vertical='center')
    left_align = Alignment(horizontal='left', vertical='center')

    worksheet.merge_cells('A1:E1')
    title_cell = worksheet['A1']
    title_cell.value = "FAR TO PV - RECONCILIATION SUMMARY REPORT"
    title_cell.font = Font(bold=True, color=KPMG_WHITE, size=18)
    title_cell.fill = header_fill
    title_cell.alignment = center_align
    worksheet.row_dimensions[1].height = 35

    worksheet.merge_cells('A2:E2')
    timestamp_cell = worksheet['A2']
    timestamp_cell.value = f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    timestamp_cell.font = Font(italic=True, size=10)
    timestamp_cell.alignment = center_align

    row = 4
    worksheet.merge_cells(f'A{row}:C{row}')
    worksheet[f'A{row}'].value = "RECONCILIATION OVERVIEW"
    worksheet[f'A{row}'].font = header_font
    worksheet[f'A{row}'].fill = header_fill
    worksheet[f'B{row}'].fill = header_fill
    worksheet[f'C{row}'].fill = header_fill
    worksheet.row_dimensions[row].height = 25

    row += 1
    headers = ["Metric", "Count", "Percentage"]
    for col, header in enumerate(headers, 1):
        cell = worksheet.cell(row=row, column=col, value=header)
        cell.font = subheader_font
        cell.fill = subheader_fill
        cell.border = thin_border
        cell.alignment = center_align

    pivot_data = [
        ("Total Records", total_rows, "100.00%"),
        ("Reconciled", reconciled, f"{reconciliation_rate:.2f}%"),
        ("Not Reconciled", not_reconciled, f"{(not_reconciled/total_rows*100) if total_rows > 0 else 0:.2f}%"),
    ]

    for metric, count, pct in pivot_data:
        row += 1
        worksheet.cell(row=row, column=1, value=metric).font = normal_font
        worksheet.cell(row=row, column=1).border = thin_border
        worksheet.cell(row=row, column=1).alignment = left_align
        worksheet.cell(row=row, column=2, value=count).font = value_font
        worksheet.cell(row=row, column=2).border = thin_border
        worksheet.cell(row=row, column=2).alignment = center_align
        worksheet.cell(row=row, column=3, value=pct).font = value_font
        worksheet.cell(row=row, column=3).border = thin_border
        worksheet.cell(row=row, column=3).alignment = center_align

    row += 2
    worksheet.merge_cells(f'A{row}:D{row}')
    worksheet[f'A{row}'].value = "ITEM COUNT BY DESCRIPTION"
    worksheet[f'A{row}'].font = header_font
    worksheet[f'A{row}'].fill = header_fill
    worksheet[f'B{row}'].fill = header_fill
    worksheet[f'C{row}'].fill = header_fill
    worksheet[f'D{row}'].fill = header_fill
    worksheet.row_dimensions[row].height = 25

    far_display_name = file2_name.replace('.xlsx', '').replace('.xls', '')[:20]
    pv_display_name = file1_name.replace('.xlsx', '').replace('.xls', '')[:20]

    row += 1
    pivot_headers = ["Description", f"{far_display_name} (FAR) Count", f"{pv_display_name} (PV) Count", "Diff (FAR-PV)"]
    for col, header in enumerate(pivot_headers, 1):
        cell = worksheet.cell(row=row, column=col, value=header)
        cell.font = subheader_font
        cell.fill = subheader_fill
        cell.border = thin_border
        cell.alignment = center_align

    if far_item_counts is not None and pv_item_counts is not None:
        all_descriptions = set(far_item_counts.index.tolist()) | set(pv_item_counts.index.tolist())
        for desc in sorted(all_descriptions, key=lambda x: far_item_counts.get(x, 0), reverse=True):
            row += 1
            desc_display = str(desc)[:50] if desc else "(Empty)"
            far_count = int(far_item_counts.get(desc, 0))
            pv_count = int(pv_item_counts.get(desc, 0))
            diff = far_count - pv_count
            worksheet.cell(row=row, column=1, value=desc_display).font = normal_font
            worksheet.cell(row=row, column=1).border = thin_border
            worksheet.cell(row=row, column=1).alignment = left_align
            worksheet.cell(row=row, column=2, value=far_count).font = value_font
            worksheet.cell(row=row, column=2).border = thin_border
            worksheet.cell(row=row, column=2).alignment = center_align
            worksheet.cell(row=row, column=3, value=pv_count).font = value_font
            worksheet.cell(row=row, column=3).border = thin_border
            worksheet.cell(row=row, column=3).alignment = center_align
            worksheet.cell(row=row, column=4, value=diff).font = value_font
            worksheet.cell(row=row, column=4).border = thin_border
            worksheet.cell(row=row, column=4).alignment = center_align

    row += 2
    worksheet.merge_cells(f'A{row}:C{row}')
    worksheet[f'A{row}'].value = "SOURCE FILE INFORMATION"
    worksheet[f'A{row}'].font = header_font
    worksheet[f'A{row}'].fill = header_fill
    worksheet[f'B{row}'].fill = header_fill
    worksheet[f'C{row}'].fill = header_fill
    worksheet.row_dimensions[row].height = 25

    row += 1
    for col, header in enumerate(["Parameter", "Value", ""], 1):
        cell = worksheet.cell(row=row, column=col, value=header)
        cell.font = subheader_font
        cell.fill = subheader_fill
        cell.border = thin_border
        cell.alignment = center_align

    source_data = [
        ("Source File (File 1)", file2_name, ""),
        ("Target File (File 2)", file1_name, ""),
        ("Mapping Direction", "FAR to PV", ""),
        ("1st Priority Parameter (FAR)", table2_id_col if table2_id_col != "[None]" else "Not Selected", ""),
        ("1st Priority Parameter (PV)", table1_id_col if table1_id_col != "[None]" else "Not Selected", ""),
        ("2nd Priority Parameter (FAR)", table2_tag_col if table2_tag_col != "[None]" else "Not Selected", ""),
        ("2nd Priority Parameter (PV)", table1_tag_col if table1_tag_col != "[None]" else "Not Selected", ""),
        ("3rd Priority Parameter (FAR)", table2_desc_col if table2_desc_col else "Not Selected", ""),
        ("3rd Priority Parameter (PV)", table1_desc_col if table1_desc_col else "Not Selected", ""),
    ]

    for param, val, _ in source_data:
        row += 1
        worksheet.cell(row=row, column=1, value=param).font = normal_font
        worksheet.cell(row=row, column=1).border = thin_border
        worksheet.cell(row=row, column=1).alignment = left_align
        worksheet.cell(row=row, column=2, value=val).font = value_font
        worksheet.cell(row=row, column=2).border = thin_border
        worksheet.cell(row=row, column=2).alignment = left_align
        worksheet.cell(row=row, column=3).border = thin_border

    worksheet.column_dimensions['A'].width = 35
    worksheet.column_dimensions['B'].width = 30
    worksheet.column_dimensions['C'].width = 30
    worksheet.column_dimensions['D'].width = 15


# UI Header
st.markdown("""
<h1 style="text-align:center; color:#00338D; font-weight:bold; margin-top: 60px;">
Asset Register to Physical Verification Data Reconciliation
</h1>
""", unsafe_allow_html=True)


# Sidebar UI
st.sidebar.title("📁 Upload Files")

file1 = st.sidebar.file_uploader("Physical Verification Data", type=["xlsx"])
file2 = st.sidebar.file_uploader("Asset Register Data", type=["xlsx"])

st.sidebar.markdown("---")

min_token_score = 45
TOP_K = 10
MAX_DESC_LEN = 500
min_lcs_score = 45
lcs_norm_method = "max_length"
best_margin = 0
tie_breaker = "Token"

SHOW_PROGRESS = st.sidebar.checkbox("Show progress bar?", True)


# Main Logic
if file1 and file2:
    df1 = pd.read_excel(file1)
    df2 = pd.read_excel(file2)

    file1_name = file1.name
    file2_name = file2.name

    st.success("Files Loaded")

    # PREVIEW
    c1, c2 = st.columns(2)
    c1.dataframe(df1.head())
    c2.dataframe(df2.head())

    st.markdown("### Select Columns for Matching")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("**Physical Verification Data (File 1)**")
        # CHANGE 1: Updated UI labels to use generic priority language
        table1_id_col = st.selectbox(
            "Select 1st Priority Matching Parameter (e.g., ID Match)",
            ["[None]"] + list(df1.columns), key="pv_id"
        )
        table1_desc_col = st.selectbox(
            "Select 3rd Priority Matching Parameter if available (e.g., Description Fuzzy Match)",
            df1.columns, key="pv_desc"
        )
        table1_tag_col = st.selectbox(
            "Select 2nd Priority Matching Parameter if available (e.g., Tag/Barcode Match)",
            ["[None]"] + list(df1.columns), key="pv_tag"
        )

    with c2:
        st.markdown("**Asset Register Data (File 2)**")
        # CHANGE 1: Updated UI labels to use generic priority language
        table2_id_col = st.selectbox(
            "Select 1st Priority Matching Parameter (e.g., ID Match)",
            ["[None]"] + list(df2.columns), key="far_id"
        )
        table2_desc_col = st.selectbox(
            "Select 3rd Priority Matching Parameter if available (e.g., Description Fuzzy Match)",
            df2.columns, key="far_desc"
        )
        table2_tag_col = st.selectbox(
            "Select 2nd Priority Matching Parameter if available (e.g., Tag/Barcode Match)",
            ["[None]"] + list(df2.columns), key="far_tag"
        )

    # --- Filter Option Before Output Generation ---
    st.markdown("### ⚙️ Output Settings")

    apply_filter = st.checkbox("Do you want to filter by similarity score?")
    score_threshold = 0
    if apply_filter:
        score_threshold = st.slider("Minimum Best Match Score", 0, 100, 50)

    if st.button("🚀 Generate Combined Output"):
        status = st.empty()
        progress_bar = st.progress(0) if SHOW_PROGRESS else None
        time_status = st.empty() if SHOW_PROGRESS else None

        start_time = time.time()

        # Clean descriptions (keep spaces)
        df1["clean_desc"] = df1[table1_desc_col].apply(clean_text)
        df2["clean_desc"] = df2[table2_desc_col].apply(clean_text)

        # Tracking sets for uniqueness
        used_ids_df2 = set()
        used_indices_df2 = set()

        results = []
        total = len(df1)

        # Create lookup dictionaries for exact matching
        id_lookup = {}
        if table2_id_col != "[None]" and table1_id_col != "[None]":
            for idx2, row2 in df2.iterrows():
                id_val = str(row2[table2_id_col]).strip() if pd.notna(row2[table2_id_col]) else ""
                if id_val and id_val not in id_lookup:
                    id_lookup[id_val] = idx2

        tag_lookup = {}
        if table2_tag_col != "[None]" and table1_tag_col != "[None]":
            for idx2, row2 in df2.iterrows():
                tag_val = str(row2[table2_tag_col]).strip() if pd.notna(row2[table2_tag_col]) else ""
                if tag_val and tag_val not in tag_lookup:
                    tag_lookup[tag_val] = idx2

        # -------------------------------------------------------
        # Pre-compute static arrays for df2 used in Tier 3 lookups
        # -------------------------------------------------------
        df2_indices = df2.index.tolist()
        df2_clean_descs_full = df2["clean_desc"].tolist()
        df2_desc_col_vals = df2[table2_desc_col].tolist()
        df2_id_vals = [
            str(df2.iloc[pos][table2_id_col]) if table2_id_col != "[None]" and pd.notna(df2.iloc[pos][table2_id_col]) else ""
            for pos in range(len(df2))
        ]
        if table2_tag_col != "[None]":
            df2_tag_vals = [
                df2.iloc[pos][table2_tag_col] for pos in range(len(df2))
            ]
        else:
            df2_tag_vals = [""] * len(df2)

        for i, (idx1, row1) in enumerate(df1.iterrows(), start=1):
            item_clean = row1["clean_desc"]

            best_id = ""
            best_desc = ""
            best_score = 0.0
            best_idx = None
            match_method = ""

            # === TIER 1: Exact ID Match (100% vlookup) ===
            if table1_id_col != "[None]" and table2_id_col != "[None]":
                id1_val = str(row1[table1_id_col]).strip() if pd.notna(row1[table1_id_col]) else ""
                if id1_val and id1_val in id_lookup:
                    matched_idx = id_lookup[id1_val]
                    if matched_idx not in used_indices_df2:
                        best_idx = matched_idx
                        best_id = str(df2.iloc[matched_idx][table2_id_col]) if table2_id_col != "[None]" else ""
                        best_desc = df2.iloc[matched_idx][table2_desc_col]
                        best_score = 100.0
                        match_method = "ID Match"
                        used_indices_df2.add(matched_idx)
                        if best_id:
                            used_ids_df2.add(best_id)

            # === TIER 2: Exact Tag Match (100% vlookup) ===
            if best_idx is None and table1_tag_col != "[None]" and table2_tag_col != "[None]":
                tag1_val = str(row1[table1_tag_col]).strip() if pd.notna(row1[table1_tag_col]) else ""
                if tag1_val and tag1_val in tag_lookup:
                    matched_idx = tag_lookup[tag1_val]
                    if matched_idx not in used_indices_df2:
                        best_idx = matched_idx
                        best_id = str(df2.iloc[matched_idx][table2_id_col]) if table2_id_col != "[None]" else ""
                        best_desc = df2.iloc[matched_idx][table2_desc_col]
                        best_score = 100.0
                        match_method = "Tag Match"
                        used_indices_df2.add(matched_idx)
                        if best_id:
                            used_ids_df2.add(best_id)

            # === TIER 3: Optimized Token + LCS Description Match ===
            if best_idx is None:

                # ---------------------------------------------------------
                # OPTIMIZATION 1: Dynamic Filtering — build available pool
                # by excluding already-matched indices and IDs instantly.
                # ---------------------------------------------------------
                avail_positions = []   # positional indices into df2 arrays
                avail_descs = []       # corresponding clean_desc strings
                for pos, df2_idx in enumerate(df2_indices):
                    if df2_idx in used_indices_df2:
                        continue
                    if table2_id_col != "[None]":
                        d_id = df2_id_vals[pos]
                        if d_id and d_id in used_ids_df2:
                            continue
                    cd = df2_clean_descs_full[pos]
                    if MAX_DESC_LEN and MAX_DESC_LEN > 0:
                        cd = cd[:MAX_DESC_LEN]
                    avail_positions.append(pos)
                    avail_descs.append(cd)

                token_best_score = -1.0
                token_best_id = ""
                token_best_idx = None

                lcs_best_score = -1.0
                lcs_best_id = ""
                lcs_best_idx = None

                if avail_descs:
                    # ---------------------------------------------------------
                    # OPTIMIZATION 2: Replace iterrows token loop with
                    # rapidfuzz.process.extract on the full available array.
                    # This is C-level vectorised and orders of magnitude faster.
                    # ---------------------------------------------------------
                    if rfprocess is not None and fuzz is not None:
                        rf_results = rfprocess.extract(
                            item_clean,
                            avail_descs,
                            scorer=fuzz.token_set_ratio,
                            limit=TOP_K
                        )
                        # rf_results: list of (match_string, score, list_index)
                        top_candidates = []
                        for match_str, score, list_idx in rf_results:
                            pos = avail_positions[list_idx]
                            df2_idx = df2_indices[pos]
                            d_id = df2_id_vals[pos]
                            top_candidates.append((float(score), df2_idx, d_id, df2_desc_col_vals[pos], match_str))

                        # Best token match = top of the rapidfuzz results
                        if top_candidates:
                            top_candidates_sorted = sorted(top_candidates, key=lambda x: x[0], reverse=True)
                            token_best_score = top_candidates_sorted[0][0]
                            token_best_id = top_candidates_sorted[0][2]
                            token_best_idx = top_candidates_sorted[0][1]
                    else:
                        # Fallback: manual loop (original logic) if rapidfuzz unavailable
                        top_candidates = []
                        for pos in avail_positions:
                            df2_idx = df2_indices[pos]
                            d_id = df2_id_vals[pos]
                            cd = avail_descs[avail_positions.index(pos)]
                            score = token_ratio(item_clean, cd)
                            top_candidates.append((score, df2_idx, d_id, df2_desc_col_vals[pos], cd))
                        top_candidates.sort(key=lambda x: x[0], reverse=True)
                        top_candidates = top_candidates[:TOP_K]
                        if top_candidates:
                            token_best_score = top_candidates[0][0]
                            token_best_id = top_candidates[0][2]
                            token_best_idx = top_candidates[0][1]

                    # ---------------------------------------------------------
                    # OPTIMIZATION 3: Run expensive LCS only on the top-K
                    # candidates from the fast token pass above.
                    # ---------------------------------------------------------
                    for _, df2_idx, d_id, _, desc_clean in top_candidates:
                        if df2_idx in used_indices_df2:
                            continue
                        score = lcs_score_normalized(item_clean, desc_clean, lcs_norm_method)
                        if score > lcs_best_score:
                            lcs_best_score = score
                            lcs_best_id = d_id if table2_id_col != "[None]" else ""
                            lcs_best_idx = df2_idx

                token_valid = token_best_score >= min_token_score and token_best_idx is not None
                lcs_valid = lcs_best_score >= min_lcs_score and lcs_best_idx is not None

                if token_valid and lcs_valid:
                    if abs(token_best_score - lcs_best_score) < best_margin:
                        desc_match_method = tie_breaker
                    else:
                        desc_match_method = "Token" if token_best_score > lcs_best_score else "LCS"
                elif token_valid:
                    desc_match_method = "Token"
                elif lcs_valid:
                    desc_match_method = "LCS"
                else:
                    desc_match_method = "Token" if token_best_score > lcs_best_score else "LCS"

                if desc_match_method == "Token" and token_best_idx is not None:
                    best_id = token_best_id
                    best_idx = token_best_idx
                    best_score = token_best_score
                    match_method = "Token Match"
                elif lcs_best_idx is not None:
                    best_id = lcs_best_id
                    best_idx = lcs_best_idx
                    best_score = lcs_best_score
                    match_method = "LCS Match"
                elif token_best_idx is not None:
                    best_id = token_best_id
                    best_idx = token_best_idx
                    best_score = token_best_score
                    match_method = "Token Match"

                if best_idx is not None and best_score >= min_token_score:
                    best_desc = df2.iloc[df2_indices.index(best_idx) if best_idx in df2_indices else best_idx][table2_desc_col]
                    used_indices_df2.add(best_idx)
                    if best_id:
                        used_ids_df2.add(best_id)
                elif best_idx is not None:
                    best_idx = None
                    best_score = 0.0
                    best_desc = ""
                    best_id = ""
                    match_method = ""

            if best_idx is None or best_desc == "" or pd.isna(best_desc):
                best_score = 0.0
                best_desc = ""
                best_id = ""
                best_idx = None

            if best_score > 0:
                if match_method == "ID Match":
                    remarks = f"Reconciled based on {table1_id_col}"
                elif match_method == "Tag Match":
                    remarks = f"Reconciled based on {table1_tag_col}"
                elif match_method in ["Token Match", "LCS Match"]:
                    remarks = f"Reconciled based on {table1_desc_col}"
                else:
                    remarks = "Reconciled"
            else:
                remarks = "Not Reconciled"

            results.append({
                "table1_id_col": row1[table1_id_col] if table1_id_col != "[None]" else "",
                "table1_desc_col": row1[table1_desc_col],
                "table1_tag_col": row1[table1_tag_col] if table1_tag_col != "[None]" else "",
                "table2_id_col": best_id,
                "table2_desc_col": best_desc,
                "table2_tag_col": df2.loc[best_idx, table2_tag_col] if best_idx is not None and table2_tag_col != "[None]" else "",
                "Best Match ID": best_id,
                "Best Match Description": best_desc,
                "Best Match Score": round(float(best_score), 2),
                "Match Method": match_method,
                "Remarks": remarks,
                "matched_idx": best_idx,
                # CHANGE 3: Capture original PV serial number (1-based row position in source PV file)
                "pv_original_serial": i,
            })

            if progress_bar and total > 0:
                progress_bar.progress(i / total)

            if time_status and i >= 5:
                elapsed_time = time.time() - start_time
                avg_time_per_row = elapsed_time / i
                remaining_rows = total - i
                estimated_remaining_time = avg_time_per_row * remaining_rows

                minutes = int(estimated_remaining_time // 60)
                seconds = int(estimated_remaining_time % 60)

                if minutes > 0:
                    tat_text = f"⏳ Estimated Time Remaining: {minutes}m {seconds}s ({i}/{total} rows processed)"
                else:
                    tat_text = f"⏳ Estimated Time Remaining: {seconds}s ({i}/{total} rows processed)"

                time_status.info(tat_text)

        if time_status:
            time_status.success("✅ Processing Complete!")

        result_df = pd.DataFrame(results)

        result_df.reset_index(drop=True, inplace=True)
        result_df.index += 1
        # CHANGE 2: Renamed generated serialization column from "Serial No" to "Unique Number"
        result_df.insert(0, "Unique Number", result_df.index)

        # CHANGE 3: Build PV→FAR original serial V-lookup mapping
        # For output1: PV Original Serial Number is pv_original_serial; FAR Original Serial Number is matched_idx+1
        far_original_serial_list = []
        for _, row in result_df.iterrows():
            m_idx = row["matched_idx"]
            if m_idx is not None and row["Best Match Score"] > 0:
                # matched_idx is the pandas df2 index (0-based from read_excel), so +1 = 1-based row number
                far_original_serial_list.append(m_idx + 1)
            else:
                far_original_serial_list.append("")

        # CHANGE 3: Build reverse lookup dict: df2 index → PV original serial number (for output2)
        idx2_to_pv_serial = {}
        for _, row in result_df.iterrows():
            m_idx = row["matched_idx"]
            if m_idx is not None and row["Best Match Score"] > 0:
                idx2_to_pv_serial[m_idx] = row["pv_original_serial"]

        # CHANGE 2: Use "Unique Number" instead of "Serial No" throughout output1
        output1_data = {"Unique Number": result_df["Unique Number"]}

        # CHANGE 3: Insert PV and FAR original serial numbers right after Unique Number
        output1_data["PV Original Serial Number"] = result_df["pv_original_serial"].values
        output1_data["FAR Original Serial Number"] = far_original_serial_list

        if table1_id_col != "[None]" and "table1_id_col" in result_df.columns:
            output1_data[f"PV Data - {table1_id_col}"] = result_df["table1_id_col"]
        if "table1_desc_col" in result_df.columns:
            output1_data[f"PV Data - {table1_desc_col}"] = result_df["table1_desc_col"]
        if table1_tag_col != "[None]" and "table1_tag_col" in result_df.columns:
            output1_data[f"PV Data - {table1_tag_col}"] = result_df["table1_tag_col"]
        if table2_id_col != "[None]" and "table2_id_col" in result_df.columns:
            output1_data[f"FAR Data - {table2_id_col}"] = result_df["table2_id_col"]
        if "table2_desc_col" in result_df.columns:
            output1_data[f"FAR Data - {table2_desc_col}"] = result_df["table2_desc_col"]
        if table2_tag_col != "[None]" and "table2_tag_col" in result_df.columns:
            output1_data[f"FAR Data - {table2_tag_col}"] = result_df["table2_tag_col"]
        output1_data["Best Match Score"] = result_df["Best Match Score"]
        output1_data["Remarks"] = result_df["Remarks"]
        output1_df = pd.DataFrame(output1_data)

        idx2_to_result = {}
        for _, row in result_df.iterrows():
            if row["matched_idx"] is not None and row["Best Match Score"] > 0:
                idx2_to_result[row["matched_idx"]] = row

        output2_rows = []
        for idx2, row2 in df2.iterrows():
            file2_id = str(row2[table2_id_col]) if table2_id_col != "[None]" and pd.notna(row2[table2_id_col]) else ""
            file2_desc = row2[table2_desc_col]
            file2_tag = row2[table2_tag_col] if table2_tag_col != "[None]" else ""

            # CHANGE 2: Renamed "Serial No" to "Unique Number" in output2 as well
            output2_row = {"Unique Number": idx2 + 1}

            # CHANGE 3: FAR Original Serial Number = idx2 + 1 (1-based position in original FAR file)
            #           PV Original Serial Number = looked up from reverse mapping (pure V-lookup, no re-matching)
            output2_row["FAR Original Serial Number"] = idx2 + 1
            output2_row["PV Original Serial Number"] = idx2_to_pv_serial.get(idx2, "")

            if table2_id_col != "[None]":
                output2_row[f"FAR Data - {table2_id_col}"] = file2_id
            output2_row[f"FAR Data - {table2_desc_col}"] = file2_desc
            if table2_tag_col != "[None]":
                output2_row[f"FAR Data - {table2_tag_col}"] = file2_tag

            if idx2 in idx2_to_result:
                match_row = idx2_to_result[idx2]
                if table1_id_col != "[None]":
                    output2_row[f"PV Data - {table1_id_col}"] = match_row["table1_id_col"]
                output2_row[f"PV Data - {table1_desc_col}"] = match_row["table1_desc_col"]
                if table1_tag_col != "[None]":
                    output2_row[f"PV Data - {table1_tag_col}"] = match_row["table1_tag_col"]
                output2_row["Best Match Score"] = match_row["Best Match Score"]
                original_remarks = match_row["Remarks"]
                if "Reconciled based on" in original_remarks:
                    if table1_id_col != "[None]" and table1_id_col in original_remarks:
                        output2_row["Remarks"] = f"Reconciled based on {table2_id_col}"
                    elif table1_tag_col != "[None]" and table1_tag_col in original_remarks:
                        output2_row["Remarks"] = f"Reconciled based on {table2_tag_col}"
                    elif table1_desc_col in original_remarks:
                        output2_row["Remarks"] = f"Reconciled based on {table2_desc_col}"
                    else:
                        output2_row["Remarks"] = original_remarks
                else:
                    output2_row["Remarks"] = original_remarks
            else:
                if table1_id_col != "[None]":
                    output2_row[f"PV Data - {table1_id_col}"] = ""
                output2_row[f"PV Data - {table1_desc_col}"] = ""
                if table1_tag_col != "[None]":
                    output2_row[f"PV Data - {table1_tag_col}"] = ""
                output2_row["Best Match Score"] = 0.0
                output2_row["Remarks"] = "Not Reconciled"

            output2_rows.append(output2_row)

        output2_df = pd.DataFrame(output2_rows)

        if apply_filter and score_threshold > 0:
            output1_df = output1_df[output1_df["Best Match Score"] >= score_threshold]
            output2_df = output2_df[output2_df["Best Match Score"] >= score_threshold]

        st.session_state['output1_df'] = output1_df
        st.session_state['output2_df'] = output2_df
        st.session_state['file1_name'] = file1_name
        st.session_state['file2_name'] = file2_name
        st.session_state['table1_id_col'] = table1_id_col
        st.session_state['table2_id_col'] = table2_id_col
        st.session_state['table1_tag_col'] = table1_tag_col
        st.session_state['table2_tag_col'] = table2_tag_col
        st.session_state['table1_desc_col'] = table1_desc_col
        st.session_state['table2_desc_col'] = table2_desc_col
        st.session_state['df1'] = df1
        st.session_state['df2'] = df2
        st.session_state['outputs_generated'] = True

    if st.session_state.get('outputs_generated', False):
        output1_df = st.session_state['output1_df']
        output2_df = st.session_state['output2_df']
        file1_name = st.session_state['file1_name']
        file2_name = st.session_state['file2_name']
        table1_id_col = st.session_state['table1_id_col']
        table2_id_col = st.session_state['table2_id_col']
        table1_tag_col = st.session_state['table1_tag_col']
        table2_tag_col = st.session_state['table2_tag_col']
        table1_desc_col = st.session_state['table1_desc_col']
        table2_desc_col = st.session_state['table2_desc_col']

        st.markdown("---")
        st.markdown("## 📊 Generated Outputs")

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Output 1 Total Rows", len(output1_df))
        with col2:
            reconciled_1 = len(output1_df[output1_df["Remarks"].str.contains("Reconciled based on", na=False)])
            st.metric("Output 1 Reconciled", reconciled_1)
        with col3:
            st.metric("Output 2 Total Rows", len(output2_df))
        with col4:
            reconciled_2 = len(output2_df[output2_df["Remarks"].str.contains("Reconciled based on", na=False)])
            st.metric("Output 2 Reconciled", reconciled_2)

        st.markdown("### 🟢 Output 1: Physical Verification Data → Asset Register Data")
        st.info(f"Total Rows: {len(output1_df)}")
        st.dataframe(output1_df, use_container_width=True)
        st.markdown("### 🟠 Output 2: Asset Register Data → Physical Verification Data")
        st.info(f"Total Rows: {len(output2_df)}")
        st.dataframe(output2_df, use_container_width=True)

        st.markdown("---")
        st.markdown("### 📥 Download Excel Files")

        df1_stored = st.session_state.get('df1')
        df2_stored = st.session_state.get('df2')
        pv_item_counts = df1_stored[table1_desc_col].value_counts() if df1_stored is not None else None
        far_item_counts = df2_stored[table2_desc_col].value_counts() if df2_stored is not None else None

        col1, col2, col3 = st.columns(3)

        with col1:
            output1_excel = io.BytesIO()
            with pd.ExcelWriter(output1_excel, engine='openpyxl') as writer:
                create_summary_sheet_pv_to_far(writer, output1_df, "Summary", file1_name, file2_name,
                                    table1_id_col, table2_id_col, table1_tag_col, table2_tag_col,
                                    table1_desc_col, table2_desc_col,
                                    pv_item_counts=pv_item_counts, far_item_counts=far_item_counts)
                output1_df.to_excel(writer, index=False, sheet_name="Output")
                workbook = writer.book
                workbook.move_sheet("Summary", offset=-1)
            st.download_button("⬇️ PV to FAR Output", output1_excel.getvalue(),
                              file_name="Physical_Verification_to_Asset_Register.xlsx",
                              mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                              key="download_output1")

        with col2:
            output2_excel = io.BytesIO()
            with pd.ExcelWriter(output2_excel, engine='openpyxl') as writer:
                create_summary_sheet_far_to_pv(writer, output2_df, "Summary", file1_name, file2_name,
                                    table1_id_col, table2_id_col, table1_tag_col, table2_tag_col,
                                    table1_desc_col, table2_desc_col,
                                    far_item_counts=far_item_counts, pv_item_counts=pv_item_counts)
                output2_df.to_excel(writer, index=False, sheet_name="Output")
                workbook = writer.book
                workbook.move_sheet("Summary", offset=-1)
            st.download_button("⬇️ FAR to PV Output", output2_excel.getvalue(),
                              file_name="Asset_Register_to_Physical_Verification.xlsx",
                              mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                              key="download_output2")

        with col3:
            combined_excel = io.BytesIO()
            with pd.ExcelWriter(combined_excel, engine='openpyxl') as writer:
                create_summary_sheet_pv_to_far(writer, output1_df, "PV to FAR Summary", file1_name, file2_name,
                                    table1_id_col, table2_id_col, table1_tag_col, table2_tag_col,
                                    table1_desc_col, table2_desc_col,
                                    pv_item_counts=pv_item_counts, far_item_counts=far_item_counts)
                create_summary_sheet_far_to_pv(writer, output2_df, "FAR to PV Summary", file1_name, file2_name,
                                    table1_id_col, table2_id_col, table1_tag_col, table2_tag_col,
                                    table1_desc_col, table2_desc_col,
                                    far_item_counts=far_item_counts, pv_item_counts=pv_item_counts)
                output1_df.to_excel(writer, index=False, sheet_name="PV_to_Asset_Register")
                output2_df.to_excel(writer, index=False, sheet_name="Asset_Register_to_PV")
                workbook = writer.book
                workbook.move_sheet("PV to FAR Summary", offset=-3)
                workbook.move_sheet("FAR to PV Summary", offset=-2)
            st.download_button("⬇️ Combined Output",
                              combined_excel.getvalue(), file_name="Reconciliation_Combined.xlsx",
                              mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                              key="download_combined")

else:
    st.info("📤 Upload both files to start the reconciliation process.")
