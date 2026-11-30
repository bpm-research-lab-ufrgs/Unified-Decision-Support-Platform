import streamlit as st
import tempfile
from io import BytesIO
import os
import time
import datetime
import pandas as pd
import requests as requests

LAST_AUDIT_LOG = ""


CROSSREF_AVAILABLE_FIELDS = {
    'Author': 'author',
    'Title': 'title',
    'Abstract': 'abstract',
    'Language': 'language',
    'Article References': 'reference',
    'Times Cited': 'is-referenced-by-count',
    'Publication Year': 'created',
    'DOI': 'DOI',
    'Publisher': 'publisher'
}

reference_fields = ["DOI", "article-title", "author"]

def show():
    st.set_page_config(page_title="Data Preparation", page_icon="🔎")
    st.title("Data Preparation")

    operation_label = st.radio(
        "Choose an operation",
        list(OPERATIONS.keys())
    )

    uploaded_file = st.file_uploader(
        "Upload the Excel file you want to process (.xlsx)",
        type=["xlsx"]
    )

    citation_field = None
    if operation_label == "Fill ONE missing column":
        citation_field = st.selectbox(
            "Column to complete",
            list(CROSSREF_AVAILABLE_FIELDS.keys())
        )

    run = st.button("Run")

    if run:

        if uploaded_file is None:
            st.warning("Please upload an Excel file first.")
            st.stop()

        with tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx") as tmp_in:
            tmp_in.write(uploaded_file.getbuffer())
            input_path = tmp_in.name

        tmp_out = tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx")
        output_path = tmp_out.name
        tmp_out.close()            

        t_op_start = time.time()
        try:
            if operation_label == "Fill ONE missing column":
                fill_missing_field(input_path, citation_field, output_path)
            else:
                fill_missing_fields(input_path, output_path)

            op_dur = time.time() - t_op_start
            with open(output_path, "rb") as f:
                result_bytes = f.read()

            st.success(f"Processing finished in {op_dur:.2f} s ({op_dur/60.0:.2f} min)! Download the file and audit log below.")
            dl_col1, dl_col2 = st.columns(2)
            with dl_col1:
                st.download_button(
                    label="Download processed Excel file",
                    data=result_bytes,
                    file_name="processed.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    width="stretch",
                )
            with dl_col2:
                if LAST_AUDIT_LOG:
                    st.download_button(
                        label="Download Split-Timing Audit Log (.log)",
                        data=LAST_AUDIT_LOG.encode("utf-8"),
                        file_name="asano_execution_audit.log",
                        mime="text/plain",
                        width="stretch",
                    )

        except Exception as e:
            st.error(f"Error during processing: {e}")

        finally:
            for path in (input_path, output_path):
                try:
                    os.remove(path)
                except OSError:
                    pass

def get_field_from_api(crossref_field, search_term):
    url = "https://api.crossref.org/works/" + search_term
    try:
        response = requests.get(url,timeout=10)
        response.raise_for_status()
        data = response.json()
        items = data['message']
        if items:
            
            return items[crossref_field]
    except requests.RequestException:
        return None        


def parse_article_references(article, references):
    references_line = ""
    for reference in references:
        reference_text = ""
        if reference_fields[1] in reference:
            reference_text = reference[reference_fields[1]] + "; "
        elif reference_fields[0] in reference:
            try:
                title = get_field_from_api('title', reference[reference_fields[0]])
                if title:
                    reference_text = title[0] + "; "
            except Exception:
                reference_text = reference[reference_fields[0]] + "; "
        elif "unstructured" in reference:
            reference_text = reference['unstructured'] + "; "
        else:
            error_articles(article, reference)
            continue
        references_line = references_line + reference_text 
    return references_line

def parse_year(date):
    return date['date-parts'][0][0]

def parse_field_value(crossref_field, field_value, citation_field, article):
    if crossref_field == "title":
        field_value = field_value[0]
    if crossref_field == "reference":
        if citation_field == 'Article References':
            field_value = parse_article_references(article, field_value)
    if crossref_field == "created":
        field_value = parse_year(field_value)
    return field_value

def fill_missing_field(excel_path, citation_field, output_path):
    global LAST_AUDIT_LOG
    t0 = time.time()
    df = pd.read_excel(excel_path)
    total_records = len(df)
    missing_before = int(df[citation_field].isna().sum()) if citation_field in df.columns else total_records
    try:
        df = process_each_field(citation_field, df)
        missing_after = int(df[citation_field].isna().sum()) if citation_field in df.columns else total_records
        filled_cnt = missing_before - missing_after
        status = "Success"
    except Exception as e:
        print(f"Unexpected error while processing field {citation_field}: {e}")
        filled_cnt = 0
        status = f"Error: {e}"
    dur = time.time() - t0
    df.to_excel(output_path, index=False)
    print(f"Output saved to {output_path}")

    LAST_AUDIT_LOG = "\n".join([
        "=" * 80,
        "ASANO ET AL. (2026) DATA PREPARATION AUDIT — SINGLE FIELD EXECUTION",
        "=" * 80,
        f"Execution Timestamp   : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Input Dataset         : {excel_path}",
        f"Evaluated Records     : {total_records:,}",
        f"Target Column         : {citation_field} (Crossref: {CROSSREF_AVAILABLE_FIELDS.get(citation_field)})",
        f"Initial Missing Count : {missing_before:,}",
        f"Successfully Filled   : {filled_cnt:,} ({(filled_cnt/max(1, missing_before)*100):.1f}%)",
        f"Wall-Clock Duration   : {dur:.2f} s ({dur/60.0:.2f} min)",
        f"Throughput            : {total_records/max(0.001, dur):.2f} rec/s ({total_records/max(0.001, dur)*3600.0:.1f} rec/h)",
        f"Execution Status      : {status}",
        "=" * 80,
    ])
    return df

def fill_missing_fields(excel_path, output_path):
    global LAST_AUDIT_LOG
    t0 = time.time()
    df = pd.read_excel(excel_path)
    total_records = len(df)
    col_rows = []

    for key in CROSSREF_AVAILABLE_FIELDS:
        t_col0 = time.time()
        missing_before = int(df[key].isna().sum()) if key in df.columns else total_records
        try:
            df = process_each_field(key, df)
            missing_after = int(df[key].isna().sum()) if key in df.columns else total_records
            filled_cnt = missing_before - missing_after
            status = "Success"
        except Exception as e:
            print(f"Unexpected error while processing fields: {e}")
            filled_cnt = 0
            status = f"Error: {e}"

        t_col_dur = time.time() - t_col0
        fill_pct = (filled_cnt / max(1, missing_before)) * 100.0
        col_rows.append({
            "col": key,
            "missing": missing_before,
            "filled": filled_cnt,
            "dur": t_col_dur,
            "pct": fill_pct,
            "status": status,
        })
        df.to_excel(output_path, index=False)
        print(f"Output saved to {output_path} (Column '{key}' finished in {t_col_dur:.2f}s)")

    total_dur = time.time() - t0
    lines = [
        "=" * 88,
        "ASANO ET AL. (2026) DATA PREPARATION AUDIT — ALL 9 FIELDS SEQUENTIAL RUN",
        "=" * 88,
        f"Execution Timestamp   : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Input Dataset         : {excel_path}",
        f"Total Records         : {total_records:,}",
        f"Total Wall-Clock Time : {total_dur:.2f} s ({total_dur/60.0:.2f} min / {total_dur/3600.0:.2f} h)",
        f"Effective Throughput  : {total_records/max(0.001, total_dur):.3f} records/s ({total_records/max(0.001, total_dur)*3600.0:.1f} records/h)",
        "-" * 88,
        f"{'Column Name':<22} | {'Initial Missing':>16} | {'Filled':>8} | {'Fill Rate (%)':>14} | {'Duration (s)':>14} | {'Status'}",
        "-" * 88,
    ]
    for cr in col_rows:
        lines.append(f"{cr['col']:<22} | {cr['missing']:>16,} | {cr['filled']:>8,} | {cr['pct']:>13.1f}% | {cr['dur']:>14.2f} | {cr['status']}")
    lines.append("=" * 88)

    LAST_AUDIT_LOG = "\n".join(lines)
    return df

def process_each_field(citation_field, df):
    
    crossref_field = CROSSREF_AVAILABLE_FIELDS[citation_field]
    for index, citation in df.iterrows():
        if pd.isna(citation[citation_field]) or str(citation[citation_field]).strip() == '':
            if crossref_field == "DOI":
                search_term = citation["Title"]
            else:
                search_term = citation['DOI']
            try:
                
                field_value = get_field_from_api(crossref_field, search_term)
                if field_value:
                    field_value = parse_field_value(crossref_field, field_value, citation_field, citation["Title"])
                    df.at[index, citation_field] = field_value
                    print(f" → Found %s: {field_value}", citation_field)
                    field_value = None
            except Exception as e:
                print(f"Unable to get data from API: {e}")
            finally:
                continue
                
    return df

def error_articles(article_name, reference):
    with open(
        "biliographic_analysis_on_indicators/data_preparation/outputs/error.txt",
        "a",
        encoding="utf-8"
    ) as f:
        f.write(article_name + "\n")
        if isinstance(reference, dict):
            f.write(json.dumps(reference, ensure_ascii=False) + "\n")
        else:
            f.write(str(reference) + "\n")

OPERATIONS = {
    "Fill ONE missing column"  : fill_missing_field,
    "Fill ALL missing columns" : fill_missing_fields
}
    










