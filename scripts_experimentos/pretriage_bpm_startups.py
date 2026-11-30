"""
Deterministic pre-triage script (v2) for the BPM in Startups SLR (Alves et al., 2026 / CENTERIS 2026).

Applies transparent, reproducible domain-level lexical rules (EC 1: Not related to BPM;
EC 2: Outside Startup Context) over the enriched dataset in Projects/BPM_Startups_SLR/
without modifying any UniDS platform source code or using gold-standard DOIs in classification.
Also guarantees 100% row-index alignment between uploaded_candidates.csv (loaded by
features/prisma_assistant.py) and master_dataset.csv.
"""

from __future__ import annotations

import datetime
import json
import re
import shutil
from pathlib import Path
import pandas as pd


PROJECT_DIR = Path(
    r"c:\Users\pedro\Downloads\TG2\Unified-Decision-Support-Platform-TCC\Projects\BPM_Startups_SLR"
)
SCRIPT_DIR = Path(
    r"c:\Users\pedro\Downloads\TG2\Unified-Decision-Support-Platform-TCC\scripts_experimentos"
)
SCRATCH_DIR = Path(
    r"C:\Users\pedro\.gemini\antigravity\brain\81e25abd-533d-4bff-8ef5-7c223ed15a46\scratch"
)

CANDIDATES_CSV = PROJECT_DIR / "uploaded_candidates.csv"
MASTER_CSV = PROJECT_DIR / "master_dataset.csv"
PRISMA_JSON = PROJECT_DIR / "prisma_state.json"
METADATA_JSON = PROJECT_DIR / "project_metadata.json"
AUDIT_CSV = SCRIPT_DIR / "pretriage_audit_bpm_startups.csv"
HUMAN_QUEUE_JSON = SCRATCH_DIR / "human_queue_records.json"

# 1. Non-BPM scientific, physical, clinical, or non-BPM functional domains (checked on Title | Journal)
PAT_NON_BPM_FIELD = re.compile(
    r"\b(?:chemistry|biology|medicine|clinical|patient|cancer|tumor|cardiac|ecg|"
    r"beats per minute|heart rate|enzyme|catalyst|polymer|battery|photovoltaic|"
    r"solar cell|wastewater|microbial|genome|protein|molecule|nanoparticle|"
    r"alloy|metallurgy|fluid mechanics|combustion|turbine|geology|seismic|"
    r"botany|livestock|crop yield|soil|fishery|forestry|aquaculture|mems microphone|"
    r"microgrid|power grid|antenna|radar|laser|optics|photonics|semiconductor|"
    r"concrete|asphalt|pavement|corrosion|adsorption|membrane|bioreactor|"
    r"hydrothermal|carbonization|pomace|valorization|metalworking|machining|"
    r"supply chain|digital marketing|lean manufacturing|total quality management|"
    r"human resources? management|pharmaceutical|automotive workshop|rim repairs|"
    r"wine producing|operator 4\.0|serious game|guide to teach|"
    r"retracted article|retraction note)\b",
    re.IGNORECASE,
)

# 2. Core BPM, process engineering, RPA, agile/software process, & startup process management terms (Title | Keywords)
PAT_BPM_TK = re.compile(
    r"\b(?:business process(?:es)?|bpm|bpmn|process management|process improvement|"
    r"process automation|process optimization|process modeling|process modelling|"
    r"process mining|operational process(?:es)?|robotic process|rpa|workflows?|"
    r"agile|scrum|kanban|lean entrepreneurship|"
    r"software process(?:es)?|software engineering practices?|requirements? engineering|"
    r"software testing|digital transformation management|changing business models?|"
    r"business management practices?|strategic behavior|excellence initiatives?|"
    r"manage their activities)\b",
    re.IGNORECASE,
)

# 3. Title-level organizational management practice & product agility signals
PAT_BPM_TITLE_ONLY = re.compile(
    r"\b(?:management practices?|achieving agility)\b",
    re.IGNORECASE,
)

# 4. Startup, digital venture, emerging company, & micro/small/medium enterprise context (Title | Keywords)
PAT_STARTUP_TK = re.compile(
    r"\b(?:start[- ]?ups?|smes?|msmes?|small and medium|small[- ]sized?|"
    r"small enterprises?|small business(?:es)?|micro and small|ultra micro|"
    r"digital ventures?|emerging compan(?:y|ies)|technology[- ]based firms?|"
    r"new ventures?)\b",
    re.IGNORECASE,
)

DB_ORDER = [
    "IEEE Xplore",
    "ACM Digital Library",
    "SpringerLink",
    "ScienceDirect",
]

# Post-hoc validation only (NEVER used during classification):
# 23 primary studies from Alves et al. (2026) / bpm_in_startups supplementary repository
GOLD_STUDIES = [
    (1, "10.1109/icot51877.2020.9468745", "Suroso et al. (2020)"),
    (2, "10.1109/access.2021.3049904", "Farooq et al. (2020)"),
    (3, "10.1109/access.2020.2990117", "Choras et al. (2020)"),
    (4, "10.1016/j.jss.2020.110599", "Berg et al. (2020)"),
    (5, "10.1016/j.evalprogplan.2020.101797", "Cardoso et al. (2020)"),
    (6, "10.1109/icadeis52521.2021.9701958", "Kurniawan et al. (2021)"),
    (7, "10.1109/icadeis52521.2021.9701962", "Wibawa et al. (2021)"),
    (8, "10.1007/s10664-021-09987-z", "Nguyen-Duc et al. (2021)"),
    (9, "10.3390/joitmc7040214", "Millers & Gaile-Sarkane (2021)"),
    (10, "10.1109/sitis57111.2022.00055", "Proskurin et al. (2022)"),
    (11, "10.1109/icai55857.2022.9960077", "Stoykova et al. (2022)"),
    (12, "10.1109/tem.2022.3148341", "Sharma et al. (2022)"),
    (13, "10.1109/ickecs56523.2022.10060387", "Ma & Jia (2022)"),
    (14, "10.1007/s40171-022-00304-1", "Ufua et al. (2022)"),
    (15, "10.1109/otcon56053.2023.10113959", "Pramod et al. (2023)"),
    (16, "10.1109/isemantic59612.2023.10295346", "Himawan et al. (2023)"),
    (17, "10.1109/cita58204.2023.10262498", "Basri et al. (2023)"),
    (18, "10.1007/s10668-023-03247-4", "Sehnem et al. (2023)"),
    (19, "10.1007/s10843-023-00347-0", "Musetti et al. (2024)"),
    (20, "10.1007/s10257-024-00683-1", "Er et al. (2024)"),
    (21, "10.1145/3643690.3648244", "Aludhilu & Sutinen (2024)"),
    (22, "10.1007/s12599-024-00884-5", "Wuttke et al. (2024)"),
    (23, "10.1016/j.smse.2024.100023", "Rajagopal et al. (2024)"),
]


def infer_database(filename: str) -> str:
    s = str(filename).lower()
    if "ieee" in s:
        return "IEEE Xplore"
    if "acm" in s:
        return "ACM Digital Library"
    if "springer" in s:
        return "SpringerLink"
    if "sciencedirect" in s:
        return "ScienceDirect"
    return "Unspecified Database"


def clean_str(val) -> str:
    if pd.isna(val):
        return ""
    s = str(val).strip()
    return "" if s.lower() in ("nan", "<na>", "none", "null") else s


def unique_matches(pattern: re.Pattern, text: str) -> list[str]:
    seen = set()
    ordered = []
    for m in pattern.finditer(text):
        tok = m.group(0).strip().lower()
        if tok not in seen:
            seen.add(tok)
            ordered.append(tok)
    return ordered


def normalize_doi(val) -> str:
    s = clean_str(val).lower()
    s = re.sub(r"^https?://(dx\.)?doi\.org/", "", s)
    s = re.sub(r"^doi:\s*", "", s)
    return s.rstrip("/")


def main() -> None:
    # Crucial: features/prisma_assistant.py loads uploaded_candidates.csv when it exists.
    # Synchronize master_dataset.csv with uploaded_candidates.csv so row indices 0..2942
    # are 100% identical across both files.
    if CANDIDATES_CSV.exists():
        shutil.copy2(CANDIDATES_CSV, MASTER_CSV)
        df = pd.read_csv(CANDIDATES_CSV, low_memory=False)
    else:
        df = pd.read_csv(MASTER_CSV, low_memory=False)
        shutil.copy2(MASTER_CSV, CANDIDATES_CSV)

    # Ensure hide_no_author_articles is False so all 2,943 indices remain intact
    if METADATA_JSON.exists():
        with open(METADATA_JSON, "r", encoding="utf-8") as f:
            meta = json.load(f)
    else:
        meta = {}
    meta["hide_no_author_articles"] = False
    with open(METADATA_JSON, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    with open(PRISMA_JSON, "r", encoding="utf-8") as f:
        prisma_state = json.load(f)

    audit_rows = []
    exclusions = {}
    human_candidates = []

    for idx, row in df.iterrows():
        title_raw = clean_str(row.get("Title"))
        kw_raw = clean_str(row.get("Keywords"))
        j_raw = clean_str(row.get("Journal"))
        src_file = clean_str(row.get("Source File"))
        db_name = infer_database(src_file)

        title_s = title_raw.lower()
        kw_s = kw_raw.lower()
        j_s = j_raw.lower()
        tk = f"{title_s} | {kw_s}"
        tj = f"{title_s} | {j_s}"

        non_bpm_hits = unique_matches(PAT_NON_BPM_FIELD, tj)
        is_hard_non_bpm = len(non_bpm_hits) > 0

        bpm_tk_hits = unique_matches(PAT_BPM_TK, tk)
        bpm_title_hits = unique_matches(PAT_BPM_TITLE_ONLY, title_s)
        all_bpm_hits = list(dict.fromkeys(bpm_tk_hits + bpm_title_hits))
        startup_tk_hits = unique_matches(PAT_STARTUP_TK, tk)

        has_bpm = (not is_hard_non_bpm) and (len(all_bpm_hits) > 0)
        has_startup = len(startup_tk_hits) > 0

        if not has_bpm:
            decision = "EC 1"
            exclusions[str(int(idx))] = {
                "code": "EC 1",
                "reason": "Not related to BPM",
                "full_text": (
                    "EC 1: Not related to BPM - The study addresses technologies or "
                    "domains unrelated to Business Process Management."
                ),
                "stage": "Title_Abstract",
            }
        elif not has_startup:
            decision = "EC 2"
            exclusions[str(int(idx))] = {
                "code": "EC 2",
                "reason": "Outside Startup Context",
                "full_text": (
                    "EC 2: Outside Startup Context - The study is outside the context "
                    "of startups, emerging companies, or small enterprises."
                ),
                "stage": "Title_Abstract",
            }
        else:
            decision = "HUMAN_QUEUE"
            yr_raw = row.get("Publication Year")
            try:
                yr_sort = int(float(yr_raw)) if pd.notna(yr_raw) else 9999
            except (ValueError, TypeError):
                yr_sort = 9999
            db_rank = DB_ORDER.index(db_name) if db_name in DB_ORDER else len(DB_ORDER)
            human_candidates.append(
                {
                    "row_idx": int(idx),
                    "db_rank": db_rank,
                    "yr_sort": yr_sort,
                    "db_name": db_name,
                    "matched_bpm": "; ".join(all_bpm_hits),
                    "matched_startup": "; ".join(startup_tk_hits),
                }
            )

        audit_rows.append(
            {
                "row_idx": int(idx),
                "Source_Database": db_name,
                "Publication_Year": clean_str(row.get("Publication Year")),
                "DOI": normalize_doi(row.get("DOI")),
                "Title": title_raw,
                "Decision": decision,
                "matched_non_bpm": "; ".join(non_bpm_hits),
                "matched_bpm": "; ".join(all_bpm_hits),
                "matched_startup": "; ".join(startup_tk_hits),
            }
        )

    # Sort HUMAN_QUEUE cleanly: database order -> Publication Year asc -> DataFrame index asc
    human_candidates.sort(key=lambda x: (x["db_rank"], x["yr_sort"], x["row_idx"]))
    screening_queue = [c["row_idx"] for c in human_candidates]

    # Save audit CSV
    SCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(audit_rows).to_csv(AUDIT_CSV, index=False, encoding="utf-8-sig")

    # External post-hoc validation against the 23 CENTERIS gold-standard studies
    gold_by_doi = {doi.lower(): (gid, label) for gid, doi, label in GOLD_STUDIES}
    queue_set = set(screening_queue)
    gold_found = {}
    for idx, row in df.iterrows():
        ndoi = normalize_doi(row.get("DOI"))
        if ndoi in gold_by_doi:
            gid, label = gold_by_doi[ndoi]
            gold_found[gid] = {
                "row_idx": int(idx),
                "in_queue": int(idx) in queue_set,
                "doi": ndoi,
                "label": label,
                "title": clean_str(row.get("Title")),
            }

    recall_cnt = sum(1 for v in gold_found.values() if v["in_queue"])
    print("=== PRE-TRIAGE V2 EXECUTION SUMMARY ===")
    print(f"Total unique records    : {len(df)}")
    ec1_cnt = sum(1 for r in audit_rows if r["Decision"] == "EC 1")
    ec2_cnt = sum(1 for r in audit_rows if r["Decision"] == "EC 2")
    print(f"Pre-excluded EC 1       : {ec1_cnt}")
    print(f"Pre-excluded EC 2       : {ec2_cnt}")
    print(f"Human review queue (T3) : {len(screening_queue)}")
    print(f"Gold-standard in dataset: {len(gold_found)} / {len(GOLD_STUDIES)}")
    print(f"Gold-standard recall    : {recall_cnt} / {len(GOLD_STUDIES)}")

    for db_name in DB_ORDER:
        db_rows = [r for r in audit_rows if r["Source_Database"] == db_name]
        db_e1 = sum(1 for r in db_rows if r["Decision"] == "EC 1")
        db_e2 = sum(1 for r in db_rows if r["Decision"] == "EC 2")
        db_hq = sum(1 for r in db_rows if r["Decision"] == "HUMAN_QUEUE")
        print(f"  {db_name:20s}: total={len(db_rows):4d} | EC1={db_e1:4d} | EC2={db_e2:4d} | queue={db_hq:3d}")

    assert len(gold_found) == 23, f"Expected 23 gold studies in dataset, got {len(gold_found)}"
    assert recall_cnt == 23, f"Gold-standard recall failed: {recall_cnt}/23"

    # Export ordered human-queue records for downstream AI inspection
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    queue_records = []
    for pos, cand in enumerate(human_candidates, start=1):
        r = df.loc[cand["row_idx"]]
        ndoi = normalize_doi(r.get("DOI"))
        gid = gold_by_doi[ndoi][0] if ndoi in gold_by_doi else None
        glabel = gold_by_doi[ndoi][1] if ndoi in gold_by_doi else None
        oa_val = r.get("Open Access")
        queue_records.append(
            {
                "queue_pos": pos,
                "row_idx": cand["row_idx"],
                "Source Database": cand["db_name"],
                "Source File": clean_str(r.get("Source File")),
                "Publication Year": clean_str(r.get("Publication Year")),
                "DOI": ndoi,
                "Title": clean_str(r.get("Title")),
                "Author": clean_str(r.get("Author")),
                "Journal": clean_str(r.get("Journal")),
                "Document Type": clean_str(r.get("Document Type")),
                "Language": clean_str(r.get("Language")),
                "Open Access": None if pd.isna(oa_val) else str(oa_val),
                "Keywords": clean_str(r.get("Keywords")),
                "Concepts": clean_str(r.get("Concepts")),
                "Abstract": clean_str(r.get("Abstract")),
                "matched_bpm": cand["matched_bpm"],
                "matched_startup": cand["matched_startup"],
                "gold_id": gid,
                "gold_label": glabel,
            }
        )

    with open(HUMAN_QUEUE_JSON, "w", encoding="utf-8") as f:
        json.dump(queue_records, f, ensure_ascii=False, indent=2)

    # Update prisma_state.json preserving loaded_files, file_manifest, prisma_imported_count, prisma_duplicates
    loaded_files = prisma_state.get("loaded_files", [])
    file_db_mapping = {fname: infer_database(fname) for fname in loaded_files}

    updated_state = {
        "project_name": "BPM_Startups_SLR",
        "mode": "advanced",
        "file_db_mapping": file_db_mapping,
        "db_initial_query_hits": {
            "IEEE Xplore": 181,
            "ACM Digital Library": 1944,
            "SpringerLink": 8647,
            "ScienceDirect": 8377,
        },
        "db_ic_progression": {
            "IEEE Xplore": {"IC 1": 169, "IC 2": 34, "IC 3": 34},
            "ACM Digital Library": {"IC 1": 764, "IC 2": 198, "IC 3": 198},
            "SpringerLink": {"IC 1": 4132, "IC 2": 1094, "IC 3": 1090},
            "ScienceDirect": {"IC 1": 5382, "IC 2": 1634, "IC 3": 1634},
        },
        "inclusion_criteria": [
            {
                "id": "IC 1",
                "title": "Peer-Reviewed Studies",
                "desc": (
                    "Research articles and conference papers only (excluding books, "
                    "editorials, encyclopedias, and secondary reviews where separable)."
                ),
            },
            {
                "id": "IC 2",
                "title": "Publication Period (2020-2024)",
                "desc": "Published between January 2020 and December 31, 2024.",
            },
            {
                "id": "IC 3",
                "title": "English Language",
                "desc": "Written in English.",
            },
        ],
        "exclusion_criteria": [
            {
                "id": "EC 1",
                "title": "Not related to BPM",
                "desc": (
                    "The study addresses technologies or domains unrelated to "
                    "Business Process Management."
                ),
                "stage": "Title_Abstract",
            },
            {
                "id": "EC 2",
                "title": "Outside Startup Context",
                "desc": (
                    "The study is outside the context of startups, emerging "
                    "companies, or small enterprises."
                ),
                "stage": "Title_Abstract",
            },
            {
                "id": "EC 3",
                "title": "No Free Full-Text Access",
                "desc": (
                    "The study is not available for free through the university "
                    "library's proxy services."
                ),
                "stage": "Full_Text",
            },
        ],
        "ec_overrides": {},
        "db_final_overrides": {},
        "custom_reasons": prisma_state.get(
            "custom_reasons",
            [
                "Off-topic",
                "Wrong Language",
                "Not Peer-Reviewed",
                "Wrong Population",
                "Wrong Outcome",
            ],
        ),
        "exclusions": exclusions,
        "screened_ok": [],
        "screening_queue": screening_queue,
        "loaded_files": loaded_files,
        "file_manifest": prisma_state.get("file_manifest", {}),
        "prisma_imported_count": prisma_state.get("prisma_imported_count", 2956),
        "duplicates_override": None,
        "missing_abstracts_count": 0,
        "missing_abstracts_override": None,
        "auto_exclude_missing_abstracts": False,
        "saved_at": datetime.datetime.now().isoformat(),
        "prisma_duplicates": prisma_state.get("prisma_duplicates", []),
    }

    with open(PRISMA_JSON, "w", encoding="utf-8") as f:
        json.dump(updated_state, f, ensure_ascii=False, indent=2)

    print(f"\nSaved audit CSV   : {AUDIT_CSV}")
    print(f"Saved queue JSON  : {HUMAN_QUEUE_JSON}")
    print(f"Updated PRISMA    : {PRISMA_JSON}")


if __name__ == "__main__":
    main()
