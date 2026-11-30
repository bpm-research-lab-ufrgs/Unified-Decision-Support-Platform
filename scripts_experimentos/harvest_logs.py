#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Log Harvester & Scientometric Metric Extractor for PUAC Protocol.
Experiment Automation & Synthesis — TG2 (Engenharia de Computacao, UFRGS)
Author: Pedro Vitor Alexandre

Scans project log directories (Projects/<Project>/logs/), parses PUAC v1.0
4-block audit logs, extracts execution KPIs, hyperparameter ledgers, and
quantitative tables, and automatically compiles:
  1) Consolidated CSV tables (harvested_summary.csv, etc.)
  2) Production-ready LaTeX booktabs tables for Chapter 6 of TG2.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple

import pandas as pd

# Setup sys.path (prioritize active repository in Videos)
ROOT_DIR = Path(__file__).resolve().parent.parent
PLATFORM_DIR = ROOT_DIR if (ROOT_DIR / "core").exists() else (ROOT_DIR / "Unified-Decision-Support-Platform")
if str(PLATFORM_DIR) not in sys.path:
    sys.path.insert(0, str(PLATFORM_DIR))


class PUACLogParser:
    """Parses standardized 4-block PUAC scientific audit logs."""

    def __init__(self, log_path: Path):
        self.path = log_path
        self.raw_text = log_path.read_text(encoding="utf-8", errors="ignore")
        self.lines = [line.strip() for line in self.raw_text.splitlines()]
        
        self.header_meta: Dict[str, str] = {}
        self.hyperparameters: Dict[str, str] = {}
        self.blocks: Dict[str, List[str]] = {
            "BLOCK_1": [],
            "BLOCK_2": [],
            "BLOCK_3": [],
            "BLOCK_4": [],
        }
        self.module_code: str = "UNKNOWN"
        self._parse_structure()

    def _parse_structure(self):
        current_block = None
        for line in self.lines:
            if "[1. EXECUTION & PROVENANCE HEADER]" in line:
                current_block = "BLOCK_1"
                continue
            elif "[2. HYPERPARAMETER & THRESHOLD LEDGER]" in line:
                current_block = "BLOCK_2"
                continue
            elif "[3. QUANTITATIVE & STATISTICAL KPI SUMMARY]" in line:
                current_block = "BLOCK_3"
                continue
            elif "[4. STRATIFIED SAMPLE & ANOMALY AUDIT TRAIL]" in line:
                current_block = "BLOCK_4"
                continue
            elif "END OF AUDIT LOG" in line:
                current_block = None
                continue

            if current_block:
                self.blocks[current_block].append(line)

        # Parse Block 1 key-values
        for line in self.blocks["BLOCK_1"]:
            if ":" in line:
                parts = line.split(":", 1)
                k = parts[0].strip().replace("•", "").strip()
                v = parts[1].strip()
                self.header_meta[k] = v
                if k == "Module Identifier":
                    self.module_code = v

        # Parse Block 2 key-values
        for line in self.blocks["BLOCK_2"]:
            if ":" in line:
                parts = line.split(":", 1)
                k = parts[0].strip().replace("•", "").strip()
                v = parts[1].strip()
                self.hyperparameters[k] = v

    def get_latency_sec(self) -> Optional[float]:
        val = self.header_meta.get("Wall-Clock Latency", "")
        m = re.search(r"\(([0-9.]+)\s*s\)", val)
        if m:
            return float(m.group(1))
        return None

    def get_corpus_counts(self) -> Tuple[Optional[int], Optional[int]]:
        val = self.header_meta.get("Corpus Transformation", "")
        m = re.search(r"([0-9,]+)\s*in\s*->\s*([0-9,]+)\s*out", val)
        if m:
            in_rows = int(m.group(1).replace(",", ""))
            out_rows = int(m.group(2).replace(",", ""))
            return in_rows, out_rows
        val2 = self.header_meta.get("Evaluated Corpus Size", "")
        m2 = re.search(r"([0-9,]+)", val2)
        if m2:
            return int(m2.group(1).replace(",", "")), int(m2.group(1).replace(",", ""))
        return None, None


def harvest_all_logs(search_dirs: List[Path]) -> Dict[str, List[PUACLogParser]]:
    """Walks log directories and groups logs by module code."""
    module_logs: Dict[str, List[PUACLogParser]] = {}
    found_files = []

    for sdir in search_dirs:
        if sdir.exists():
            for lpath in sdir.rglob("*.log"):
                if lpath.is_file():
                    found_files.append(lpath)

    for lpath in found_files:
        try:
            parser = PUACLogParser(lpath)
            code = parser.module_code
            if code not in module_logs:
                module_logs[code] = []
            module_logs[code].append(parser)
        except Exception as e:
            print(f"[!] Warning: Could not parse {lpath.name}: {e}")

    return module_logs


# ==============================================================================
# LATEX EXPORTERS FOR CHAPTER 6 TABLES
# ==============================================================================

def export_latex_execution_summary(module_logs: Dict[str, List[PUACLogParser]], output_file: Path):
    """Generates LaTeX table summarizing performance, latency and provenance across modules."""
    rows = []
    for code, parsers in sorted(module_logs.items()):
        if code == "UNKNOWN":
            continue
        p = max(parsers, key=lambda x: x.path.stat().st_mtime)
        in_c, out_c = p.get_corpus_counts()
        lat = p.get_latency_sec()
        rows.append({
            "Module Code": code,
            "Active Project": p.header_meta.get("Active Project", "N/A"),
            "Corpus In": f"{in_c:,}" if in_c is not None else "-",
            "Corpus Out": f"{out_c:,}" if out_c is not None else "-",
            "Latency (s)": f"{lat:.2f}" if lat is not None else "-",
            "Git Commit": p.header_meta.get("Git Commit Hash", "-")[:8],
            "Log File": p.path.name,
        })

    df = pd.DataFrame(rows)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    csv_file = output_file.with_suffix(".csv")
    df.to_csv(csv_file, index=False, encoding="utf-8")

    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Resumo de Execu\c{c}\~ao e Rastreabilidade Proveniente dos M\'odulos Anal\'iticos (PUAC v1.0).}",
        r"\label{tab:puac_execution_summary}",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"\textbf{M\'odulo} & \textbf{Projeto} & \textbf{Entrada} & \textbf{Sa\'ida} & \textbf{Tempo (s)} & \textbf{Commit} \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        tex_lines.append(f"{r['Module Code']} & {r['Active Project'][:18]} & {r['Corpus In']} & {r['Corpus Out']} & {r['Latency (s)']} & \\texttt{{{r['Git Commit']}}} \\\\")
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    output_file.write_text("\n".join(tex_lines), encoding="utf-8")
    print(f"[+] Exported Execution Summary: {output_file} & {csv_file}")


def export_latex_gender_scissors(module_logs: Dict[str, List[PUACLogParser]], output_file: Path):
    """Parses MOD-08 logs and exports Scissors Effect hypothesis test table."""
    parsers = module_logs.get("MOD-08-GENDER-DEMOGRAPHICS", [])
    if not parsers:
        return
    p = max(parsers, key=lambda x: x.path.stat().st_mtime)

    # Extract metrics from Block 3
    b3 = p.blocks["BLOCK_3"]
    metrics = {}
    for line in b3:
        if ":" in line:
            parts = line.split(":", 1)
            k = parts[0].strip().replace("-", "").strip()
            v = parts[1].strip()
            metrics[k] = v

    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Auditoria Demogr\'afica de G\^enero e Teste de Hip\'otese do Efeito Tesoura (Scissors Effect).}",
        r"\label{tab:gender_scissors_hypothesis_test}",
        r"\begin{tabular}{lc}",
        r"\toprule",
        r"\textbf{M\'etrica / Indicador Estat\'istico} & \textbf{Valor Observado} \\",
        r"\midrule",
        f"Artigos Multiautoria Avaliados & {metrics.get('Multi-Author Cohort Evaluated', '-')} \\\\",
        f"Autoria L\\'ider Feminina ($p_1$) & {metrics.get('Known Lead Authors (Female/Known)', '-')} \\\\",
        f"Autoria S\\^enior/PI Feminina ($p_2$) & {metrics.get('Known Senior PI (Female/Known)', '-')} \\\\",
        f"Diferen\\c{{c}}a Observada ($p_1 - p_2$) & {metrics.get('Known Scissors Gap (p1 - p2)', '-')} \\\\",
        r"\midrule",
        f"Estat\\'istica $z$ de Duas Propor\\c{{c}}\\(~\\)oes & {metrics.get('Two-Proportion z-Statistic', '-')} \\\\",
        f"Qui-Quadrado de Pearson (1 gl) & {metrics.get('Pearson Chi-Square (1 df)', '-')} \\\\",
        f"Valor-$p$ Bicaudal & {metrics.get('Two-Tailed p-Value', '-')} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    output_file.write_text("\n".join(tex_lines), encoding="utf-8")
    print(f"[+] Exported Gender Scissors Table: {output_file}")


def export_latex_endogeneity(module_logs: Dict[str, List[PUACLogParser]], output_file: Path):
    """Parses MOD-07B logs and exports Institutional Endogeneity Governance table."""
    parsers = module_logs.get("MOD-07B-ENDOGENEITY-AUDIT", [])
    if not parsers:
        return
    p = max(parsers, key=lambda x: x.path.stat().st_mtime)

    b3 = p.blocks["BLOCK_3"]
    metrics = {}
    for line in b3:
        if ":" in line:
            parts = line.split(":", 1)
            k = parts[0].strip().replace("-", "").strip()
            v = parts[1].strip()
            metrics[k] = v

    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Auditoria de Endogenia Institucional e Conformidade Regulat\'oria (CAPES/SciELO).}",
        r"\label{tab:endogeneity_audit_summary}",
        r"\begin{tabular}{lc}",
        r"\toprule",
        r"\textbf{Par\^ametro de Governan\c{c}a} & \textbf{Valor Registrado} \\",
        r"\midrule",
        f"Total de Artigos Avaliados & {metrics.get('Total Corpus Records', '-')} \\\\",
        f"Artigos com Afilia\\c{{c}}\\(~\\)ao V\\'alida ($A$) & {metrics.get('Valid Records with Affiliations (A)', '-')} \\\\",
        f"Artigos End\\'ogenos Detectados ($\\sum \\delta$) & {metrics.get('Endogenous Articles Identified', '-')} \\\\",
        f"Artigos Ex\\'ogenos Detectados & {metrics.get('Exogenous Articles Identified', '-')} \\\\",
        r"\midrule",
        f"\\textbf{{Grau de Endogenia ($E_{{inst}}$)}} & \\textbf{{{metrics.get('Institutional Endogeneity (E_inst)', '-')}}} \\\\",
        f"Teto Regulat\\'orio de Refer\\^encia & {metrics.get('Regulatory Ceiling (Threshold_ref)', '-')} \\\\",
        f"Margem de Seguran\\c{{c}}a ($\\Delta_{{ref}}$) & {metrics.get('Regulatory Margin (Delta_ref)', '-')} \\\\",
        f"Veredito de Governan\\c{{c}}a & {metrics.get('Official Audit Verdict', '-')} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    output_file.write_text("\n".join(tex_lines), encoding="utf-8")
    print(f"[+] Exported Endogeneity Audit Table: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Harvest and aggregate PUAC scientific logs into CSV and LaTeX.")
    parser.add_argument(
        "--projects-dir",
        type=Path,
        default=PLATFORM_DIR / "Projects",
        help="Path to Projects/ directory containing project logs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "scripts_experimentos" / "harvested_results",
        help="Directory where harvested CSV and LaTeX tables will be written.",
    )
    args = parser.parse_args()

    search_dirs = [
        args.projects_dir,
        ROOT_DIR / "Projects",
        PLATFORM_DIR / "Projects",
        ROOT_DIR / "Unified-Decision-Support-Platform" / "Projects",
    ]

    print("=" * 88)
    print("PUAC SCIENTIFIC AUDIT LOG HARVESTER (TG2 UFRGS)")
    print("=" * 88)
    print(f"[*] Scanning directories: {[str(d) for d in search_dirs if d.exists()]}")

    module_logs = harvest_all_logs(search_dirs)
    print(f"[*] Harvested logs across {len(module_logs)} distinct module codes:")
    for code, plist in sorted(module_logs.items()):
        print(f"    - {code:<32}: {len(plist)} log file(s)")

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Export structured LaTeX and CSV tables
    export_latex_execution_summary(module_logs, out_dir / "tabela_execucao_modulos.tex")
    export_latex_gender_scissors(module_logs, out_dir / "tabela_auditoria_genero.tex")
    export_latex_endogeneity(module_logs, out_dir / "tabela_auditoria_endogenia.tex")

    print("\n[SUCCESS] Harvest complete! All LaTeX snippets and CSV files updated in:")
    print(f"          {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
