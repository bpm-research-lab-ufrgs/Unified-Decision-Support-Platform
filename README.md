> **Frozen Historical Branch (`tcc` — `v1.1-tcc`):** This branch preserves the frozen v1.1 codebase, datasets, benchmark scripts, and PUAC audit logs evaluated in the undergraduate thesis (*Trabalho de Graduação II — Engenharia de Computação, UFRGS, 2026*). **It will never be updated.**
> For everyday clean usage, use the [`main`](https://github.com/bpm-research-lab-ufrgs/Unified-Decision-Support-Platform/tree/main) branch.
> See [`TCC_ARTIFACTS.md`](./TCC_ARTIFACTS.md) for the complete artifact inventory and `.csv.gz` decompression notes.

---

# UniDS Platform

<div align="center">

**Unified Decision Support Platform — BPM Research Lab | UFRGS**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B?logo=streamlit&logoColor=white)
![PRISMA 2020](https://img.shields.io/badge/PRISMA-2020%20Compliant-green)
![License](https://img.shields.io/badge/License-Academic%20Non--Commercial-blue)

[🇺🇸 English](#-english) · [🇧🇷 Português](#-português)

</div>

---

## 🇺🇸 English

### What it does
- **Systematic Reviews (PRISMA 2020):** ingest multi-database exports, deduplicate, enrich metadata, screen articles, and export flowcharts.
- **Bibliometrics & Topics:** Bradford/Lotka/Gini indicators, co-citation/co-authorship networks, topic modeling (BERTopic + GSDMM), and thematic evolution.
- **Editorial Governance:** institutional endogeneity audit, geographic/demographic distribution, and reviewer matching.

> **Thesis Artifacts & Changes:** See [`TCC_ARTIFACTS.md`](./TCC_ARTIFACTS.md) for datasets/scripts and [`CHANGELOG.md`](./CHANGELOG.md) for v1.1 technical notes.

### Quick Start
Requires **Python 3.10+** (3.11 or 3.12 recommended).

```bash
git clone -b tcc https://github.com/bpm-research-lab-ufrgs/Unified-Decision-Support-Platform.git
cd Unified-Decision-Support-Platform

# Create and activate virtual environment (Windows PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Linux / macOS:
# python3 -m venv venv && source venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```
Opens automatically at `http://localhost:8501`.

### How to Use (Follow This Order)
1. **Create or Resume a Project:** On startup, name a workspace (**Create & Enter Workspace**) or **Resume Project**. All files stay isolated in `Projects/<Project_Name>/`.
2. **Upload & Deduplicate First:** Upload `.csv`, `.xlsx`, `.bib`, `.ris`, or `.nbib` exports (Scopus, WoS, PubMed, IEEE, etc.). Columns are auto-mapped and duplicates are automatically consolidated (you can also re-run **Deduplicate Dataset** in **Data Memory & Exports**).
3. **Enrich Metadata (Optional, Recommended):** Open **Diagnostics & Smart Enrich** and run **Smart Enrich** (or **Basic Enrich**) to recover missing DOIs, abstracts, citations, and affiliations. Works out of the box with free public APIs (OpenAlex, Crossref, PubMed); optional OpenAlex keys speed up large batches.
4. **Analyze & Screen:** Click **Proceed to Analysis Workspace**, pick a sidebar profile (**All**, **Research**, or **Editorial**), and navigate the modules (**Articles Explorer**, **Main Dashboard**, **Co-citation Networks**, **PRISMA Assistant**, **Thematic Stratification**, **Thematic Flow**, **Demographics**, **Gender Mapping**).

### API Keys (Optional)
No API keys are required to run the platform. LLM keys (Gemini, Groq, OpenAI, Claude) or local **Ollama** are only optional for automatic AI topic naming inside **Thematic Stratification**.

### Credits & License
Developed at **BPM Research Lab — Institute of Informatics, UFRGS** by Leticia Naomi Asano and Pedro Vitor Alexandre, coordinated by Prof. Dr. Lucineia Heloisa Thom (`lucineia@inf.ufrgs.br`, https://www.ufrgs.br/bpmlab/) and Prof. Márcio Dorn. Academic non-commercial use.

---

## 🇧🇷 Português

### O que faz
- **Revisões Sistemáticas (PRISMA 2020):** importação de múltiplas bases, desduplicação, enriquecimento de metadados, triagem e exportação de fluxogramas.
- **Bibliometria e Tópicos:** indicadores de Bradford, Lotka e Gini, redes de cocitação/coautoria, modelagem de tópicos (BERTopic + GSDMM) e fluxo temático.
- **Governança Editorial:** auditoria de endogenia institucional, distribuição geográfica/demográfica e recomendação de revisores.

> **Artefatos do TCC e Mudanças:** Veja [`TCC_ARTIFACTS.md`](./TCC_ARTIFACTS.md) para os datasets/scripts e [`CHANGELOG.md`](./CHANGELOG.md) para os detalhes da v1.1.

### Instalação Rápida
Requer **Python 3.10+** (3.11 ou 3.12 recomendado).

```bash
git clone -b tcc https://github.com/bpm-research-lab-ufrgs/Unified-Decision-Support-Platform.git
cd Unified-Decision-Support-Platform

# Criar e ativar ambiente virtual (Windows PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Linux / macOS:
# python3 -m venv venv && source venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```
Abre automaticamente em `http://localhost:8501`.

### Como Usar (Siga Esta Ordem)
1. **Criar ou Retomar Projeto:** Na tela inicial, crie um espaço de trabalho (**Create & Enter Workspace**) ou use **Resume Project**. Tudo fica salvo em `Projects/<Nome_do_Projeto>/`.
2. **Importar e Desduplicar Primeiro:** Envie arquivos `.csv`, `.xlsx`, `.bib` ou `.ris`, `.nbib` (Scopus, WoS, PubMed, IEEE, etc.). O mapeamento de colunas e a remoção de duplicatas ocorrem automaticamente (você também pode reexecutar **Deduplicate Dataset** em **Data Memory & Exports**).
3. **Enriquecer Metadados (Opcional, Recomendado):** Acesse **Diagnostics & Smart Enrich** e execute **Smart Enrich** (ou **Basic Enrich**) para recuperar DOIs, resumos, citações e afiliações ausentes. Funciona sem configuração usando APIs públicas gratuitas (OpenAlex, Crossref, PubMed); chaves OpenAlex opcionais aceleram lotes grandes.
4. **Analisar e Fazer Triagem:** Clique em **Proceed to Analysis Workspace**, escolha um perfil na barra lateral (**All**, **Research** ou **Editorial**) e navegue pelos módulos (**Articles Explorer**, **Main Dashboard**, **Co-citation Networks**, **PRISMA Assistant**, **Thematic Stratification**, **Thematic Flow**, **Demographics**, **Gender Mapping**).

### Chaves de API (Opcional)
Nenhuma chave de API é obrigatória para usar a plataforma. Chaves de LLM (Gemini, Groq, OpenAI, Claude) ou **Ollama** local são opcionais apenas para nomeação automática de tópicos em **Thematic Stratification**.

### Créditos e Contato
Desenvolvido no **BPM Research Lab — Instituto de Informática, UFRGS** por Leticia Naomi Asano e Pedro Vitor Alexandre, sob coordenação da Profa. Dra. Lucineia Heloisa Thom (`lucineia@inf.ufrgs.br`, https://www.ufrgs.br/bpmlab/) e Prof. Márcio Dorn. Uso acadêmico não comercial.
