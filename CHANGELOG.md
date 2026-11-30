# Changelog — UniDS Platform (`Unified-Decision-Support-Platform`)

Registro estruturado das alterações entre a linha de base inicial (**v1.0**) e a versão atual (**v1.1**), consolidada durante a verificação experimental do Trabalho de Graduação II (UFRGS).

## Organização de Branches Recomendada

- **`main`:** contém exclusivamente o código-fonte limpo da versão **v1.1**, pronto para instalação e uso direto por pesquisadores e conselhos editoriais (mantendo `openalex_keys.txt`, caches locais, logs e `Projects/` ignorados via `.gitignore`).
- **`tcc` (congelado em v1.1):** preserva os artefatos históricos específicos de reprodutibilidade da monografia (`scripts_experimentos/`, conjuntos em `multisource/` e `data_benchmark/`, protótipo precursor `biliographic_analysis_on_indicators/`, `Projects/` com logs PUAC e `legacy/logs/`). Este branch permanece congelado como registro documental do Trabalho de Graduação e não receberá atualizações futuras (`v1.2+`).

---

## [v1.1] — Evolução sobre a v1.0

### 1. Pipeline Central: Enriquecimento, Ingestão e Deduplicação (`core/`, `utils/`)
- **Gerenciamento de cotas e pool de chaves OpenAlex (`core/enrichment.py`):**
  - Adicionado `OpenAlexKeyPool` com suporte a múltiplas chaves via ambiente ou `openalex_keys.txt` (gitignored), painel expansível na UI (`render_openalex_keys_expander`), controle diferenciado de *cooldown* (`429 Retry-After`) vs. esgotamento diário (`mark_exhausted`) e reset preventivo antes da Camada 1 em lote.
  - Execução concorrente na Fase 0 (`resolve_missing_dois_concurrent`) e pré-busca concorrente na Camada 2 (`fetch_crossref_batch_concurrent`), com reutilização de sessões HTTP *Keep-Alive* por *thread* (`_get_http_session`).
  - Desacoplamento de utilitários de padronização e desambiguação de autores para `utils/author_utils.py`, evitando importações pesadas de visualização no pipeline central.
- **Ingestão e normalização (`core/ingestion.py`, `utils/formatters.py`, `.streamlit/config.toml`):**
  - Adicionado parser RIS tolerante de *fallback* (`_parse_ris_fallback`) para tags não padrão (ex.: `DESCRIPTORS` do PsycINFO/EBSCO e `ER  -` sem espaço final).
  - Adicionado reparo automático de *mojibake* (`repair_series_mojibake`) na normalização textual.
  - **Correção de esquema:** `Journal title` passou a mapear estritamente para `Journal` (removido de `Title`), garantindo que catálogos de periódicos sem título de artigo, autores, DOI ou resumo sejam descartados por `remove_blank_rows()`.
  - Elevado `maxUploadSize = 200` (MB) em `.streamlit/config.toml` e adicionado suporte a leitura/diagnóstico em memória em `core/main.py`.
- **Deduplicação (`core/deduplication.py`):**
  - Formalizadas `is_blank_value()`, `compute_row_richness()` ($N_{\text{não-nulo}} \times 10^6 + \text{Times Cited}$) e fusão célula a célula (`merge_duplicate_records`) com preservação da proveniência da fonte primária (`Source File`), máximo de citações e seleção do resumo mais completo.

### 2. Estratificação Temática, Fluxo Longitudinal e Auditoria via LLMs (`features/thematic_*`, `lib/topic_modeling/`, `requirements.txt`)
- **Padronização linguística híbrida (`features/thematic_stratification.py`, `requirements.txt`):**
  - Adicionadas dependências `argostranslate` e `langdetect` para tradução seletiva local e offline de textos não anglófonos com motor `CTranslate2`, filtro léxico rápido para inglês, indexação por `MD5` e *cache* persistente atômico (`utils/cache/translation_cache.json`), além de contingência opcional via API em memória.
- **Modelagem dual, alinhamento e fluxo (`lib/topic_modeling/ensemble.py`, `alignment.py`, `gsdmm_mgp.py`, `features/thematic_flow.py`):**
  - **HDBSCAN / BERTopic:** piso proporcional de tamanho de agrupamento, teto padrão de $35\%$ no modo `eom` (com opção `leaf`), c-TF-IDF com ponderação BM25, redução de frequência e bigramas, extração de $25$ termos ponderados normalizados e $5$ medoides de consenso (`extract_cluster_medoids`).
  - **GSDMM:** estabilização numérica em escala logarítmica (*Log-Sum-Exp*), limite de repetição intra-documento ($\text{max\_tf\_per\_doc} = 2$), $50$ varreduras de Gibbs e ordenação por relevância de Sievert ($\lambda = 0{,}6$).
  - **Alinhamento orientado a consenso:** limiar mínimo $\theta_{\text{align}} = 0{,}30$ combinando Jaccard ponderado e Índice de Inclusão (`calculate_inclusion_index`), preservação de *Solo-Leaders* e Passagem 2 com regularização por tamanho ($\gamma = 0{,}08$).
  - **Contexto temático global booleano:** suporte a consulta booleana (`parse_boolean_theme_query`) para neutralização de termos-âncora e penalização de contaminação negativa em Estratificação e Fluxo Temático.
  - **Fluxo Temático (`features/thematic_flow.py`):** inicialização determinística `init='nndsvda'`, bigramas no TF-IDF, extração de $25$ termos ponderados + $3$ medoides por nó e similaridade evolutiva híbrida (`calculate_evolution_similarity`, $\theta_{\text{flow}} = 0{,}12$).
- **Rotulagem GenAI e Suíte de Auditoria (`lib/topic_modeling/genai.py`, `metrics.py`):**
  - Suporte multi-provedor padronizado (`Gemini`, `Groq / LLaMA 3.3-70B`, `OpenAI`, `Anthropic`, `Ollama` local) com decodificação determinística ($T = 0{,}0$), preservação de rótulos por provedor e evidência enriquecida (termos ponderados, âncoras de consenso e medoides).
  - Métricas quantitativas (`NPMI`, `C_UMass`, `PUW`, `1 - RBO`, `H_norm`, `TQI` em `calculate_academic_benchmark_metrics`), tarefas determinísticas de intrusão (`generate_intrusion_audit_tasks`) e auditoria qualitativa cega via Juiz-LLM (`run_qualitative_llm_audit`) com cruzamento inter-provedores.

### 3. Triagem PRISMA 2020 e Filtro de Ausência Autoral (`features/prisma_assistant.py`, `dashboard/articles_explorer.py`, `utils/project_manager.py`)
- **Filtro global de registros sem autoria:** preferência compartilhada (`is_hide_no_authors_enabled` / `get_no_authors_mask`) integrada entre o Explorador de Artigos e o Assistente PRISMA 2020.
- **RSL Avançada e reatividade:** carregamento tardio de abas (`on_change="rerun"`), matrizes de retenção e elegibilidade em tempo real para **Fase 1, Fase 2 e Fase 3**, detalhamento de duplicatas consolidadas por estágio e geração do log metodológico `MOD-03-PRISMA-SLR`.

### 4. Observabilidade (PUAC), Demografia, Desempenho de UI e Exportação (`utils/`, `features/`, `dashboard/`, `core/export.py`, `app.py`)
- **Protocolo PUAC (`utils/audit_logger.py`):** padronização de *logs* científicos em 4 blocos nos módulos `core/`, `dashboard/` e `features/` (`MOD-01` a `MOD-09`).
- **Demografia e Governança Editorial (`features/demographics.py`, `legacy/governance.py`):** expansão do mapeamento de países com isolamento estrito entre códigos ISO-2 na coluna `Country` e heurísticas subnacionais em `Affiliations`/`Address` (`is_country_col`), decomposição transnacional em três regimes (doméstico exclusivo, coautoria bilateral/multinacional e submissão exclusivamente externa), isolamento determinístico de paratexto editorial (`identify_non_research_mask`), sugestão de cognatos por assinatura institucional sem colisão homonímica (`suggest_institutional_cognates`), matching por fronteira de palavra e gráfico de concentração Top-15 multi-coautor.
- **Produtividade Autoral via MLE Discreto (`dashboard/metrics_impact.py`, `dashboard/main.py`):** estimador de máxima verossimilhança discreta via função Zeta de Hurwitz (`calculate_lotka_mle`) com erro-padrão assintótico e estatística $D_{\text{KS}}$ integrado ao log `MOD-09`.
- **Desempenho e Exportações (`app.py`, `core/export.py`, `dashboard/`, `features/network_topology.py`, `features/gender.py`):**
  - Adoção de `@st.fragment`, `@st.cache_data` e abas sob demanda no Explorador de Artigos, Painel Métrico e Topologia de Redes (com suporte prioritário a `working_df` no Modo de Foco Global).
  - Cache LRU para exportações pesadas com verificação preventiva de limites do Excel (`EXCEL_MAX_URLS`, `EXCEL_MAX_ROWS`) e geração sob demanda (`_save_export_lazy`).
  - Refatoração de `features/gender.py` consumindo utilitários de autoria centralizados em `utils/author_utils.py`.
