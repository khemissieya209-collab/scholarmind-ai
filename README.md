# ScholarMind AI — Plateforme Multi-Agents de Recherche Scientifique, RAG Multi-PDF & Veille Technologique Automatisée

> **Module : IA Avancée** — Projet individuel réalisé par **Eya Khemissi** (Remise : Décembre 2026)  
> **Intégration unifiée de 3 sujets phares du module** :
> - **Projets 1 & 4 (RAG & LangChain)** : Assistant intelligent de questions-réponses et d'analyse d'articles scientifiques multi-PDF avec citations traçables page par page.
> - **Projets 6 & 11 (IA Agentique & Systèmes Multi-Agents LangGraph)** : Pipeline collaboratif à 5 nœuds (*Supervisor*, *Bibliographe arXiv/Web*, *Analyste RAG PDF*, *Comparateur & Critique*, *Rédacteur de Rapport Markdown/PDF*) avec boucle de réflexion conditionnelle et persistance d'état (`MemorySaver`).
> - **Projet 17 (Automatisation avec n8n)** : Système intelligent de veille technologique quotidienne exposant un workflow **n8n** importable (`n8n/tech_watch_workflow.json`) couplé à un webhook **FastAPI** sécurisé.

---

## 1. Description Détaillée du Projet et Objectifs

### Contexte & Problématique
Dans le domaine de l'Intelligence Artificielle et de la recherche scientifique, le volume croissant de publications (arXiv, conférences, rapports PDF) rend la veille technologique et la synthèse bibliographique particulièrement chronophages. Les chatbots LLM classiques sans ancrage documentaire souffrent d'hallucinations et ne peuvent ni croiser des documents PDF privés avec l'état de l'art en ligne, ni automatiser la surveillance continue d'un domaine.

### Solution Proposée : ScholarMind AI
**ScholarMind AI** est une plateforme modulaire complète qui réunit dans une interface web moderne (FastAPI + SPA HTML5/CSS3/JS, sans dépendance lourde) :
1. **Un moteur RAG Multi-PDF traçable (LangChain)** capable d'ingérer plusieurs articles scientifiques, d'extraire leurs métadonnées et de répondre aux questions avec citations exactes (`nom_fichier`, numéro de page, score de similarité et extrait source).
2. **Un système Multi-Agents cyclique (LangGraph)** orchestrant 4 agents spécialisés + 1 coordinateur (*Supervisor*) pour rechercher des travaux récents sur arXiv/Wikipedia, analyser les PDF locaux, dresser un tableau comparatif critique, vérifier la couverture documentaire et générer un rapport académique exportable en **Markdown** et en **PDF**.
3. **Un pipeline de Veille Technologique automatisée (n8n + FastAPI)** qui collecte périodiquement les nouveautés (arXiv + HackerNews Algolia), produit un bulletin de synthèse quotidien par thématique et déclenche l'envoi automatique par email via **n8n**.

### Objectifs Pédagogiques et Techniques
- Maîtriser l'ingestion documentaire scientifique (PyMuPDF, découpage sémantique avec recouvrement, déduplication SHA-256).
- Concevoir une base vectorielle persistante hybride compatible avec les embeddings **Ollama** (`nomic-embed-text`), **OpenAI** (`text-embedding-3-small`) et un moteur local **TF-IDF cosinus** fonctionnant 100 % hors ligne.
- Implémenter un graphe d'états **LangGraph** avec routage conditionnel, boucle critique bornée et checkpointing.
- Relier un orchestrateur d'automatisation **n8n** à des agents IA Python via API REST & Webhook authentifié.

---

## 2. Architecture et Technologies Utilisées

### Architecture Globale

```mermaid
flowchart LR
    U[Utilisateur / Chercheur] --> UI[Interface Web SPA + API REST FastAPI]
    N8N[n8n Cron 08:00 - arXiv & HN] -->|POST /api/v1/veille/webhook| API[FastAPI Backend]
    UI --> API

    API --> RAG[Module RAG Multi-PDF - LangChain]
    RAG --> PDF[PyMuPDF + TextSplitter]
    PDF --> VS[(Base Vectorielle Persistante\nOllama / OpenAI / TF-IDF)]

    API --> LG[Graphe Multi-Agents LangGraph]
    subgraph LangGraph StateGraph + MemorySaver
        SUP[Agent 0: Supervisor] --> BIB[Agent 1: Bibliographe arXiv/Web]
        SUP --> ANA[Agent 2: Analyste RAG PDF]
        BIB --> ANA
        BIB --> CRIT[Agent 3: Comparateur & Critique]
        ANA --> CRIT
        CRIT -->|Couverture insuffisante| SUP
        CRIT -->|Validé| WR[Agent 4: Rédacteur Rapport MD/PDF]
    end

    WR --> OUT[Rapport Markdown + Export ReportLab PDF]
    API --> VEILLE[Module Veille Technologique & Historique JSON]
```

### Stack Technique

| Couche | Technologies & Bibliothèques | Rôle dans la plateforme |
| :--- | :--- | :--- |
| **Orchestration IA** | `LangChain`, `LangGraph`, `langgraph-checkpoint` | Chaînes RAG, `StateGraph` multi-agents, routage conditionnel, `MemorySaver` |
| **Fournisseurs LLM & Embeddings** | `Ollama` (`llama3.2`, `nomic-embed-text`), `OpenAI` (`gpt-4o-mini`), `LocalHybridChatModel`, `scikit-learn` TF-IDF | Exécution flexible en local (Ollama), cloud (OpenAI-compatible) ou mode hors-ligne déterministe |
| **Traitement PDF & Export** | `PyMuPDF` (`fitz`), `langchain-text-splitters`, `ReportLab` | Extraction texte page-par-page, chunking sémantique, génération de rapports PDF |
| **Outils de Recherche Web** | API Atom `arXiv`, API REST `Wikipedia`, `HackerNews Algolia API` | Collecte en temps réel d'articles scientifiques et d'actualités IA (avec corpus de secours hors-ligne) |
| **Automatisation** | `n8n` (`n8n/tech_watch_workflow.json`), Webhook FastAPI | Déclenchement CRON quotidien, agrégation de flux, synthèse IA et notification email |
| **Backend & Interface Web** | `FastAPI`, `Uvicorn`, `Pydantic v2`, `HTML5 / CSS3 / Vanilla JS` | API REST documentée (`/docs`), interface Web SPA réactive multi-onglets |
| **Qualité & Tests** | `pytest`, `FastAPI TestClient` | Suite de tests unitaires et d'intégration automatisés |

### Structure du Dépôt

```text
scholarmind-ai/
├── n8n/
│   └── tech_watch_workflow.json      # Workflow n8n prêt à importer (CRON + Webhook + Email)
├── scripts/
│   └── generate_sample_pdfs.py       # Générateur de 3 articles scientifiques PDF d'exemple
├── data/
│   ├── sample_papers/                # 3 articles scientifiques arXiv prêts à tester (Lewis 2020, Gao 2024, Yan 2024)
│   ├── vectorstore/                  # Index vectoriel persistant sur disque
│   ├── reports/                      # Rapports PDF générés par l'Agent 4
│   └── veille/                       # Bulletins de veille JSON archivés
├── docs/
│   └── screenshots/                  # Captures d'écran de l'application en fonctionnement
├── src/scholarmind/
│   ├── config.py                     # Configuration Pydantic Settings (.env)
│   ├── llm/provider.py               # Abstraction Ollama / OpenAI / Local Hybrid Engine
│   ├── rag/
│   │   ├── pdf_loader.py             # Extraction PyMuPDF + chunking + empreinte SHA-256
│   │   ├── vector_store.py           # Base vectorielle persistante hybride
│   │   └── rag_chain.py              # Chaîne Q&A avec citations page par page
│   ├── agents/
│   │   ├── tools.py                  # Outils arXiv & Wikipedia + secours hors-ligne
│   │   ├── report_pdf.py             # Export des synthèses Markdown en PDF (ReportLab)
│   │   └── graph.py                  # Graphe LangGraph à 5 nœuds + boucle critique
│   ├── veille/tech_watch.py          # Collecte & synthèse de veille technologique
│   ├── api/server.py                 # Serveur FastAPI REST + service de l'interface Web
│   └── web/index.html                # Interface Web SPA (3 onglets interactifs)
├── tests/test_scholarmind.py         # Suite de tests pytest end-to-end
├── run_app.py                        # Point d'entrée principal
├── requirements.txt
└── .env.example
```

---

## 3. Étapes de Réalisation, Installation et Exécution

### Étapes de Réalisation
1. **Conception de l'architecture modulaire & configuration** : mise en place des variables d'environnement (`Pydantic Settings`) et de la couche d'abstraction multi-fournisseurs (`Ollama` → `OpenAI` → `LocalHybridChatModel`).
2. **Développement du sous-système RAG Multi-PDF (Projets 1 & 4)** : extraction multi-pages avec `PyMuPDF`, découpage chevauchant `RecursiveCharacterTextSplitter`, base vectorielle persistante avec déduplication SHA-256 et recherche par similarité cosinus.
3. **Construction du graphe Multi-Agents LangGraph (Projets 6 & 11)** : définition de `ResearchState`, implémentation des 5 nœuds spécialisés, ajout du routage conditionnel (boucle de révision si couverture insuffisante) et génération de rapports PDF.
4. **Intégration de la Veille Technologique & n8n (Projet 17)** : création du endpoint webhook sécurisé `POST /api/v1/veille/webhook` et modélisation du workflow `n8n/tech_watch_workflow.json`.
5. **Création du Backend FastAPI & de l'Interface Web SPA** : exposition des routes REST + documentation Swagger `/docs` et développement d'une interface utilisateur moderne à 3 onglets.
6. **Validation automatisée & tests visuels** : génération d'un corpus d'exemple, écriture de tests `pytest` couvrant l'ensemble des composants et vérification complète via navigateur.

### Installation

#### Prérequis
- **Python 3.11+** (testé sous Python 3.14)
- *(Optionnel)* **Ollama** installé localement (`ollama pull llama3.2` et `ollama pull nomic-embed-text`) ou une clé API **OpenAI** / compatible. En l'absence des deux, l'application bascule automatiquement sur le **moteur local hybride** pour fonctionner immédiatement sans clé API.
- *(Optionnel)* **n8n** (via Docker ou Desktop) pour exécuter la planification CRON externe.

#### Commandes d'installation

```bash
# 1. Cloner le dépôt
git clone https://github.com/<votre-utilisateur>/scholarmind-ai.git
cd scholarmind-ai

# 2. Créer et activer un environnement virtuel Python
python -m venv .venv
# Sous Windows PowerShell :
.venv\Scripts\Activate.ps1
# Sous Linux / macOS :
# source .venv/bin/activate

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Configurer les variables d'environnement (optionnel)
cp .env.example .env
```

### Exécution de l'Application

```bash
# Lancer le serveur FastAPI + Interface Web (le dossier data/sample_papers/ contient déjà 3 articles arXiv)
python run_app.py
```

Ouvrez ensuite votre navigateur sur :
- **Interface Web principale** : [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **Documentation API interactive (Swagger UI)** : [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### Intégration avec n8n (Projet 17)
1. Lancez **n8n** (`npx n8n` ou via Docker).
2. Importez le fichier [`n8n/tech_watch_workflow.json`](n8n/tech_watch_workflow.json).
3. Vérifiez que l'URL du nœud HTTP cible `http://127.0.0.1:8000/api/v1/veille/webhook` (ou `http://host.docker.internal:8000/api/v1/veille/webhook` sous Docker), générez un secret aléatoire pour `N8N_WEBHOOK_SECRET` dans `.env` (ex. `python -c "import secrets; print(secrets.token_urlsafe(32))"`) et renseignez ce même secret dans l'en-tête `x-n8n-secret` (ou `$env.N8N_WEBHOOK_SECRET`) côté n8n, puis configurez vos identifiants SMTP/Gmail dans le nœud **Envoyer Rapport Quotidien (Email)**.
4. Vous pouvez également tester la veille technologique directement depuis l'onglet **3. Veille Technologique** de l'interface Web.

### Lancer les Tests Automatisés

```bash
pytest tests -v
```

---

## 4. Captures d'Écran et Vidéo de Démonstration

### Démonstration Vidéo en Direct (Ollama `llama3.2` + `nomic-embed-text`)

![Aperçu animé de la démonstration](docs/demo_preview.gif)

🎬 **[Télécharger / Lire la vidéo complète en haute qualité (`docs/demo_scholarmind_bi.webm`)](docs/demo_scholarmind_bi.webm)** *(1 min 39 s — importation des 3 PDF de Business Intelligence, saisie humaine en direct, RAG avec `5/5` citations vérifiées, synthèse multi-agents LangGraph en corpus local strict avec `10/10` citations vérifiées, veille technologique et export n8n).*

---

### 4.1 Importation du Corpus PDF (Business Intelligence)
Sélection et indexation vectorielle des 3 supports PDF avec les embeddings locaux `ollama:nomic-embed-text`.

![Importation des PDF Business Intelligence](docs/screenshots/01_import_bi_pdfs.png)

### 4.2 Assistant RAG Multi-PDF — Réponse & Citations Traçables (Projets 1 & 4)
Analyse de l'étude de cas *NovaClav* générée par `llama3.2` avec restitution du coût industriel réel, des 3 scénarios de décision et de toutes les cartes de passages sources (fichier, page et score).

![Réponse RAG NovaClav](docs/screenshots/02_rag_novaclav.png)

![Passages sources et citations RAG](docs/screenshots/03_rag_citations.png)

### 4.3 Orchestration Multi-Agents LangGraph (Projets 6 & 11)
Exécution complète des 5 agents (*Supervisor*, *Bibliographe arXiv*, *Analyste RAG*, *Comparateur/Critique*, *Rédacteur*) sur *« Schéma en étoile et Power Query en Business Intelligence »*, suivie du tableau comparatif, de l'analyse critique et de l'export PDF.

![Trace d'exécution des 5 agents](docs/screenshots/04_multi_agents_trace.png)

![Tableau comparatif et validation critique](docs/screenshots/05_multi_agents_comparatif.png)

### 4.4 Veille Technologique Automatisée & Workflow n8n (Projet 17)
Génération d'un bulletin de veille sur `Business Intelligence, Power BI, Power Query`, collecte multi-sources (arXiv + HackerNews) et export direct du workflow n8n (`tech_watch_workflow.json`).

![Bulletin de veille Business Intelligence](docs/screenshots/06_veille_bi_bulletin.png)

![Sources collectées arXiv et HackerNews](docs/screenshots/07_veille_bi_sources.png)
