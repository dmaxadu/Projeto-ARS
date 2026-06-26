# Apostas Online e Comportamento Compulsivo — Pipeline de Análise de Redes Sociais

Projeto acadêmico de Análise de Redes Sociais (ARS) investigando vício em apostas online entre jovens adultos brasileiros (18–30 anos) via canais públicos do Telegram.

**Questões de pesquisa:**
- **QP1** — Como se estrutura a rede de interação entre canais de apostas, e quais padrões topológicos estão associados a comportamento problemático?
- **QP2** — Quais canais exercem maior influência na disseminação de conteúdo que promove ou normaliza apostas de alto risco?

---

## Estrutura do repositório

```
Projeto-ARS/
├── collect/
│   └── telegram_collector.py   # Coleta mensagens via Telethon
├── process/
│   └── build_graph.py          # Constrói os dois grafos (interação + co-ocorrência)
├── analysis/
│   ├── metrics.py              # Centralidade, Louvain e score PGSI-proxy
│   └── lda_topics.py           # Modelagem de tópicos via LDA (Gensim)
├── visualize/
│   ├── plot_heatmap.py         # Heatmap temporal (canal × mês)
│   └── plot_influencers.py     # Ranking de influenciadores (barras horizontais)
├── data/
│   ├── raw/                    # CSVs brutos por canal (gerados pela coleta)
│   ├── processed/              # Grafos e métricas (gerados pelo pipeline)
│   └── output/                 # Imagens finais (PNG)
├── requirements.txt
└── README.md
```

---

## 1. Pré-requisitos

- Python 3.10 ou superior
- Conta no Telegram com número de telefone ativo
- Credenciais de API do Telegram (gratuitas)

---

## 2. Configuração do arquivo `.env`

### 2.1 Obtenha as credenciais

1. Acesse [https://my.telegram.org/apps](https://my.telegram.org/apps) com seu número de telefone.
2. Crie um novo aplicativo (nome e plataforma podem ser quaisquer valores).
3. Copie o **API ID** (número inteiro) e o **API Hash** (string hexadecimal).

### 2.2 Crie o arquivo `.env`

Na raiz do projeto, crie o arquivo `.env` com o seguinte conteúdo:

```dotenv
TELEGRAM_API_ID=12345678
TELEGRAM_API_HASH=abcdef1234567890abcdef1234567890
TELEGRAM_PHONE=+5521999999999
```

> **Importante:** O arquivo `.env` já está no `.gitignore` e **nunca** deve ser commitado.

---

## 3. Instalação das dependências

> **Recomendado:** use um ambiente virtual para evitar conflitos com o Python do sistema.

```bash
# Cria e ativa o ambiente virtual (Python 3.10+)
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows

# Instala todas as dependências
pip install -r requirements.txt
```

Na primeira execução do `lda_topics.py`, o NLTK baixará automaticamente as stopwords em português.

---

## 4. Execução do pipeline (ordem obrigatória)

### Passo 1 — Coletar mensagens do Telegram

```bash
python collect/telegram_collector.py
```

- Na primeira execução, o Telegram enviará um código de verificação via SMS ou app.
- O arquivo de sessão (`data/telegram_session.session`) é criado automaticamente.
- Saída: um CSV por canal em `data/raw/` + `channels_metadata.json`.

### Passo 2 — Construir os grafos

```bash
python process/build_graph.py
```

- Constrói o **grafo de interação** (Camada 1 — DiGraph ponderado) e o **grafo de co-ocorrência** (Camada 2 — Graph ponderado).
- Remove arestas com peso < 2 e nós isolados.
- Saída: arquivos `.graphml`, `_edges.csv` e `_nodes.csv` em `data/processed/`.

### Passo 3 — Calcular métricas

```bash
python analysis/metrics.py
```

- Calcula in-degree, out-degree, PageRank, betweenness centrality, clustering.
- Detecta comunidades com o algoritmo de Louvain.
- Calcula o score PGSI-proxy (indicador computacional de jogo problemático).
- Saída: `data/processed/node_metrics.csv`.

### Passo 4 — Modelagem de tópicos (LDA)

```bash
python analysis/lda_topics.py
```

- Pré-processa os textos (lowercase, stopwords PT, remoção de URLs e emojis).
- Treina LDA com 5 tópicos sobre o corpus completo.
- Exibe as top-10 palavras por tópico no terminal.
- Saída: `data/processed/topics.csv` + modelo serializado `lda_model.*`.

### Passo 5 — Heatmap temporal

```bash
python visualize/plot_heatmap.py
```

- Saída: `data/output/heatmap_temporal.png`.

### Passo 6 — Ranking de influenciadores

```bash
python visualize/plot_influencers.py
```

- Saída: `data/output/ranking_influencers.png`.

---

## 5. Arquivos de saída

| Arquivo | Descrição |
|---|---|
| `data/raw/<canal>.csv` | Mensagens brutas: `message_id`, `date`, `sender_id`, `text`, `reply_to_msg_id`, `forward_from_channel` |
| `data/processed/graph_interaction.graphml` | Grafo de interação para Gephi |
| `data/processed/graph_cooccurrence.graphml` | Grafo de co-ocorrência para Gephi |
| `data/processed/node_metrics.csv` | Métricas de centralidade + comunidade + PGSI-proxy por canal |
| `data/processed/topics.csv` | Tópico dominante e palavras representativas por canal |
| `data/output/heatmap_temporal.png` | Heatmap volume de mensagens (canal × mês) |
| `data/output/ranking_influencers.png` | Gráfico de barras: PageRank, betweenness e in-degree |

---

## 6. Visualização no Gephi

1. Abra o Gephi e importe `graph_interaction.graphml` via **File → Open**.
2. Aplique o layout **ForceAtlas2** (adequado para redes de escala livre).
3. Mapeie **tamanho dos nós → PageRank** e **cor → comunidade (Louvain)**.
4. A espessura das arestas pode ser proporcional ao peso.

---

## Autores

Daniel Machado, Isabella Vitoria Raymundo, Leonardo Ambrus de Lima — UFRJ
