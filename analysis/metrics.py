"""
Calcula métricas de centralidade, detecta comunidades via Louvain
e computa o score PGSI-proxy (indicador computacional de jogo problemático)
para cada canal.

Pré-requisito: executar process/build_graph.py primeiro.

Saída:
    data/processed/node_metrics.csv
"""

import logging
import os
import re

import community as community_louvain
import networkx as nx
import pandas as pd

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ── Caminhos ──────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR       = os.path.join(BASE_DIR, 'data', 'raw')
PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')

CANAIS_ALVO = [
    'aposta10', 'tipsclubedaposta', 'lacasadetips', 'apostasepalpites',
    'futnetfc', 'estrelabetoficial', 'AcademiaBrasil', 'esportivabet',
]

# Palavras e expressões associadas a comportamento problemático de jogo (PGSI-proxy).
# Inclui dois grupos:
#   (1) Indicadores de sofrimento — aparecem em fóruns de usuários
#   (2) Linguagem de promoção de risco — aparecem em canais de broadcast que incentivam
#       apostas irresponsáveis (ganhos garantidos, recuperação de perdas, etc.)
PALAVRAS_RISCO = [
    # ── Grupo 1: sofrimento / dependência ─────────────────────────────────────
    "perdi tudo", "viciado", "não consigo parar", "dívida",
    "emprestado", "desespero", "sem dinheiro", "apostei tudo",
    "precisando de ajuda", "ludopatia", "endividado", "perdi demais",
    "quero parar", "fiquei no zero", "tô quebrado", "tô lascado",
    "tô endividado", "apostas compulsivas", "perder tudo",
    # ── Grupo 2: promoção de risco (broadcast) ─────────────────────────────────
    "ganho garantido", "lucro garantido", "ganhos garantidos",
    "método infalível", "estratégia infalível", "resultado garantido",
    "nunca erra", "100% de acerto", "acerto garantido",
    "recuperar perdas", "recupere suas perdas", "recuperação de banca",
    "aposta tudo", "vai tudo", "entrada total", "banca toda",
    "dobrar a banca", "triplicar", "multiplicar sua banca",
    "oportunidade única", "não pode perder", "imperdível",
    "sem risco", "risco zero", "investimento seguro",
]


# ── Carregamento ──────────────────────────────────────────────────────────────

def _carregar_grafo() -> nx.Graph:
    """
    Carrega o grafo de interação (Camada 1). Se ele estiver vazio (sem arestas),
    usa o grafo de co-ocorrência (Camada 2) como fallback para que as métricas
    de centralidade sejam computadas sobre uma estrutura não-trivial.
    """
    caminho_int = os.path.join(PROCESSED_DIR, 'graph_interaction.graphml')
    caminho_coo = os.path.join(PROCESSED_DIR, 'graph_cooccurrence.graphml')

    if not os.path.exists(caminho_int):
        raise FileNotFoundError(
            f"Grafo não encontrado: {caminho_int}\n"
            "Execute process/build_graph.py primeiro."
        )

    G = nx.read_graphml(caminho_int)
    logger.info(f"Grafo de interação: {G.number_of_nodes()} nós, {G.number_of_edges()} arestas")

    if G.number_of_edges() == 0 and os.path.exists(caminho_coo):
        logger.warning(
            "Grafo de interação sem arestas (canais não se referenciam mutuamente). "
            "Usando grafo de co-ocorrência para métricas de centralidade."
        )
        G = nx.read_graphml(caminho_coo)
        logger.info(f"Grafo de co-ocorrência: {G.number_of_nodes()} nós, {G.number_of_edges()} arestas")

    return G


# ── Métricas ──────────────────────────────────────────────────────────────────

def calcular_metricas(G: nx.Graph) -> dict:
    """
    Calcula graus, PageRank, betweenness centrality, coeficiente de clustering
    e comunidade Louvain. Funciona tanto com DiGraph (Camada 1) quanto com
    Graph não-direcionado (Camada 2, quando usada como fallback).

    Para grafos não-direcionados, in_degree e out_degree são substituídos
    pelo grau simples.
    """
    logger.info("Calculando métricas de centralidade...")

    dirigido = isinstance(G, nx.DiGraph)
    G_und    = G.to_undirected() if dirigido else G
    metricas: dict[str, dict] = {}

    # Graus: entrada/saída para DiGraph, grau simples para Graph
    for node in G.nodes():
        if dirigido:
            metricas[node] = {
                'canal':      node,
                'in_degree':  G.in_degree(node),
                'out_degree': G.out_degree(node),
            }
        else:
            metricas[node] = {
                'canal':     node,
                'in_degree': G.degree(node),   # campo mantido para compatibilidade com plot_influencers
                'degree':    G.degree(node),
            }

    # PageRank — funciona em grafos direcionados e não-direcionados
    if G.number_of_edges() > 0:
        pr = nx.pagerank(G_und, weight='weight')
    else:
        uniform = 1.0 / max(G.number_of_nodes(), 1)
        pr = {n: uniform for n in G.nodes()}
    for n, v in pr.items():
        metricas[n]['pagerank'] = round(v, 6)

    # Betweenness centrality — calculado sobre o grafo não-direcionado para consistência
    bc = nx.betweenness_centrality(G_und, weight='weight', normalized=True)
    for n, v in bc.items():
        metricas[n]['betweenness'] = round(v, 6)

    # Coeficiente de clustering — grafo não-direcionado
    cl = nx.clustering(G_und, weight='weight')
    for n, v in cl.items():
        metricas[n]['clustering'] = round(v, 6)

    # Detecção de comunidades via Louvain — grafo não-direcionado
    if G_und.number_of_edges() > 0:
        particao = community_louvain.best_partition(G_und, weight='weight', random_state=42)
    else:
        particao = {n: 0 for n in G.nodes()}
    for n, com_id in particao.items():
        metricas[n]['community'] = com_id

    logger.info("Métricas calculadas.")
    return metricas


# ── Score PGSI-proxy ──────────────────────────────────────────────────────────

def calcular_pgsi_proxy(metricas: dict) -> dict:
    """
    Calcula o score PGSI-proxy por canal:
        score = (ocorrências de palavras de risco) / (total de mensagens)

    A normalização pelo número de mensagens permite comparar canais
    com volumes de publicação diferentes.
    """
    logger.info("Calculando score PGSI-proxy...")

    for canal in CANAIS_ALVO:
        caminho = os.path.join(RAW_DIR, f'{canal}.csv')

        if not os.path.exists(caminho):
            if canal in metricas:
                metricas[canal]['pgsi_proxy'] = 0.0
            continue

        df    = pd.read_csv(caminho, dtype=str)
        total = len(df)

        if total == 0:
            if canal in metricas:
                metricas[canal]['pgsi_proxy'] = 0.0
            continue

        textos   = df['text'].fillna('').str.lower()
        contagem = sum(
            textos.str.contains(re.escape(p), na=False).sum()
            for p in PALAVRAS_RISCO
        )

        score = round(contagem / total, 4)

        if canal not in metricas:
            # Canal foi removido como isolado — inclui mesmo assim para registro
            metricas[canal] = {'canal': canal}
        metricas[canal]['pgsi_proxy'] = score

    logger.info("Score PGSI-proxy calculado.")
    return metricas


# ── Pipeline principal ────────────────────────────────────────────────────────

def main() -> None:
    """Calcula todas as métricas e salva node_metrics.csv."""
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    G       = _carregar_grafo()
    metricas = calcular_metricas(G)
    metricas = calcular_pgsi_proxy(metricas)

    df = pd.DataFrame(list(metricas.values()))
    # Garante que 'canal' seja a primeira coluna
    outras = [c for c in df.columns if c != 'canal']
    df     = df[['canal'] + outras]

    saida = os.path.join(PROCESSED_DIR, 'node_metrics.csv')
    df.to_csv(saida, index=False)
    logger.info(f"Métricas salvas em {saida}")
    logger.info(f"\n{df.to_string(index=False)}")


if __name__ == '__main__':
    main()
