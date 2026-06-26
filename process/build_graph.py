"""
Constrói dois grafos a partir dos dados brutos coletados:

  Camada 1 — Grafo de interação (DiGraph ponderado):
      Aresta A → B quando o canal A encaminhou ou mencionou o canal B.
      Peso = número de ocorrências.

  Camada 2 — Grafo de co-ocorrência (Graph não-direcionado ponderado):
      Aresta A—B quando A e B compartilham hashtags ou termos de nicho.
      Peso = total de co-ocorrências.

Pré-requisito: executar collect/telegram_collector.py primeiro.

Saídas em data/processed/:
    graph_interaction.graphml   + _edges.csv + _nodes.csv
    graph_cooccurrence.graphml  + _edges.csv + _nodes.csv
"""

import json
import logging
import os
import re
from collections import defaultdict

import networkx as nx
import pandas as pd

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ── Caminhos ──────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR       = os.path.join(BASE_DIR, 'data', 'raw')
PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')

# ── Configuração ──────────────────────────────────────────────────────────────
CANAIS_ALVO = [
    'aposta10', 'tipsclubedaposta', 'lacasadetips', 'apostasepalpites',
    'futnetfc', 'estrelabetoficial', 'AcademiaBrasil', 'esportivabet',
]

PESO_MINIMO = 2  # Arestas com peso abaixo disso são removidas

# Termos de casas de apostas usados como features de co-ocorrência
TERMOS_APOSTAS = [
    'betano', 'sportingbet', 'bet365', 'estrelabet', 'betnacional',
    'pixbet', 'superbet', 'betfair', 'novibet', 'betsson',
    'greensbets', 'br4bet', 'esportivabet', 'brazino',
]

# Hashtag presente em até este número de canais é considerada de nicho;
# acima disso é genérica demais para discriminar comunidades.
MAX_CANAIS_POR_HASHTAG = 7


# ── Utilitários ───────────────────────────────────────────────────────────────

def _extrair_mencoes(texto: str, canais: set) -> list[str]:
    """Extrai @usernames que correspondem a canais da nossa lista."""
    if not isinstance(texto, str):
        return []
    return [m.lower() for m in re.findall(r'@([A-Za-z0-9_]+)', texto) if m.lower() in canais]


def _extrair_hashtags(texto: str) -> list[str]:
    """Extrai todas as hashtags de um texto, em minúsculas."""
    if not isinstance(texto, str):
        return []
    return [h.lower() for h in re.findall(r'#[A-Za-z0-9_]+', texto)]


# ── Carregamento ──────────────────────────────────────────────────────────────

def carregar_dados() -> tuple[dict, dict]:
    """
    Carrega os CSVs de data/raw/ e o mapeamento de IDs de canais.

    Returns:
        dados     : {canal: DataFrame}
        id_to_usr : {str(channel_id): username} — para resolver IDs numéricos
    """
    dados = {}
    for canal in CANAIS_ALVO:
        caminho = os.path.join(RAW_DIR, f'{canal}.csv')
        if os.path.exists(caminho):
            df = pd.read_csv(caminho, dtype=str)
            df['canal'] = canal
            dados[canal] = df
            logger.info(f"Carregado {canal}: {len(df)} mensagens")
        else:
            logger.warning(f"CSV não encontrado: {caminho}")

    id_to_usr = {}
    meta_path = os.path.join(RAW_DIR, 'channels_metadata.json')
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            id_to_usr = json.load(f)  # {str(id): username}

    return dados, id_to_usr


# ── Construção dos grafos ─────────────────────────────────────────────────────

def construir_grafo_interacao(dados: dict, id_to_usr: dict) -> nx.DiGraph:
    """
    Grafo de interação direcionado e ponderado (Camada 1).
    Aresta A → B: canal A encaminhou ou mencionou canal B.
    """
    G = nx.DiGraph()
    G.add_nodes_from(CANAIS_ALVO)

    canais_set = set(CANAIS_ALVO)
    peso: dict[tuple, int] = defaultdict(int)

    for canal_src, df in dados.items():
        for _, row in df.iterrows():
            # Interações via encaminhamento
            fwd = str(row.get('forward_from_channel') or '').strip()
            # Resolve IDs numéricos para username usando o metadado
            if fwd.lstrip('-').isdigit():
                fwd = id_to_usr.get(fwd, fwd)
            destino = fwd.lower().lstrip('@')
            if destino and destino in canais_set and destino != canal_src:
                peso[(canal_src, destino)] += 1

            # Interações via menção no texto
            for mencionado in _extrair_mencoes(str(row.get('text', '')), canais_set):
                if mencionado != canal_src:
                    peso[(canal_src, mencionado)] += 1

    for (src, tgt), w in peso.items():
        if G.has_edge(src, tgt):
            G[src][tgt]['weight'] += w
        else:
            G.add_edge(src, tgt, weight=w, layer='interaction')

    logger.info(f"Grafo de interação: {G.number_of_nodes()} nós, {G.number_of_edges()} arestas")
    return G


def construir_grafo_coocorrencia(dados: dict) -> nx.Graph:
    """
    Grafo de co-ocorrência não-direcionado e ponderado (Camada 2).
    Aresta A—B: canais A e B compartilham hashtags ou termos de nicho.
    """
    G = nx.Graph()
    G.add_nodes_from(CANAIS_ALVO)

    # Coleta todos os termos (hashtags + termos de apostas) por canal
    termos_por_canal: dict[str, list] = {c: [] for c in CANAIS_ALVO}
    for canal, df in dados.items():
        for texto in df['text'].fillna(''):
            termos_por_canal[canal].extend(_extrair_hashtags(texto))
            texto_lower = texto.lower()
            for termo in TERMOS_APOSTAS:
                if termo in texto_lower:
                    termos_por_canal[canal].append(termo)

    # Para cada termo, registra em quais canais aparece
    canais_por_termo: dict[str, set] = defaultdict(set)
    for canal, termos in termos_por_canal.items():
        for t in set(termos):
            canais_por_termo[t].add(canal)

    # Filtra termos de nicho: mínimo 2 canais, máximo MAX_CANAIS_POR_HASHTAG
    termos_nicho = {
        t for t, cns in canais_por_termo.items()
        if 2 <= len(cns) <= MAX_CANAIS_POR_HASHTAG
    }
    logger.info(f"Termos de nicho identificados: {len(termos_nicho)}")

    # Conta co-ocorrências entre pares de canais
    co: dict[tuple, int] = defaultdict(int)
    for canal, termos in termos_por_canal.items():
        for t in termos:
            if t in termos_nicho:
                for outro in canais_por_termo[t]:
                    if outro != canal:
                        par = tuple(sorted([canal, outro]))
                        co[par] += 1

    for (a, b), w in co.items():
        if G.has_edge(a, b):
            G[a][b]['weight'] += w
        else:
            G.add_edge(a, b, weight=w, layer='cooccurrence')

    logger.info(f"Grafo de co-ocorrência: {G.number_of_nodes()} nós, {G.number_of_edges()} arestas")
    return G


# ── Pós-processamento e exportação ────────────────────────────────────────────

def filtrar_e_limpar(G: nx.Graph, peso_min: int = PESO_MINIMO) -> nx.Graph:
    """Remove arestas com peso < peso_min e nós que ficarem isolados."""
    remover = [(u, v) for u, v, d in G.edges(data=True) if d.get('weight', 0) < peso_min]
    G.remove_edges_from(remover)
    G.remove_nodes_from(list(nx.isolates(G)))
    logger.info(f"  Após filtragem: {G.number_of_nodes()} nós, {G.number_of_edges()} arestas")
    return G


def exportar(G: nx.Graph, nome_base: str) -> None:
    """Exporta o grafo em GraphML (para Gephi) + edge list e node list em CSV."""
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    # GraphML
    nx.write_graphml(G, os.path.join(PROCESSED_DIR, f'{nome_base}.graphml'))

    # Edge list CSV: campos source, target, weight, layer
    arestas = [
        (u, v, d.get('weight', 1), d.get('layer', ''))
        for u, v, d in G.edges(data=True)
    ]
    pd.DataFrame(arestas, columns=['source', 'target', 'weight', 'layer']).to_csv(
        os.path.join(PROCESSED_DIR, f'{nome_base}_edges.csv'), index=False
    )

    # Node list CSV
    pd.DataFrame([{'node': n, **d} for n, d in G.nodes(data=True)]).to_csv(
        os.path.join(PROCESSED_DIR, f'{nome_base}_nodes.csv'), index=False
    )

    logger.info(f"Exportados: {nome_base}.graphml  +  _edges.csv  +  _nodes.csv")


# ── Pipeline principal ────────────────────────────────────────────────────────

def main() -> None:
    """Executa o pipeline completo de construção dos dois grafos."""
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    logger.info("Carregando dados brutos...")
    dados, id_to_usr = carregar_dados()

    if not dados:
        logger.error("Nenhum dado encontrado em data/raw/. Execute collect/telegram_collector.py primeiro.")
        return

    logger.info("Construindo Camada 1 — grafo de interação...")
    g_int = construir_grafo_interacao(dados, id_to_usr)
    g_int = filtrar_e_limpar(g_int)
    exportar(g_int, 'graph_interaction')

    logger.info("Construindo Camada 2 — grafo de co-ocorrência...")
    g_coo = construir_grafo_coocorrencia(dados)
    g_coo = filtrar_e_limpar(g_coo)
    exportar(g_coo, 'graph_cooccurrence')

    logger.info("Ambos os grafos construídos com sucesso.")


if __name__ == '__main__':
    main()
