"""
Gera um gráfico de barras horizontais comparando os canais simultaneamente
por PageRank, Betweenness Centrality e In-Degree (três barras por canal).

As três métricas são normalizadas em [0, 1] via min-max para permitir
comparação visual na mesma escala.

Pré-requisito: executar analysis/metrics.py primeiro.

Saída:
    data/output/ranking_influencers.png
"""

import logging
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ── Caminhos ──────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')
OUTPUT_DIR    = os.path.join(BASE_DIR, 'data', 'output')


# ── Utilitários ───────────────────────────────────────────────────────────────

def _normalizar(serie: pd.Series) -> pd.Series:
    """Normaliza uma série para [0, 1] via min-max."""
    mn, mx = serie.min(), serie.max()
    if mx == mn:
        return pd.Series([0.5] * len(serie), index=serie.index)
    return (serie - mn) / (mx - mn)


# ── Visualização ──────────────────────────────────────────────────────────────

def gerar_grafico(df: pd.DataFrame) -> None:
    """
    Constrói e salva o gráfico de barras horizontais do ranking de influenciadores.
    As barras de cada canal são agrupadas: PageRank | Betweenness | In-Degree.
    """
    df = df.copy()
    df['pr_n']  = _normalizar(df['pagerank'])
    df['bc_n']  = _normalizar(df['betweenness'])
    df['ind_n'] = _normalizar(df['in_degree'])

    # Ordena do maior para o menor PageRank (barra mais comprida no topo)
    df = df.sort_values('pr_n', ascending=True).reset_index(drop=True)

    canais = df['canal'].tolist()
    n      = len(canais)
    y      = np.arange(n)
    h      = 0.25  # altura de cada barra

    fig, ax = plt.subplots(figsize=(10, max(5, n * 0.75)))

    ax.barh(y + h,  df['pr_n'],  h, label='PageRank',              color='#2196F3', alpha=0.85)
    ax.barh(y,      df['bc_n'],  h, label='Betweenness Centrality', color='#FF5722', alpha=0.85)
    ax.barh(y - h,  df['ind_n'], h, label='In-Degree',              color='#4CAF50', alpha=0.85)

    ax.set_yticks(y)
    ax.set_yticklabels(canais, fontsize=10)
    ax.set_xlabel('Score normalizado [0 – 1]', fontsize=11)
    ax.set_title('Ranking de Influenciadores por Métrica de Centralidade', fontsize=13, pad=14)
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(axis='x', linestyle='--', alpha=0.35)
    ax.set_xlim(0, 1.08)

    # Anotações com os valores brutos de PageRank
    for i, row in df.iterrows():
        ax.text(
            row['pr_n'] + 0.01,
            i + h,
            f"{row['pagerank']:.4f}",
            va='center',
            fontsize=7.5,
            color='#1565C0',
        )

    plt.tight_layout()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    saida = os.path.join(OUTPUT_DIR, 'ranking_influencers.png')
    fig.savefig(saida, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"Gráfico de influenciadores salvo em {saida}")


def _gerar_grafico_pgsi(df: pd.DataFrame) -> None:
    """Gráfico de fallback quando o grafo está vazio: ranking só por PGSI-proxy."""
    df = df.copy()
    df['pgsi_proxy'] = pd.to_numeric(df['pgsi_proxy'], errors='coerce').fillna(0)
    df = df.sort_values('pgsi_proxy', ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(8, max(3, len(df) * 0.6)))
    ax.barh(df['canal'], df['pgsi_proxy'], color='#FF5722', alpha=0.85)
    ax.set_xlabel('Score PGSI-proxy (ocorrências de risco / total de msgs)', fontsize=10)
    ax.set_title('Score PGSI-proxy por Canal\n(métricas de rede indisponíveis — grafo vazio)', fontsize=12)
    ax.grid(axis='x', linestyle='--', alpha=0.35)
    plt.tight_layout()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    saida = os.path.join(OUTPUT_DIR, 'ranking_influencers.png')
    fig.savefig(saida, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"Gráfico alternativo (PGSI-proxy) salvo em {saida}")


# ── Pipeline principal ────────────────────────────────────────────────────────

def main() -> None:
    """Carrega as métricas e gera o gráfico de ranking de influenciadores."""
    caminho = os.path.join(PROCESSED_DIR, 'node_metrics.csv')
    if not os.path.exists(caminho):
        logger.error(f"Arquivo não encontrado: {caminho}\nExecute analysis/metrics.py primeiro.")
        return

    df = pd.read_csv(caminho)

    colunas_necessarias = {'canal', 'pagerank', 'betweenness', 'in_degree'}
    faltando = colunas_necessarias - set(df.columns)
    if faltando:
        logger.warning(
            f"Colunas ausentes em node_metrics.csv: {faltando}\n"
            "  Isso acontece quando o grafo de interação ficou vazio (sem arestas entre canais).\n"
            "  Causa provável: canais com histórico restrito retornaram 0 mensagens na coleta.\n"
            "  Solução: rode collect/telegram_collector.py com ENTRAR_NO_CANAL=True para\n"
            "  ganhar acesso ao histórico, depois refaça process/build_graph.py e analysis/metrics.py.\n"
            "  Gerando gráfico com score PGSI-proxy como métrica alternativa..."
        )
        # Gera gráfico alternativo só com PGSI-proxy quando centralidade não está disponível
        if 'pgsi_proxy' in df.columns and not df.empty:
            _gerar_grafico_pgsi(df)
        return

    # Garante tipos numéricos
    for col in ('pagerank', 'betweenness', 'in_degree'):
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    gerar_grafico(df)


if __name__ == '__main__':
    main()
