"""
Gera um heatmap de calor mostrando o volume de mensagens por canal × mês.

Pré-requisito: executar collect/telegram_collector.py primeiro.

Saída:
    data/output/heatmap_temporal.png
"""

import logging
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ── Caminhos ──────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR    = os.path.join(BASE_DIR, 'data', 'raw')
OUTPUT_DIR = os.path.join(BASE_DIR, 'data', 'output')

CANAIS_ALVO = [
    'aposta10', 'tipsclubedaposta', 'lacasadetips', 'apostasepalpites',
    'futnetfc', 'estrelabetoficial', 'AcademiaBrasil', 'esportivabet',
]


# ── Carregamento ──────────────────────────────────────────────────────────────

def carregar_dados() -> pd.DataFrame:
    """
    Concatena os CSVs de data/raw/ e adiciona a coluna 'ano_mes'
    no formato 'YYYY-MM' para agrupamento temporal.
    """
    frames = []
    for canal in CANAIS_ALVO:
        caminho = os.path.join(RAW_DIR, f'{canal}.csv')
        if not os.path.exists(caminho):
            logger.warning(f"CSV não encontrado: {caminho}")
            continue
        df = pd.read_csv(caminho, dtype=str)
        df['canal'] = canal
        frames.append(df)

    if not frames:
        return pd.DataFrame()

    df_all = pd.concat(frames, ignore_index=True)
    df_all['date'] = pd.to_datetime(df_all['date'], errors='coerce', utc=True)
    df_all = df_all.dropna(subset=['date'])
    df_all['ano_mes'] = df_all['date'].dt.to_period('M').astype(str)

    logger.info(f"Total de mensagens carregadas: {len(df_all)}")
    return df_all


# ── Visualização ──────────────────────────────────────────────────────────────

def gerar_heatmap(df_all: pd.DataFrame) -> None:
    """
    Constrói e salva o heatmap de volume de mensagens (canal × mês).
    As células são anotadas com a contagem exata.
    """
    # Tabela pivô: linhas = canais, colunas = meses, valores = contagem de mensagens
    pivot = (
        df_all.groupby(['canal', 'ano_mes'])
        .size()
        .reset_index(name='mensagens')
        .pivot(index='canal', columns='ano_mes', values='mensagens')
        .fillna(0)
        .astype(int)
    )
    # Ordena as colunas cronologicamente
    pivot = pivot.reindex(sorted(pivot.columns), axis=1)

    n_meses  = pivot.shape[1]
    n_canais = pivot.shape[0]
    logger.info(f"Tabela pivô: {n_canais} canais × {n_meses} meses")

    largura = max(12, n_meses * 0.85)
    altura  = max(4,  n_canais * 0.65)

    fig, ax = plt.subplots(figsize=(largura, altura))
    sns.heatmap(
        pivot,
        ax=ax,
        cmap='YlOrRd',
        annot=True,
        fmt='d',
        linewidths=0.5,
        linecolor='#cccccc',
        cbar_kws={'label': 'Número de mensagens'},
    )

    ax.set_title('Volume de Mensagens por Canal e Mês', fontsize=14, pad=14)
    ax.set_xlabel('Mês', fontsize=11)
    ax.set_ylabel('Canal', fontsize=11)
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    saida = os.path.join(OUTPUT_DIR, 'heatmap_temporal.png')
    fig.savefig(saida, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f"Heatmap salvo em {saida}")


# ── Pipeline principal ────────────────────────────────────────────────────────

def main() -> None:
    """Carrega os dados brutos e gera o heatmap temporal."""
    df_all = carregar_dados()
    if df_all.empty:
        logger.error("Nenhum dado encontrado. Execute collect/telegram_collector.py primeiro.")
        return
    gerar_heatmap(df_all)


if __name__ == '__main__':
    main()
