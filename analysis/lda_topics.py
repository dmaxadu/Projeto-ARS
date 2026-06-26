"""
Pré-processa os textos coletados e executa modelagem de tópicos via LDA (scikit-learn).
Identifica o tópico dominante por canal e exibe as top palavras de cada tópico.

Pré-requisito: executar collect/telegram_collector.py primeiro.

Saídas:
    data/processed/topics.csv       — tópico dominante e palavras por canal
    data/processed/lda_model.pkl    — modelo serializado (LDA + vectorizer)
    Saída no terminal: top-10 palavras por tópico
"""

import logging
import os
import pickle
import re

import nltk
import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

# Baixa stopwords em PT, IT e ES silenciosamente (canais misturam idiomas)
for _lang in ('portuguese', 'italian', 'spanish'):
    nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords  # noqa: E402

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

# ── Parâmetros LDA ────────────────────────────────────────────────────────────
NUM_TOPICOS = 5    # Número de tópicos a extrair (configurável)
NUM_PASSES  = 10   # Iterações de treinamento (max_iter no sklearn)
TOP_WORDS   = 10   # Palavras mais representativas exibidas por tópico

# ── Stopwords ─────────────────────────────────────────────────────────────────
# Stopwords de PT, IT e ES — canais como corvobets e estrelabetoficial misturam idiomas
_STOPWORDS_PT = set(stopwords.words('portuguese'))
_STOPWORDS_IT = set(stopwords.words('italian'))
_STOPWORDS_ES = set(stopwords.words('spanish'))

_STOPWORDS_EXTRA = {
    # Termos do domínio muito frequentes mas pouco discriminantes
    'http', 'https', 'www', 'com', 'jogo', 'bet', 'bets',
    'aposta', 'apostas', 'canal', 'link', 'clique',
    # Ruídos recorrentes do corpus (italiano/inglês — lacasadetips posta conteúdo multilíngue)
    'wowo', 'spa', 'cima', 'vai', 'coupon', 'codice', 'profilo',
    'bonus', 'lucky', 'drive', 'premi', 'biglietti', 'fortuna',
    'questa', 'vittoria', 'ferrari', 'jackpot', 'poker',
    # Italiano adicional identificado no Tópico 4
    'win', 'fino', 'gioco', 'ogni', 'max', 'solo', 'molto',
    'sono', 'fare', 'anche', 'anni', 'bene', 'dove', 'come',
    'cosa', 'vuoi', 'ecco', 'tuoi', 'tutti', 'tutto', 'sempre',
    'ancora', 'dopo', 'prima', 'fatto', 'miei', 'suoi', 'loro',
    'piu', 'più', 'così', 'cosi', 'però', 'pero', 'quindi',
    'qual', 'quello', 'quella', 'questi', 'queste', 'senza',
    # Inglês genérico
    'the', 'and', 'for', 'you', 'are', 'not', 'our', 'from',
    'free', 'new', 'now', 'get', 'use', 'all', 'can',
    # Português informal não coberto pelo corpus NLTK — identificados no Tópico 0
    'pra', 'aqui', 'dia', 'conta', 'hoje', 'boa', 'bom', 'ver',
    'ter', 'ser', 'bem', 'sim', 'ola', 'olá', 'oi', 'aí', 'ai',
    'né', 'ne', 'tá', 'ta', 'tô', 'to', 'tão', 'tao', 'tudo',
    'nada', 'cada', 'vez', 'vez', 'tipo', 'cara', 'gente',
    'coisa', 'mesmo', 'então', 'entao', 'assim', 'agora',
    'aqui', 'ali', 'lá', 'la', 'cá', 'ca', 'daqui', 'daí',
}
TODAS_STOPWORDS = _STOPWORDS_PT | _STOPWORDS_IT | _STOPWORDS_ES | _STOPWORDS_EXTRA

# Padrão de emojis Unicode (blocos mais comuns)
_EMOJI_RE = re.compile(
    '[\U0001F600-\U0001F64F'
    '\U0001F300-\U0001F5FF'
    '\U0001F680-\U0001F6FF'
    '\U0001F1E0-\U0001F1FF'
    '\U00002702-\U000027B0'
    '\U000024C2-\U0001F251]+',
    flags=re.UNICODE,
)


# ── Pré-processamento ─────────────────────────────────────────────────────────

def preprocessar(texto: str) -> list[str]:
    """
    Pré-processa um texto para alimentar o LDA:
      1. Remove URLs, hashtags e emojis
      2. Converte para minúsculas e remove pontuação/números
      3. Filtra stopwords e tokens curtos (< 3 caracteres)

    Hashtags são removidas porque frequentemente formam tokens longos
    concatenados (#jogoresponsável) que poluem o vocabulário do LDA.
    """
    if not isinstance(texto, str) or not texto.strip():
        return []

    texto = re.sub(r'https?://\S+|www\.\S+', '', texto)  # URLs
    texto = re.sub(r'#\S+', '', texto)                   # Hashtags
    texto = _EMOJI_RE.sub('', texto)                      # Emojis
    texto = re.sub(r'[^a-záàâãéèêíïóôõöúüçñ\s]', ' ', texto.lower())

    return [
        t for t in texto.split()
        if len(t) >= 3 and t not in TODAS_STOPWORDS
    ]


def _identity_analyzer(tokens: list[str]) -> list[str]:
    """Analyzer identidade para CountVectorizer — recebe tokens já pré-processados."""
    return tokens


# ── Carregamento ──────────────────────────────────────────────────────────────

def carregar_documentos() -> dict[str, list[list[str]]]:
    """
    Carrega os CSVs de data/raw/ e retorna:
        {canal: [[tokens_msg1], [tokens_msg2], ...]}
    """
    docs: dict[str, list] = {}
    for canal in CANAIS_ALVO:
        caminho = os.path.join(RAW_DIR, f'{canal}.csv')
        if not os.path.exists(caminho):
            logger.warning(f"CSV não encontrado: {caminho}")
            continue

        df    = pd.read_csv(caminho, dtype=str)
        lista = [preprocessar(t) for t in df['text'].fillna('')]
        lista = [d for d in lista if d]

        docs[canal] = lista
        logger.info(f"{canal}: {len(lista)} documentos pré-processados")

    return docs


# ── Treinamento LDA ───────────────────────────────────────────────────────────

def treinar_lda(todos_docs: list[list[str]], num_topicos: int = NUM_TOPICOS):
    """
    Treina o modelo LDA sobre o corpus global usando scikit-learn.

    O CountVectorizer recebe tokens pré-processados diretamente (analyzer=identity).
    min_df=2 descarta tokens que aparecem em menos de 2 documentos;
    max_df=0.5 descarta tokens presentes em mais de 50 % do corpus.

    Returns:
        (vectorizer, lda_model, X_matrix)
    """
    logger.info(f"Treinando LDA: {num_topicos} tópicos, {len(todos_docs)} documentos...")

    # Usa função nomeada em vez de lambda para permitir serialização com pickle
    vectorizer = CountVectorizer(
        analyzer=_identity_analyzer,
        min_df=2,
        max_df=0.5,
    )
    X = vectorizer.fit_transform(todos_docs)

    if X.shape[1] == 0:
        raise ValueError("Vocabulário vazio após filtragem — verifique se há dados suficientes.")

    lda = LatentDirichletAllocation(
        n_components=num_topicos,
        max_iter=NUM_PASSES,
        random_state=42,
        learning_method='batch',
    )
    lda.fit(X)

    logger.info(f"Modelo LDA treinado. Vocabulário: {X.shape[1]} termos.")
    return vectorizer, lda, X


# ── Análise por canal ─────────────────────────────────────────────────────────

def _topico_dominante(docs: list[list[str]], vectorizer, lda) -> int:
    """Retorna o ID do tópico com maior probabilidade média para os documentos de um canal."""
    if not docs:
        return -1

    X_canal          = vectorizer.transform(docs)
    distribuicoes    = lda.transform(X_canal)          # (n_docs, n_topicos)
    media_por_topico = distribuicoes.mean(axis=0)      # (n_topicos,)
    return int(np.argmax(media_por_topico))


def imprimir_topicos(lda, vectorizer) -> None:
    """Exibe as top-10 palavras de cada tópico para inspeção manual."""
    termos = vectorizer.get_feature_names_out()
    logger.info("=== Tópicos identificados pelo LDA ===")
    for idx, componente in enumerate(lda.components_):
        top_idx   = componente.argsort()[: -TOP_WORDS - 1 : -1]
        palavras  = [termos[i] for i in top_idx]
        logger.info(f"  Tópico {idx}: {', '.join(palavras)}")


# ── Pipeline principal ────────────────────────────────────────────────────────

def main() -> None:
    """Executa todo o pipeline de modelagem de tópicos."""
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    docs_por_canal = carregar_documentos()
    if not docs_por_canal:
        logger.error("Nenhum dado encontrado. Execute collect/telegram_collector.py primeiro.")
        return

    todos_docs = [doc for docs in docs_por_canal.values() for doc in docs]

    vectorizer, lda, _ = treinar_lda(todos_docs)
    imprimir_topicos(lda, vectorizer)

    termos = vectorizer.get_feature_names_out()

    # Tópico dominante e palavras representativas por canal
    resultados = []
    for canal, docs in docs_por_canal.items():
        topico   = _topico_dominante(docs, vectorizer, lda)
        palavras = []
        if topico >= 0:
            top_idx  = lda.components_[topico].argsort()[:-6:-1]
            palavras = [termos[i] for i in top_idx]
        resultados.append({
            'canal':                    canal,
            'topico_dominante':         topico,
            'palavras_representativas': ', '.join(palavras),
        })

    df = pd.DataFrame(resultados)
    saida = os.path.join(PROCESSED_DIR, 'topics.csv')
    df.to_csv(saida, index=False)
    logger.info(f"Tópicos por canal salvos em {saida}")
    logger.info(f"\n{df.to_string(index=False)}")

    # Persiste vectorizer + modelo para reutilização em análises futuras
    modelo_path = os.path.join(PROCESSED_DIR, 'lda_model.pkl')
    with open(modelo_path, 'wb') as f:
        pickle.dump({'vectorizer': vectorizer, 'lda': lda}, f)
    logger.info(f"Modelo serializado em {modelo_path}")


if __name__ == '__main__':
    main()
