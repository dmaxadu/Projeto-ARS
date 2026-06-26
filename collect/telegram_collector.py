"""
Coleta de mensagens de canais públicos do Telegram via Telethon.

Uso:
    python collect/telegram_collector.py

Configuração — crie um arquivo .env na raiz do projeto com:
    TELEGRAM_API_ID=<seu_api_id>       # Obtenha em https://my.telegram.org/apps
    TELEGRAM_API_HASH=<seu_api_hash>   # Obtenha em https://my.telegram.org/apps
    TELEGRAM_PHONE=<+55XXXXXXXXXXX>    # Telefone com código do país
"""

import asyncio
import json
import logging
import os

import pandas as pd
from dotenv import load_dotenv
from telethon import TelegramClient
from telethon.tl.functions.channels import JoinChannelRequest
from telethon.tl.types import PeerChannel

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger(__name__)

# ── Carrega credenciais do .env ───────────────────────────────────────────────
load_dotenv()

API_ID   = int(os.getenv('TELEGRAM_API_ID', '0'))
API_HASH = os.getenv('TELEGRAM_API_HASH', '')
PHONE    = os.getenv('TELEGRAM_PHONE', '')

# ── Canais-alvo (usernames públicos sem @) ────────────────────────────────────
CANAIS_ALVO = [
    'aposta10',            # Aposta10 — tips de futebol, basketball, eSports (substitui ortegatips)
    'tipsclubedaposta',    # Clube da Aposta Tips — tipster independente BR
    'lacasadetips',        # educacional + dicas
    'apostasepalpites',    # Apostas e Palpites Futebol — tipster independente BR
    'futnetfc',            # independente multiplataforma
    'estrelabetoficial',   # canal oficial de casa de apostas
    'AcademiaBrasil',      # Academia das Apostas Brasil — educacional
    'esportivabet',        # canal oficial de casa de apostas
]

# ── Parâmetros de coleta ──────────────────────────────────────────────────────
LIMITE_MENSAGENS   = 500   # Máximo de mensagens por canal (altere se necessário)
SLEEP_ENTRE_CANAIS = 3     # Segundos entre canais — respeita rate limit do Telegram
SLEEP_POR_BATCH    = 1     # Segundos a cada 100 mensagens coletadas

# Canais com histórico restrito a membros retornam 0 mensagens.
# Com ENTRAR_NO_CANAL=True o script faz join automático antes de coletar,
# desbloqueando o acesso ao histórico. A conta autenticada passará a seguir
# esses canais — entre manualmente nos canais se preferir controle sobre isso.
ENTRAR_NO_CANAL = True

BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR      = os.path.join(BASE_DIR, 'data', 'raw')
SESSION_PATH = os.path.join(BASE_DIR, 'data', 'telegram_session')


async def _resolver_origem_forward(client, fwd_from, cache_ids: dict) -> str | None:
    """
    Tenta resolver o canal de origem de uma mensagem encaminhada.
    Usa cache local para evitar chamadas repetidas à API do Telegram.
    Retorna o username do canal ou seu ID numérico como string.
    """
    if fwd_from is None:
        return None

    from_id    = getattr(fwd_from, 'from_id', None)
    channel_id = getattr(from_id, 'channel_id', None) if from_id else None

    if channel_id is None:
        return None

    if channel_id in cache_ids:
        return cache_ids[channel_id]

    try:
        entidade = await client.get_entity(PeerChannel(channel_id))
        username = getattr(entidade, 'username', None) or str(channel_id)
        cache_ids[channel_id] = username
        return username
    except Exception:
        # Canal privado ou inacessível — retorna ID numérico
        cache_ids[channel_id] = str(channel_id)
        return str(channel_id)


async def _coletar_canal(
    client,
    canal: str,
    cache_ids: dict,
    limite: int = LIMITE_MENSAGENS,
) -> list[dict]:
    """
    Coleta mensagens de um único canal do Telegram.

    Args:
        client    : TelegramClient autenticado.
        canal     : username público do canal (sem @).
        cache_ids : dicionário {channel_id (int): username (str)} compartilhado.
        limite    : número máximo de mensagens a coletar.

    Returns:
        Lista de dicionários com os campos de saída do CSV.
    """
    logger.info(f"Iniciando coleta de @{canal} (limite={limite})")
    mensagens = []

    try:
        entidade = await client.get_entity(canal)
        cache_ids[entidade.id] = getattr(entidade, 'username', canal)
        logger.info(f"  Canal resolvido — ID={entidade.id}, username=@{cache_ids[entidade.id]}")

        # Entra no canal se necessário para acessar histórico restrito a membros
        if ENTRAR_NO_CANAL:
            try:
                await client(JoinChannelRequest(entidade))
                logger.info(f"  Entrou no canal @{canal} (ou já era membro)")
            except Exception as e_join:
                logger.warning(f"  Não foi possível entrar em @{canal}: {e_join}")

        async for msg in client.iter_messages(entidade, limit=limite):
            forward_from = await _resolver_origem_forward(client, msg.fwd_from, cache_ids)

            reply_to = None
            if msg.reply_to:
                reply_to = getattr(msg.reply_to, 'reply_to_msg_id', None)

            mensagens.append({
                'message_id':           msg.id,
                'date':                 msg.date.isoformat() if msg.date else None,
                'sender_id':            msg.sender_id,
                'text':                 msg.text or '',
                'reply_to_msg_id':      reply_to,
                'forward_from_channel': forward_from,
            })

            if len(mensagens) % 100 == 0 and len(mensagens) > 0:
                logger.info(f"  {len(mensagens)} mensagens coletadas de @{canal}")
                await asyncio.sleep(SLEEP_POR_BATCH)

        logger.info(f"  Concluído @{canal}: {len(mensagens)} mensagens")

    except Exception as e:
        logger.error(f"Erro ao coletar @{canal}: {e}")

    return mensagens


async def main(limite: int = LIMITE_MENSAGENS) -> None:
    """Pipeline principal — itera pelos canais e salva os CSVs em data/raw/."""
    os.makedirs(RAW_DIR, exist_ok=True)

    # Mapeamento compartilhado entre canais para evitar chamadas redundantes
    cache_ids: dict[int, str] = {}

    logger.info("Iniciando cliente Telegram...")
    logger.info("Na 1ª execução será solicitado o código de verificação via SMS/app Telegram.")

    async with TelegramClient(SESSION_PATH, API_ID, API_HASH) as client:
        await client.start(phone=PHONE)
        logger.info("Cliente autenticado com sucesso.")

        for canal in CANAIS_ALVO:
            mensagens = await _coletar_canal(client, canal, cache_ids, limite)

            if mensagens:
                df   = pd.DataFrame(mensagens)
                dest = os.path.join(RAW_DIR, f'{canal}.csv')
                df.to_csv(dest, index=False, encoding='utf-8')
                logger.info(f"Salvo: {dest} ({len(df)} linhas)")
            else:
                logger.warning(f"Nenhuma mensagem coletada para @{canal}")

            logger.info(f"Aguardando {SLEEP_ENTRE_CANAIS}s antes do próximo canal...")
            await asyncio.sleep(SLEEP_ENTRE_CANAIS)

        # Persiste o mapeamento {channel_id: username} para uso em build_graph.py
        meta_path = os.path.join(RAW_DIR, 'channels_metadata.json')
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump({str(k): v for k, v in cache_ids.items()}, f, ensure_ascii=False, indent=2)
        logger.info(f"Metadados de canais salvos em {meta_path}")

    logger.info("Coleta finalizada com sucesso.")


if __name__ == '__main__':
    asyncio.run(main())
