#!/usr/bin/env bash
# Pipeline completo de Análise de Redes Sociais — apostas online no Telegram
#
# Uso:
#   ./run_pipeline.sh          → roda todos os passos (coleta + análise + visualização)
#   ./run_pipeline.sh --skip-collect  → pula a coleta (útil quando data/raw/ já existe)
#
# Pré-requisito: ative o ambiente virtual antes de rodar
#   source .venv/bin/activate

set -euo pipefail  # Para imediatamente em qualquer erro

SKIP_COLLECT=false
for arg in "$@"; do
  [[ "$arg" == "--skip-collect" ]] && SKIP_COLLECT=true
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# Verifica se o ambiente virtual está ativo
if [[ -z "${VIRTUAL_ENV:-}" ]]; then
  echo "AVISO: nenhum ambiente virtual detectado."
  echo "       Execute 'source .venv/bin/activate' antes de rodar o pipeline."
  echo ""
fi

# ── Passo 1: Coleta ───────────────────────────────────────────────────────────
if [[ "$SKIP_COLLECT" == false ]]; then
  echo "════════════════════════════════════════════════════════"
  echo "  Passo 1/6 — Coleta de mensagens do Telegram"
  echo "  (na 1ª execução será solicitado o código de verificação)"
  echo "════════════════════════════════════════════════════════"
  python3 collect/telegram_collector.py
else
  echo "⏭  Passo 1/6 — Coleta ignorada (--skip-collect)"
fi

# ── Passo 2: Construção dos grafos ────────────────────────────────────────────
echo ""
echo "════════════════════════════════════════════════════════"
echo "  Passo 2/6 — Construção dos grafos"
echo "════════════════════════════════════════════════════════"
python3 process/build_graph.py

# ── Passo 3: Métricas e comunidades ──────────────────────────────────────────
echo ""
echo "════════════════════════════════════════════════════════"
echo "  Passo 3/6 — Métricas de centralidade e PGSI-proxy"
echo "════════════════════════════════════════════════════════"
python3 analysis/metrics.py

# ── Passo 4: Modelagem de tópicos ─────────────────────────────────────────────
echo ""
echo "════════════════════════════════════════════════════════"
echo "  Passo 4/6 — Modelagem de tópicos (LDA)"
echo "════════════════════════════════════════════════════════"
python3 analysis/lda_topics.py

# ── Passo 5: Heatmap temporal ─────────────────────────────────────────────────
echo ""
echo "════════════════════════════════════════════════════════"
echo "  Passo 5/6 — Heatmap temporal"
echo "════════════════════════════════════════════════════════"
python3 visualize/plot_heatmap.py

# ── Passo 6: Ranking de influenciadores ───────────────────────────────────────
echo ""
echo "════════════════════════════════════════════════════════"
echo "  Passo 6/6 — Ranking de influenciadores"
echo "════════════════════════════════════════════════════════"
python3 visualize/plot_influencers.py

echo ""
echo "✓ Pipeline concluído."
echo "  Grafos:       data/processed/*.graphml"
echo "  Métricas:     data/processed/node_metrics.csv"
echo "  Tópicos:      data/processed/topics.csv"
echo "  Visualizações: data/output/*.png"
