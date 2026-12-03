# 136 — Matriz externa com a VQ densa exata do fold0

## Protocolo antes da avaliação

Completar o contraste externo viável do [125](125-FEBUS_RATE_DISTORTION_BENCHMARK_PLAN.md).
O [79](79-ENCODER_RATE_AND_TILE_WEIGHTING.md#protocolo-externo-de-stress-antes-de-ler-sinais-novos)
fixou seis arquivos SMF externos de desenvolvimento (duas orientações e
três rótulos de excitação), a 20 kHz, `strain rate` em nε/s. Já consumidos,
não são confirmação por sessão. O braço denso de 79 era **fold1**. Aqui
usar o receptor fold0, registry e codec congelados do 111/125, sem ajuste.
Não acessar EDAS, teste fold0 ou os outros registros SMF. Não interpretar
H/V como efeito causal da montagem ou comparar agregados entre acervos.

- Reusar exclusivamente os 12 recortes predefinidos para o contraste de
  busca do 79: janela 10 de cada arquivo, ambos os tiles 512+39 da
  Zone1, 551×1.000 por arquivo. Conferir hashes e produto. Sem seleção
  por amplitude. Pagar geometria e índice de dois tiles em cada arquivo.
- Para manter a mesma entrada e admitir o ORCAS, usar side comum exato
  para NaN/Inf e zeros negativos: posições e palavras uint32, zlib-6;
  substituir essas células por +0 no núcleo e restaurar bits no receptor.
  Cobrar side e CRC em cada frame. A cobertura continua integral; métricas
  em finitos; publicar cobertura especial. Este é um wrapper de interface,
  não o pipeline nativo ORCAS nem uma avaliação da política de preenchimento.
- Pontos ORCAS k=32/64/128/256 e DASPack ε/σ=1/2/32/64 congelados no
  125/126, **sem adaptação no SMF**. Para DASPack e piso NRMSE*, usar
  a mediana não ponderada das escalas P0 dos grupos single-mode históricas
  do 125, σ=100×piso. Essa regra não deriva uma tolerância de produto.
- Reportar bytes/total instalado e NRMSE* macro por arquivo, p90 entre
  canais, SSE, máximo e especiais exatos. Não interpolar empate. A comparação
  prioriza os pontos com bytes próximos à VQ, sem retunar pelos resultados.
  Sem treino. Usar CPU se suficiente. Esta é a última comparação externa
  compatível executável já identificada no escopo de 125.

## Resultado — 25/11/2026

Os seis IDs não aparecem no ajuste ou painel do 125; isso não certifica
sessões independentes. Todos têm o mesmo identificador de instrumento e
dx=0,2 m. O piso histórico foi **1.109,066 nε/s**, sem calibração SMF.
Foi usado o `receiver.pt` do 111 (`54573f0e…`) com seu registry vinculado.
A primeira tentativa parou antes de ler sinais por ausência do módulo
`vqvae` no caminho de importação. A execução válida usou a cópia
histórica do vendor, localizada no snapshot e conferida por hashes.

| Método | Transporte (bpc) | NRMSE* ↓ | P90 médio por arquivo | Total médio com uma instalação |
|---|---:|---:|---:|---:|
| VQ densa fold0 | 0,8760 | 0,6631 | 0,7741 | 114.080.995 B |
| ORC1 `k=32` | 0,5438 | 0,8872 | 0,9324 | 4.589.660 B |
| ORC1 `k=64` | 0,8928 | 0,8167 | 0,8731 | 4.613.696 B |
| ORC1 `k=128` | 1,5191 | 0,7034 | 0,7701 | 4.656.831 B |
| ORC1 `k=256` | 1,9480 | 0,5301 | 0,5961 | 4.686.371 B |
| DASPack ε/σ=1 | 2,8806 | 0,3188 | 0,5391 | 612.520 B |
| DASPack ε/σ=2 | 2,2117 | 0,5805 | 0,8913 | 566.451 B |
| DASPack ε/σ=32 | 1,3749 | 0,9681 | 1,0010 | 508.817 B |
| DASPack ε/σ=64 | 1,3365 | 0,9960 | 1,0011 | 506.168 B |

- **Perto da taxa da VQ:** ORC1 `k=64` gastou **1,91% mais transporte**
  e teve **23,16% mais NRMSE***, pior nos seis arquivos (e também no P90).
  ORC1 `k=32` gastou menos, com **33,80% mais NRMSE***. Nenhum ponto
  DASPack medido chegou a essa faixa de taxa. Não houve empate exato.
- **Mais fidelidade, mais transporte:** ORC1 `k=256` teve **20,07% menos
  NRMSE*** com **122,36% mais bytes**; DASPack ε/σ=1 reduziu **51,92%**
  do NRMSE* com **228,82% mais bytes**. Comparar a instalação por objeto
  inverte a ordem dos tamanhos; não equivale a uma comparação à mesma
  fidelidade. Os máximos físicos medidos e SSE por arquivo estão nos
  artefatos. Nenhum ponto certifica tolerância operacional.
- **Cobertura:** 3.306.000 células por ponto, 3.270.000 finitas e 36.000
  especiais com bits exatos. O side de especiais custou 9.106 B por
  arquivo para cada método. O denominador da taxa inclui todas as células;
  o erro usa só as finitas. Foram redecodificados **54 objetos / 108 tiles**
  persistidos. Passaram 14 testes selecionados, sem novo treino.

**Decisão:** o resultado preserva a VQ como referência de baixo
transporte nas condições deste contraste. A matriz executável do 125 fica
completa; não ampliaremos para outros acervos só para consumir novos
sinais. Diagnóstico de perda física e nova ablação de LR continuam
condicionais, não experimentos pendentes automaticamente autorizados.

[Protocolo e hashes](../results/experiments/external_smf_frozen_vq_codec_matrix_20261125/protocol.json)
e [resultados](../results/experiments/external_smf_frozen_vq_codec_matrix_20261125/results.json).
Reprodução em CPU: `python -m finetuning.run_external_smf_codec_matrix
<diretório novo>`, usando os wheels arquivados em 125/126.
