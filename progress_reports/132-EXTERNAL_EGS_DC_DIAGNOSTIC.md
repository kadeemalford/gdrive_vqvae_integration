# 132 — Diagnóstico do ORCAS em velocidade: componente DC

## Protocolo antes da execução

O 131 encontrou NRMSE* muito alto para ORCAS no EGS. Hipótese: o nível
médio por canal consome capacidade de uma base aprendida com remoção de
média, prejudicando a reprodução das flutuações. Testar **somente em A/B**
para diagnosticar representação; não testar em C/D nem propor uma nova
grade. Usar k=64 e 256, o mesmo dicionário, dois frames de 1.000 por
janela, mesmo suporte/quantizador e piso σ/100. Medir a fração de energia
do alvo devida à média por frame e a fração de SSE do ORCAS devida ao
viés médio de cada canal/frame.

A intervenção única retira a média float32 por canal/frame, a codifica
literalmente (4 B por canal), e a restaura após decodificação. Medir o
erro contra o **waveform original**, incluindo ruído e DC. Não normalizar
o alvo da métrica pelo sinal centrado. Mostrar bytes dos frames de ambos
os braços (sem geometria/instalação comuns; o diagnóstico não é um formato
de entrega final), NRMSE*, P90 e SSE na unidade nativa. Como controle,
mostrar o DASPack ε/σ=1 e 2 do protocolo 131 nos mesmos trechos de ajuste.
A hipótese de oportunidade só avança se o ORCAS centrado tiver menos
bytes de frames e menor NRMSE* que o **mesmo** ponto DASPack nos dois
inícios de gravação, sem piorar P90. Ausência de vitória não refuta o
diagnóstico de DC. Mesmo vitória no ajuste não autoriza declarar
generalização: C/D já foram consumidos na triagem anterior.

## Resultado em A/B

**99,77%/99,81% da energia quadrática do alvo** estava na média por
canal/frame. Para ORC1 bruto `k=64`, o viés médio respondeu por
**75,21%/75,61% do SSE**. Centralizar e enviar a média reduz também
o erro não explicado pelo viés, pois a seleção de coeficientes muda.
O subtrair/somar float32 não é uma identidade bit a bit; não há
declaração de representação lossless das flutuações.

| Ponto | Bytes de frames A / B | NRMSE* A / B | P90 A / B |
|---|---:|---:|---:|
| ORC1 `k=64` bruto | 104.152 / 104.375 | 14,210 / 15,413 | 17,720 / 19,262 |
| ORC1 `k=64` com média paga | 113.377 / 113.314 | 0,457 / 0,471 | 0,506 / 0,515 |
| ORC1 `k=256` bruto | 267.187 / 267.715 | 13,013 / 14,130 | 16,755 / 18,139 |
| ORC1 `k=256` com média paga | 270.274 / 270.417 | 0,306 / 0,308 | 0,361 / 0,348 |
| DASPack ε/σ=1 | 170.996 / 170.886 | 0,579 / 0,630 | 0,566 / 0,611 |
| DASPack ε/σ=2 | 165.639 / 165.391 | 1,170 / 1,258 | 1,303 / 1,402 |

**O critério de oportunidade passou no ajuste.** Para `k=64`, frente a
DASPack ε/σ=1, a economia foi de **33,70%/33,69%** nos frames e de
**21,08%/25,37%** no NRMSE*, com P90 menor nas duas gravações. O
diagnóstico diferencia erro de representação de custo do empacotamento,
sem atribuir o contraste FORGE/EGS somente a DC. Não usar C/D para
promover a intervenção. O [133](133-EXTERNAL_EGS_CENTERED_ORCAS_CONFIRMATION.md)
congela a comparação em outros inícios do mesmo instrumento.

[Protocolo](../results/experiments/external_egs_dc_diagnostic_20261124/protocol.json)
e [resultados](../results/experiments/external_egs_dc_diagnostic_20261124/results.json).
