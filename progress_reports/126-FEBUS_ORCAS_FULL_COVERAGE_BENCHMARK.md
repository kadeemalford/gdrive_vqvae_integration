# 126 — ORCAS com cobertura integral no FEBUS

## Protocolo antes da leitura do painel

Pergunta: o dicionário publicado do ORCAS é competitivo em taxa–distorção
quando o alvo é o waveform FEBUS integral, na unidade armazenada, e não um
sinal filtrado? Reusar a VQ madura do 111 e o ajuste/painel do 125: 30 arquivos
de ajuste disjuntos e 136 recortes de 43 arquivos de desenvolvimento. Não
abrir novo teste, fold0 reservado nem EDAS. Sem treino ou seleção por check.

**Método.** Fixar ORCAS `7722625ea40b2ece4c696a30ddf7a6dc987627c2`, dicionário
ortogonal e Lloyd–Max de 20 níveis fornecidos (sem reajuste, apesar de o
exemplo declarar `Q=16`). Manter projeção float32, top-k em módulo,
quantização publicada, suporte `sc_encode` e codificação Huffman. Adaptar
somente interface e wire (`ORC1`, Huffman canônico por recorte, sem pickle
no stream). Usar o máximo absoluto por canal como no exemplo (canal zero
fica zero), transportar os float32 de escala e restaurar unidade. Sem remoção
de média, filtro, clipping de entrada, mudança de produto ou reamostragem.
O quantizador lossy continua tendo níveis extremos; quantificar valores
selecionados fora do intervalo dos níveis, sem confundir isso com recorte
de amostras. Padding zero apenas à direita/ao fim nos eixos espacial e
temporal até múltiplos de 16/64, removido depois da inversão; todos os bits
gerados pelas posições preenchidas entram na conta e só células adquiridas
entram no denominador. Um recorte por frame; erro não é limitado por amostra.
Não é reprodução da aplicação nativa do ORCAS. A base foi aprendida a 100 Hz;
no FEBUS de 20 kHz os mesmos 64 índices cobrem 3,2 ms, não 640 ms.

**Gate sintético.** Todas as formas do painel mais formas degeneradas/de
fronteira; verificar layout contra particionador publicado sobre formas já
preenchidas, mapeamento exato de posições e células de padding, escalas
incluindo zero, formato/CRC, igualdade de suporte/símbolos e reconstrução
direta versus leitura do frame, em baixo e alto k. Verificar modo de
símbolo único acima de 255 ocorrências. Rejeitar não finitos explicitamente,
sem descartar amostras. Falha impede abrir sinais até a correção verificável.

**Seleção.** Em CPU, grade k = 1, 2, 4, 8, 16, 32, 64, 128, 256, 584,
635, 1024 (inclui tamanhos correspondentes ao 0,57 do artefato e ao 0,62
do exemplo). Selecionar no ajuste o ponto mais próximo de cada lado de
0,69969 bpc e de cada lado do NRMSE* 0,49034, usando os valores exatos
da VQ. Se um lado estiver vazio, não preencher com decisão do painel;
desempatar por menor k e unir pontos repetidos. Congelar seleção e hashes
antes de decodificar sinais do painel. Mostrar todos os pontos medidos no
ajuste e só os selecionados no painel; não interpolar empate nem retunar.

**Contabilidade e leitura.** Incluir suporte, símbolos, tabelas Huffman,
escalas, dimensões, checksum e geometria histórica; cobrar separadamente
na instalação dicionário, níveis publicados, reader e wheel do bitarray.
Python/Torch/NumPy e SO são infraestrutura comum como no 125; geometria
segue o mesmo contrato do painel. Usar o NRMSE* macro, as guardas por grupo
e as mesmas métricas de amplitude, fase suportada, SSE e caudas do 125.
Relatar distinção entre instalações compartilhada e autocontida. A meta
incremental do 125 não é tolerância operacional. O painel é consumido:
mesmo um resultado positivo seria evidência de desenvolvimento, não uma
confirmação independente.

## Resultado — 24/11/2026

**Preflight aprovado:** 132 casos em 22 formas, incluindo todas as larguras
do painel, canal zero, fronteiras espaciais/temporais e um recorte de uma
célula. A posição de cada célula sobrevive ao padding/recorte, e a
reconstrução do frame reproduz bit a bit o cálculo direto **com perda**.
O modo de símbolo único preservou 1.024 posições, e a adulteração de CRC e
o não finito foram rejeitados. ORC1 é admissível para este painel finito,
não para o contrato completo de especiais do F0: não tem escape exato para
NaN/inf/zero negativo. Os 544 streams DASPack do mesmo painel não continham
escapes, o que confirma a ausência desses casos na coorte avaliada. A
primeira tentativa de avaliação parou antes de abrir os waveforms: importar
o particionador havia regravado um `.pyc` rastreado a montante. A avaliação
usou um checkout limpo do mesmo commit, com `PYTHONDONTWRITEBYTECODE=1`, sem
alterar protocolo ou seleção.

No ajuste (2.694.000 células), foram medidos os 12 pontos. Os lados da taxa
selecionaram **32/64**, e os lados do NRMSE* selecionaram **128/256**.
Em 12.799.000 células de avaliação por ponto:

| Codec / k | Transporte (bpc) | NRMSE* ↓ | Total com instalação |
|---|---:|---:|---:|
| VQ densa | 0,69969 | 0,49034 | 115.129.685 B |
| ORC1 / 32 | 0,45433 | 0,83631 | 5.268.685 B |
| ORC1 / 64 | 0,84197 | 0,75743 | 5.888.862 B |
| ORC1 / 128 | 1,54186 | 0,64131 | 7.008.594 B |
| ORC1 / 256 | 2,04218 | 0,47728 | 7.809.040 B |

- **Perto da taxa da VQ:** `k=32` poupou 35,07% de transporte com 70,56%
  mais NRMSE*. `k=64` gastou 20,33% mais transporte e teve 54,47% mais
  NRMSE*. Em ambos, todas as famílias pioraram. Não há empate medido
  exatamente em 0,69969 bpc e não se interpola a curva.
- **Perto da fidelidade macro:** `k=256` reduziu NRMSE* em **2,66%** com
  **191,87% mais transporte**. Melhorou dopada (0,61102→0,51340), multicore
  (0,56961→0,51598) e multimodo (0,46355→0,44971), mas monomodo piorou
  **35,59%** (0,31716→0,43002). O SSE físico somado foi 13,75% maior.
  O p90 por canal piorou em três configurações monomodo, com destaque
  para Configuration 7 (0,498→0,756). A energia sem fase caiu nas três
  bandas agregadas, mas o erro de amplitude suportada e a penalidade
  de fase subiram em 1–5 e 5–10 kHz; ambos caíram abaixo de 1 kHz.
- **Implantação:** instalação ORC1 de **4.541.810 B** (4.194.432 B de base,
  595 B de níveis, 6.480 B de reader, 340.303 B de wheel), contra
  114.010.264 B da VQ. Se a aplicação aceitar as diferenças físicas
  entre os pontos e as taxas com os mesmos resets se mantiverem, as
  projeções de bytes de `k=256` e VQ se cruzam em **652,3 milhões de
  células** (≈63,7 s ilustrativos a 512 canais/20 kHz). Isso não certifica
  equivalência, taxa de acesso, latência nem estabilidade em sessões novas.
- Em `k=64`, **70,2%** dos bytes de transporte foram suporte; já em `k=256`
  só os símbolos usaram **1.424.211 B**, mais que o stream VQ completo
  (1.119.421 B). Retirar o suporte desse empacotamento não bastaria para
  atingir a taxa VQ em `k=256`. Não é um limite sobre codificação conjunta
  ou outra base. O diagnóstico [128](128-FEBUS_ORCAS_COEFFICIENT_ATTRIBUTION.md)
  separa a perda de quantização da truncagem no ajuste.

**Decisão:** a VQ densa mantém a referência de transporte de baixo bitrate.
ORC1 `k=256` é um ponto de comparação útil para **objetos curtos**, desde
que a aplicação aceite explicitamente suas regressões; não é promoção
generalista nem evidência de melhoria de taxa–distorção. Não ampliar
matriz externa com métodos sem pesos verificáveis ou produtos incompatíveis.

[Protocolo congelado](../results/experiments/febus_orcas_benchmark_20261124/protocol.json),
[preflight](../results/experiments/febus_orcas_benchmark_20261124/synthetic.json),
[seleção](../results/experiments/febus_orcas_benchmark_20261124/selection.json),
[resultados](../results/experiments/febus_orcas_benchmark_20261124/results.json) e
[auditoria dos 544 frames](../results/experiments/febus_orcas_benchmark_20261124/completion_audit.json).
Reproduzir em CPU com `python -m finetuning.run_febus_orcas_benchmark`,
estágios `freeze` e `evaluate`, `--upstream <checkout limpo>`,
`--wheel <wheel arquivado>` e `--output <diretório novo>`. Usar
`PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`. Os
26 testes selecionados passaram, além do preflight. Nenhum treino,
novo forward VQ, teste fold0 ou reserva EDAS.
