# 140 — Quanto do erro da VQ FEBUS pode ser corrigido por um offset?

## Protocolo antes dos valores

O 139 mediu o erro fora da frequência nominal, mas não sua parcela DC.
O 132 encontrou DC importante em velocidade EGS; não pressupor o mesmo
no strain rate FEBUS. Usar **todos** os canais e as 60 janelas do ajuste
do 138, quatro famílias, sem selecionar pela presença de tom. Manter a
VQ fold0 e o waveform integral. Em cada canal/janela o offset ótimo
para SSE é a média de `alvo − reconstrução`. Ao subtrair `n × média²`
do SSE, calcular o melhor NRMSE* possível com essa correção posterior
ao decoder, sem re-encode e supondo offset perfeito/gratuito. Agrupar
os SSEs das duas janelas por canal antes da normalização histórica.
Isto não limita centralização antes do encoder ou outros tipos de correção.

Se o limite otimista não permitir 2% de redução macro de NRMSE*, não
construir um formato de offsets. Se permitir, medir em A/B temporal
dentro do mesmo arquivo o controle sem side incremental: avaliar a
segunda janela usando o offset ótimo da primeira (**somente como
diagnóstico de persistência**; o decoder não conhece o alvo da primeira
janela). Comparar também o custo literal de float32 por canal/janela
ao transporte inicial. Não usar esse custo como limite de entropia.
Sem promoção, novos checks, treino ou inferência de tolerância operacional.

## Resultado

O NRMSE* do 138 foi reproduzido nos 30 arquivos. Um offset perfeito e
gratuito reduziria o macro de **0,349954 para 0,349058 (0,256%)**. A
parcela DC responde por **0,153% do SSE somado**. Esses percentuais
não têm a mesma ponderação: um é macro por família e o outro é físico
pooled. NRMSE* base → ideal: dopada 0,60527 → 0,60467; multicore
0,36456 → 0,36429; multimodo 0,17163 → 0,17034; monomodo
0,25836 → 0,25693. Nenhuma família atingiu sequer 1% de redução.

O limite não chegou ao marco de investimento. Os offsets literais
usariam mais 21.552 B sobre 448.003 B de transporte (+4,81%), sem
framing. Não foi criado um codec de offsets nem usado o diagnóstico
de persistência para escolher intervenções. Os resultados se referem
ao ajuste integral do 138, não especificamente aos canais suportados
na frequência nominal do 139. Não se pode subtrair os percentuais
dos dois relatórios para atribuir o restante a ruído ou harmônicos.

**Decisão:** encerrar a correção aditiva pós-decoder por canal/janela
como caminho para o marco de 2% nesse horizonte. Não é um teste de
centralização antes do encoder. Não iniciar treino ou retunar com os
checks. [Protocolo](../results/experiments/febus_dc_error_opportunity_20261125/protocol.json)
e [resultados por arquivo](../results/experiments/febus_dc_error_opportunity_20261125/results.json).
