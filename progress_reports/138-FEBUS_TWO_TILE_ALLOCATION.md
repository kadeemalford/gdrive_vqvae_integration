# 138 — Alocação exata em dois tiles de ajuste

Antes dos sinais: usar w00/w01 dos 30 arquivos fit do 125, mesmo bloco,
região e canais. A conferência de metadados antes das amplitudes mostrou
que w01 começa na amostra 1052 do primeiro arquivo, não na 1000.
Tratar os dois tiles consecutivos do manifesto como um objeto de acesso
com **100 ms de amostras, não 100 ms contínuos**. Exigir não sobreposição
e cobrar os dois offsets na geometria, sem preencher o intervalo.
Enumerar VQ fold0, ORCAS 32/64/128/256 e DASPack 1/2/32/64 em cada tile.
Usar escala P0 histórica por configuração. Comparar dentro do orçamento
do par VQ no próprio arquivo, com a mesma geometria e índice. Como triagem
otimista, não cobrar novos bytes de seletor nem novos leitores. Somar
SSE por canal nas duas janelas antes do NRMSE*, macro histórico por
arquivo/grupo/família. Separar transporte e custo com instalações
originais usadas uma vez por objeto. Em caso de vantagem de transporte
≥2%, medir também envelope simples com um byte de modo por tile e
verificar se o ganho persiste. Não abrir checks ou promover um seletor
com base apenas no ajuste. CPU, sem treino.

## Resultado

Nos 30 arquivos (quatro famílias, dez grupos), foram avaliadas **2.430
combinações**, a partir de 540 encodes/decodes em 60 tiles.
Com os receptores instalados, **VQ/VQ foi a solução ótima em todos os
30 objetos**: o NRMSE* macro de referência e do melhor menu foi **0,34995**.
Esse valor é do ajuste atual, não do painel 111. Nem a seleção ideal,
isenta do custo de modo, alcança o marco de 2% neste menu e horizonte.
Não há justificativa para implementar o seletor ou abrir os checks.

Quando cada objeto paga suas instalações, o ótimo ideal foi VQ/VQ em
18 arquivos, ORCAS 256/256 em seis e DASPack 1/1 em seis; macro **0,27373**
(-21,78%) sob o teto de bytes **instalados** da VQ. Nenhum par ótimo
precisou misturar codecs. É uma escolha entre receptores de tamanhos
diferentes, não avanço no transporte à mesma taxa. Mesmo neste contrato
não se mediu política generalizável.

Conclusão restrita à escolha de um dos nove pontos por janela, neste
ajuste e neste objeto de dois tiles. Não prova inexistência de estrutura
em objetos longos ou de outras representações. A hipótese de perda física
do 137 permanece condicionada a definir a tarefa e a tolerância antes de
testar uma mudança de objetivo.

[Protocolo congelado](../results/experiments/febus_two_tile_allocation_20261125/protocol.json)
e [todas as combinações](../results/experiments/febus_two_tile_allocation_20261125/results.json).
