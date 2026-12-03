# 137 — Próximas hipóteses de fidelidade por bit no FEBUS

**Recomendação prospectiva, sem execução.** O [125](125-FEBUS_RATE_DISTORTION_BENCHMARK_PLAN.md)
está encerrado. A pergunta desta proposta é se há como reduzir erro a
**orçamento total de transporte constante**, preservando o waveform armazenado,
incluindo ruído, nas quatro famílias. Referência: VQ densa fold0 do 111.

## 1. Medir a oportunidade de redistribuir bits antes de construir um seletor

O [126](126-FEBUS_ORCAS_FULL_COVERAGE_BENCHMARK.md) mostrou que ORCAS `k=32`
compra economia à custa de erro; `k=256` melhora o macro com muito mais
transporte e piora monomodo. O [136](136-EXTERNAL_SMF_FROZEN_VQ_CODEC_MATRIX.md)
mostrou que pontos de maior fidelidade do DASPack também existem, mas não
são baratos. Nenhum destes resultados demonstra que misturar pontos melhora
a VQ. A hipótese é que **o erro adicional por byte poupado em alguns tiles
seja menor que o erro evitado ao gastar aqueles bytes em outros**.

- **Triagem, CPU, somente ajuste FEBUS.** Usar os arquivos de ajuste do 125.
  Antes dos valores, fixar seleção por metadados, resets e cobertura, referência
  única e pontos existentes: VQ, ORCAS k=32/64/128/256 e DASPack ε/σ=1/2/32/64.
  Medir VQ no mesmo ajuste; 0,69969 bpc é a âncora histórica no painel do 111,
  não o orçamento medido em outra coorte. Estabelecer primeiro se o orçamento
  pode ser compartilhado entre tiles de um mesmo objeto. Não transferir bytes
  entre arquivos de clientes ou sessões independentes para fabricar um ganho.
  Se houver apenas um tile por arquivo, obter janelas de ajuste adicionais por
  regra fixa, sem tocar no check. Se não houver suporte dentro do objeto,
  não testar redistribuição nesse horizonte.
- **Limite otimista explícito.** Atribuir retrospectivamente a melhor combinação
  de pontos do menu no ajuste, sem exceder os bytes da VQ no mesmo objeto.
  Para chamá-la de limite, usar otimização exata ou relaxação com limite
  demonstrado; uma heurística que falha não exclui oportunidade. Preservar
  a agregação física histórica (somar SSE por canal antes de formar NRMSE*).
  Não fazer média de NRMSEs por tile no lugar do macro original. Reportar
  dois cenários: receptores já instalados e objeto com cada instalação
  efetivamente usada paga uma vez. O limite só vale para este menu e horizonte.
- **Somente se houver margem:** construir um encoder que mede erro no original
  e na reconstrução local dos candidatos e escolhe sob o orçamento. O encoder
  tem acesso ao original; o decoder recebe identificador de modo, comprimentos,
  mapas e todos os parâmetros indispensáveis. Contar esses bytes, fallback
  VQ, custo de múltiplos encodes e tempo de buffer. Respeitar o acesso por
  tile; uma seleção offline por objeto não é um resultado de streaming causal.
  Congelar a política no ajuste e verificar em arquivos disjuntos, sem
  selecionar pelo painel já consumido. Isto difere do 121, que alternava
  codificadores entrópicos para a **mesma** reconstrução quantizada.
- **Decisão:** se nem o limite comportar o marco de 2–3% menos NRMSE* aos
  mesmos bytes, não treinar um roteador para perseguir esse marco. Registrar
  ganhos menores se consistentes. Se a vantagem vier só de literais, de uma
  família, ou de deslocar regressão para piores canais, não promovê-la como
  melhoria generalista. Ganho operacional exige medição do stream real.

## 2. Identificar uma falha física recuperável antes de mudar a perda

Em paralelo, nas reconstruções de ajuste da VQ, medir por família/configuração
o erro nas bandas com suporte do alvo, energia com fase ausente, viés e
caudas. Exemplo de hipótese a testar **somente se o uso a justificar**:
a amplitude de transientes bem definidos é sistematicamente subestimada
e essa falha altera a medida científica. O primeiro teste é de sinal
(viés de pico com sinal, atraso em amostras e erro no fundo), não de treino.
Definir detector, banda, limiar e janelas **pelo alvo** antes de avaliar;
sem rótulos ou definição física adequada, não chamar picos de eventos.

Se a falha se repetir entre arquivos e o responsável definir uma tolerância,
comparar **uma** mudança da perda com o controle, nos mesmos pesos,
geometria, exposição e orçamento de bytes. Não premiar denoising: medir o
fundo contra a própria realização original e preservar os especiais. Se a
falha não aparecer, ou se o ganho físico vier de gastar mais bytes, não
promover. O ganho de centralização no EGS foi em velocidade com DC dominante;
não pressupor o mesmo mecanismo em strain rate FEBUS.

## 3. Confirmação e critérios comuns

Reservar novas sessões por arquivo bruto e proveniência. Para o objetivo
generalista, buscar repetição das quatro famílias; Configuration 8 isolada
serve à pergunta específica do [122](122-FEBUS_ROUTING_CONFIRMATION_PREFLIGHT.md),
não à confirmação das quatro. Manter teste fold0 e EDAS preservados. Publicar
resultado pareado por arquivo, família e configuração, P90 entre canais,
máximo, SSE e espectro; separar transporte de instalação e declarar qualquer
limite absoluto. Os marcos de 2–3% menos erro sem mais bytes ou 3–5% menos
bytes com fidelidade preservada são de investimento, não tolerâncias de uso.
Sem novo indício, não priorizar LR, mais epochs, ajuste de ORCAS, envelopes
ou correção literal de caudas.
