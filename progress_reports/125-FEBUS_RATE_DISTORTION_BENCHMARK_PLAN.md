# 125 — Onde a VQ densa compensa? Plano de comparação a fidelidade e bytes medidos

**23/11/2026 · Recomendação prospectiva, sem execução experimental.** Após o
[checkpoint 3](PROGRESS_CHECKPOINT_3.md), a próxima avaliação recomendada é
comparar a VQ densa congelada com **um** compressor clássico reproduzível,
nas mesmas amostras FEBUS. O objetivo é descobrir onde o modelo aprendido
preserva melhor o sinal pelo espaço que ocupa e onde um método mais simples
já atende melhor. Isso pode avançar no desenvolvimento existente enquanto se
aguarda acesso a aquisições pareadas monomodo/multimodo.

## 1. O que a comparação acrescenta

O [111](111-FEBUS_TRAIN_INFERENCE_CONTEXT_ALIGNMENT.md) mediu a VQ madura em
**0,49034 de NRMSE\* a 0,69969 bits/célula** em 136 recortes de desenvolvimento.
O [121](121-FEBUS_FIT_ONLY_INSTALLATION_ROUTING_RESULTS.md) mediu **21,75% e
31,82% menos bytes**, mas contra um codificador marginal, com valores já
quantizados idênticos nos dois braços. Esses percentuais não posicionam o
sistema roteado acima ou abaixo da VQ. Já houve controles DCT e preditivos;
a lacuna que justifica este trabalho é uma **comparação externa reproduzível
na vizinhança da taxa da VQ**, com o custo de implantação visível.

| Proposta das [considerações futuras](../consideracoes_futuras.txt) | Prioridade e decisão que informa |
|---|---|
| VQ × clássico | **Executar primeiro, após verificar compatibilidade.** Estabelece um ponto de comparação de engenharia; não define o erro tolerável para o usuário. |
| Modelos de artigos × acervos | **Triar em paralelo.** Começar por um codec executável que reconstrua o waveform; só ampliar a matriz se a primeira comparação for interpretável. |
| Perda física | **Diagnosticar agora; treinar condicionalmente.** Identificar que erro prejudica uma medida científica antes de mudar o objetivo. |
| Mudança de learning rate | **Adiar.** Já existe ablação controlada; reabrir apenas com um diagnóstico de otimização distinto. |

## 2. Primeiro contraste: da seleção do codec ao resultado

**A — Fixar a referência e a população.** Usar o VQ denso transferido do braço A,
fold 0, época 23, `dense_transfer_fold0_weights_p93.pt`, identificado por hash no
[107](107-FEASIBILITY_CONTRACT_AND_EXECUTION_HANDOFF.md). Usar os 136 recortes
históricos do 111, com a largura integral de cada tile, mesmos canais físicos,
ordem, unidades e cobertura. É desenvolvimento já consumido, não confirmação
por sessão. Preservar teste fold0 e EDAS Polyimide/Acrylate. Reutilizar os
streams da referência se origem, geometria, leitor e contagem de bytes
coincidirem; verificar a reprodução do ponto do 111 antes de interpretar
qualquer diferença. Divergência exige conciliação, não novo treino da VQ.

**B — Admitir um clássico pelo que ele entrega.** Primeiro candidato:
[DASPack](https://doi.org/10.1093/gji/ggaf397), pela precisão configurável e
pelo estudo em dados DAS (análise no [106](106-FEBUS_FEASIBILITY_AND_RESEARCH_REDIRECTION.md)).
Antes de abrir o painel, identificar versão/licença e executar encoder e decoder
em um exemplo sintético float32, incluindo canais fracos, constantes e valores
especiais. O leitor deve reconstruir a partir dos bytes entregues, sem acesso
ao original. Se o método arredonda para inteiro, esse passo **é parte da
distorção**: medir o erro após a volta à unidade original. Se exige remover
banda, recortar canais ou omitir escalas sem possibilidade de restaurá-los
sob o contrato, registrar a incompatibilidade. Não substituir o alvo para
reproduzir o número publicado.

**C — Escolher os pontos fora da avaliação.** Usar arquivos de ajuste
disjuntos dos 136 recortes e de seus arquivos de origem. Selecionar por
metadados, sem procurar trechos fáceis. No ajuste, escolher uma pequena grade
de precisões do clássico que procure colocar um ponto abaixo e outro acima
da taxa da VQ; incluir o ponto de taxa mais próxima. Congelar a grade, o
manifesto, o modo de armazenamento, a duração dos objetos, as versões e as
regras de agregação **antes** de avaliar os 136 recortes. Publicar todos os
pontos; se no painel final não houver sobreposição, não retunar a grade nele.

**D — Contar o que chega ao receptor.** Para cada método, publicar:

- **Transporte:** `8 × bytes entregues / células físicas únicas reconstruídas`,
  incluindo cabeçalhos, índices, parâmetros, mapas, escapes e resets.
- **Instalação + transporte:** tamanho medido do pacote de decodificação
  necessário além da plataforma declarada (incluindo pesos ou tabelas), cobrado
  uma vez sobre o mesmo volume de dados. Discriminar dependências e bytes
  compartilhados. O tamanho de um checkpoint de treinamento ou do HDF5 de origem
  não é a taxa do codec. Separar tempo e memória de encode/decode do payload.

**E — Medir o mesmo erro sobre o mesmo sinal.** Primários: bytes completos e
NRMSE\* com piso de calibração congelado. Publicar também erro quadrático em
unidade física, viés, caudas por canal, erro de amplitude e fase por banda,
com suporte definido pelo **alvo** e fração de energia cuja fase desapareceu.
Conferir especiais por bits e qualquer limite absoluto prometido pelo clássico
célula a célula. Mostrar resultados por arquivo, configuração e família antes
da média geral. Uma melhora em RMSE com apagamento de um transiente relevante
é uma troca a explicar. Não suavizar ruído para facilitar a comparação.

## 3. Como o resultado muda a decisão

| Observação nos pontos realmente medidos | Interpretação e próximo passo |
|---|---|
| Um método entrega menos erro sem gastar mais bytes, ou menos bytes sem aumentar erro | Quantificar a vantagem pareada, identificar as famílias que a sustentam e verificar caudas e espectro. Distinguir vantagem de transporte de vantagem após instalação. |
| A liderança muda entre famílias, bandas ou horizontes de instalação | Descrever onde cada método compensa. Uma escolha posterior por configuração precisaria ser feita só no ajuste e pagar sua instalação; não escolher o vencedor olhando o painel final. |
| Menos erro custa mais bytes, ou os pontos não se sobrepõem | Publicar o compromisso medido. Não interpolar entre coortes nem alegar vitória a taxa igual. |
| Comparação tecnicamente inválida ou reprodução da VQ divergente | Publicar o bloqueio e seus artefatos. Ausência de ponto comparável não é resultado negativo sobre o algoritmo. |

Os marcos do [114](114-FEBUS_DEPLOYMENT_DECISION_AUDIT.md) — **2–3% menos
NRMSE\*** sem mais bytes ou **3–5% menos bytes** à mesma fidelidade — orientam
o investimento. Não são tolerâncias físicas, nem substituem critérios dos
estudos anteriores. Uma vantagem menor, pareada e estável, continua reportável.

## 4. O que vem depois, e sob qual condição

**Comparação com artigos.** Para cada candidato, registrar produto físico,
banda armazenada, fibras e sessões de treino conhecidas, pesos, disponibilidade
do coder e pré-processamento. Montar uma matriz **modelo × acervo compatível**
que inclua a VQ FEBUS. Primeiro avaliar pesos congelados: isso mede
transferência. Se a pergunta passar a ser adaptabilidade, fazer uma segunda
comparação, com mesmos arquivos de ajuste e orçamento declarado, mantendo
sessões inteiras fora do ajuste. Não misturar os dois resultados. Um modelo
treinado no próprio acervo não é um teste externo nesse acervo. Quando cada
fibra vem de um laboratório distinto, a diferença envolve instrumento,
montagem e excitação. O pareamento buscado no Aquistore serviria para reduzir
essa ambiguidade; os dados pareados ainda não integram o painel.

**Perda física.** Primeiro usar as reconstruções já disponíveis e perguntar ao
responsável pela aplicação que erro mudaria sua interpretação: amplitude de um
pico, fase numa banda, viés ou perda de um evento fraco? Se o problema for,
por exemplo, subestimação recorrente de picos, fixar definição de pico pelo
alvo, unidade e tolerância antes de um treino. Comparar **uma** modificação
da perda com o objetivo atual, nos mesmos pesos iniciais, geometria, exemplos
e updates; verificar bytes, ruído de fundo e demais métricas. O [85](85-OBJECTIVE_ALIGNMENT_ABLATION.md)
testou MSE contra MSE/L1 no compacto: **0,27% menos RMSE e 0,83% mais bytes**.
Esse resultado não testa uma perda orientada a transientes, mas desaconselha
trocar a fórmula sem uma falha demonstrada.

**Learning rate.** No [81](81-LR_SCHEDULE_PAIRED_RESULTS.md), o cosine reduziu
o RMSE do compacto em **0,16–0,32%** frente aos controles constantes de mesma
dose, com mais bytes. Isso não encerra todo scheduler para a VQ densa; sem
evidência de instabilidade ou de parada prematura nessa referência, a repetição
tem menor poder de decisão do que a comparação a bytes medidos.

**Primeira entrega esperada:** manifesto do painel e do ajuste, verificação
da identidade da VQ, diagnóstico de compatibilidade do clássico e grade de
precisões congelada. Só então executar e acrescentar **a este relatório**
curvas medidas, bytes por componente, falhas e decisão. Não há resultado novo
de codec nesta etapa de planejamento.

## 5. Execução e resultado primário — 23/11/2026

O DASPack BSD-3-Clause foi compilado do commit
`ec268cd5abdfb52511d6e9eadc8188871e817200`, sem alterações no Rust.
O modo nativo `Uniform` recebe float64 (conversão exata do float32),
com passo float32; o wrapper devolve float32 na unidade original e
transporta escapes exatos quando necessário. Não filtra. Passaram 76
casos sintéticos, incluindo constantes, canais estreitos e valores especiais.
Os 136 streams VQ, modelos, geometria, hashes dos NPZ e resultados previamente
decodificados foram auditados para reutilização; não houve novo forward da VQ.
O [plano congelado](../results/experiments/febus_daspack_benchmark_20261123/protocol.json)
e sua [seleção](../results/experiments/febus_daspack_benchmark_20261123/selection.json)
preservam arquivos, código e grade. Ajuste: 30 arquivos sem os checks,
2.694.000 células; primeira janela por ordenação canônica de caminho.
A taxa estabilizou perto de 1,326 bpc no ajuste. Os dois pontos mais próximos
do alvo de 0,69969 ficaram acima dele e foram congelados antes do painel.

| Método | ε/σ_cal | Transporte | NRMSE\* | Instalação |
|---|---:|---:|---:|---:|
| VQ densa | — | **0,69969 bpc** | **0,49034** | 114.010.264 B |
| DASPack | 32 | 1,31280 bpc | 0,99911 | 403.724 B |
| DASPack | 64 | 1,31278 bpc | 0,99966 | 403.724 B |

**Sem comparação a taxa igual:** nesses pontos, a VQ entrega menos erro
com menos bytes de transporte; a instalação do DASPack é muito menor. O
agregado de 136 recortes já consumidos não prova generalização. Ambos os
pontos do DASPack passaram o limite absoluto em 12.799.000 células por
ponto e foram redecodificados a partir dos artefatos. Os
[resultados completos](../results/experiments/febus_daspack_benchmark_20261123/results.json)
incluem links por precisão, com métricas por família e canal; o protocolo
antes de resultados foi preservado no diretório do ensaio.

Reprodução: usar o wheel Linux x86-64 / CPython 3.12 arquivado junto aos
artefatos, com `--no-deps`, e executar `python -m
finetuning.run_febus_daspack_benchmark freeze --wheel <wheel> --output <novo>`
seguido de `evaluate` com os mesmos argumentos. Para recompilar, usar o
commit acima, Rust 1.100.0 e o `daspack-Cargo.lock` arquivado. A versão
compilada e o wheel têm SHA-256 no
[registro de integridade](../results/experiments/febus_daspack_benchmark_20261123/completion_audit.json)
e no plano, respectivamente. Os tempos por tile são diagnósticos locais,
não um contraste de throughput ou de memória contra a VQ.

## 6. Contraste secundário: custo à fidelidade próxima e diagnóstico de framing

**Protocolo antes da execução deste contraste:** manter versão, wrapper,
split, grade das dez precisões, geometria e contabilidade da etapa anterior.
No ajuste, escolher **um ponto de cada lado** do NRMSE\* histórico da VQ
(0,49034), priorizando a menor distância à referência, com desempate pela
menor razão ε/σ. Se só houver um lado, usar apenas seu ponto mais próximo.
Congelar antes de abrir os waveforms de avaliação para esse contraste. O
painel é o mesmo da comparação primária: estudo secundário de desenvolvimento,
não confirmação independente nem substituição do resultado anterior.
Medir ainda, sem sinais reais, os bytes de tiles todos zero nas mesmas formas,
como diagnóstico de custo do stream na configuração padrão, não limite universal.

Se existir ponto do clássico com NRMSE\* igual ou menor, calcular
o volume de equilíbrio a partir das diferenças de instalação e bpc medidos,
explicitando que é projeção sob taxa estável e resets inalterados. Não exigir
que métricas físicas diferentes sejam equivalentes por terem NRMSE\* parecido.

**Resultado:** o ajuste selecionou ε/σ = 1 e 2, com NRMSE\* de 0,46712 e
0,61444, respectivamente. Nenhum atingiu a fidelidade macro da VQ no painel de
avaliação. Não se refinou a grade usando os checks.

| Método | Transporte | NRMSE\* | Total com instalação |
|---|---:|---:|---:|
| VQ densa | **0,69969 bpc** | **0,49034** | 115.129.685 B |
| DASPack, ε/σ = 1 | 1,57936 bpc | 0,78284 | 2.930.509 B |
| DASPack, ε/σ = 2 | 1,38927 bpc | 0,91905 | 2.626.381 B |

- **A métrica muda a leitura.** A ε/σ = 1, o DASPack ficou atrás em NRMSE\*
  em todas as quatro famílias, mas o SSE físico somado caiu **8,99%**
  contra a VQ (3,575×10¹⁷ versus 3,928×10¹⁷). O erro de magnitude relativo
  no suporte do alvo também caiu nas três bandas agregadas; em contrapartida,
  a fração de energia suportada cuja fase ficou ausente aumentou nas três.
  SSE e espectro agregado pesam mais as amostras de alta energia; NRMSE\*
  dá peso aos canais e grupos. Não chamar a troca de vitória física global.
- **Custo do formato medido:** um painel sintético zerado com exatamente
  as mesmas larguras, 1.000 amostras por tile e os mesmos bytes de
  geometria ocupou **2.100.280 B (1,31278 bpc)**. É o mesmo tamanho do
  ponto mais grosseiro nos dados reais, mesmo sem informação do sinal
  sintético para transmitir. Isso identifica um custo da configuração e
  granularidade usadas, não um limite de taxa do DASPack em qualquer
  configuração ou de compressão de DAS.
- **Sem volume de equilíbrio a fidelidade comparável:** a instalação mede
  ~114 MB na VQ e 0,404 MB no DASPack; incluir uma instalação no painel
  curto muda a ordem dos tamanhos, mas nenhum ponto clássico medido atingiu
  NRMSE\* comparável. Também não há cobertura em taxa igual. Não extrapolar
  um empate inexistente nem selecionar uma precisão nova pelos checks.

[Resultados secundários](../results/experiments/febus_daspack_benchmark_20261123/fidelity_secondary/results.json),
[seleção por fidelidade](../results/experiments/febus_daspack_benchmark_20261123/fidelity_secondary/selection.json)
e [controle zerado](../results/experiments/febus_daspack_benchmark_20261123/fidelity_secondary/synthetic_zero_cost.json).
Contando os dois contrastes, **544 streams DASPack redecodificados**, sobre
quatro precisões no mesmo painel; não são 544 trechos independentes.

## 7. Triagem de codecs de artigos e decisão

| Candidato | Evidência conferida | Decisão para FEBUS integral |
|---|---|---|
| [ORCAS](https://github.com/RomanPavelkin/orcas), `7722625e` | O código público inclui dicionário, níveis de quantização e encoder/decoder. O exemplo remove média e filtra; a base foi treinada com dados reamostrados para 100 Hz. O teste de geometria com zeros e os 136 formatos mostra que o particionador padrão 16×64 mantém 11.381.760 das 12.799.000 células (88,93%), deixando **sete tiles sem nenhum patch**. | Melhor candidato para uma futura **adaptação explícita** da interface, não execução direta do exemplo: preservar cobertura via padding contabilizado, não filtrar e fazer a inversão de escalas com side pago. A compatibilidade geométrica sozinha não prova transferência da base treinada. Nenhum score de waveform foi medido. |
| [ZipDAS](https://github.com/AI4EPS/ZipDAS), `ca404cfe` | Caminhos de encode/decode e treino públicos; nenhum checkpoint neural rastreado na árvore consultada. O loader tem clipping por percentil. | Sem pesos verificáveis, não há braço congelado; não comparar taxas só após clipping ou iniciar treino de substituição sem outro protocolo. |
| [STeP-C](https://arxiv.org/abs/2611.17126v1) | Arquitetura e implantação descritas, com filtragem e métricas em sinal normalizado. Não foi localizado pacote público de pesos e codec da versão avaliada. | Referência de desenho, não concorrente quantitativo no painel atual. |

**Decisão:** manter a VQ como referência para baixo bitrate com instalação
compartilhada. O resultado não sustenta declarar que ela domina os métodos
clássicos em geral, nem que o clássico é a escolha para objetos curtos à
mesma fidelidade. O contraste do SSE com o NRMSE\* reforça a pendência de F0:
definir se a aplicação precisa proteger sobretudo canais fracos, picos ou
fase antes de escolher outra função de perda. Não reabrir LR nem F4-A com
estes resultados. Não abrir teste fold0 nem reservas EDAS para resolver uma
questão de comparabilidade de codec. As medições novas foram feitas em CPU,
sem treino ou uso de GPU.

**Verificações e sincronização:** 23 testes unitários/de regressão passaram,
além dos 76 controles sintéticos. Código, testes, wheel e resultados resumidos
foram sincronizados em `~/source/das_febus/gdrive_vqvae_integration`:
[27 caminhos verificados](../results/remote_setup/febus125_daspack_sync_1795483108165166011.json),
sem copiar o relatório, dados brutos, pesos VQ ou streams da avaliação.

## 8. Estado das etapas seguintes — 25/11/2026

- **Comparação no domínio original:** DASPack neste relatório e ORCAS
  com cobertura integral no [126](126-FEBUS_ORCAS_FULL_COVERAGE_BENCHMARK.md).
  Nenhum deles substitui a referência VQ perto de 0,70 bpc. O [128](128-FEBUS_ORCAS_COEFFICIENT_ATTRIBUTION.md)
  limita a aposta em retunar só o quantizador ORCAS; o [129](129-FEBUS_VQ_ORCAS_INSTALLATION_ENVELOPE.md)
  distingue economia reversível de instalação de avanço de taxa–distorção.
- **Transferência:** [130](130-EXTERNAL_FORGE_ORCAS_DASPACK_TRANSFER.md) e
  [131](131-EXTERNAL_EGS_ORCAS_DASPACK_REPLICATION.md) mostram que o
  resultado entre pontos congelados muda entre FORGE e EGS. No EGS, o
  ganho do ORCAS com nível médio transmitido se repetiu em bytes e
  NRMSE* ([134](134-EXTERNAL_EGS_CENTERED_ORCAS_CATALOG_TEST.md)), mas a
  guarda P90 falhou em um início; garantir o mesmo teto absoluto que o
  DASPack custou mais bytes no desenho do [135](135-EXTERNAL_EGS_ORCAS_ABSOLUTE_ERROR_GUARD.md).
  O [136](136-EXTERNAL_SMF_FROZEN_VQ_CODEC_MATRIX.md) é o contraste com
  a VQ exata do fold0 no painel externo compatível de desenvolvimento.
  Não extrapolar para efeitos da fibra, sessões independentes ou produto.
- **Perda física:** diagnóstico exploratório no
  [127](127-FEBUS_F0_APPLICATION_DECISION.md); sem tarefa e tolerância
  definidas, não há critério prospectivo para treinar outra perda.
- **LR / adaptação neural:** sem evidência nova de instabilidade ou parada
  prematura, e sem desenho de adaptação com validação por sessão que
  resolva uma pergunta remanescente. Não iniciar nenhum desses braços
  apenas para prolongar a sequência. Pesos verificáveis de ZipDAS/STeP-C
  e dados pareados do Aquistore continuam sem admissão.

**Fechamento:** as etapas hoje executáveis do 125 foram concluídas. As
condicionais acima não serão iniciadas sem nova evidência ou definição
da tarefa. Preservar o documento congelado original e suas identidades
nos artefatos; esta seção é um índice retrospectivo de decisões.
