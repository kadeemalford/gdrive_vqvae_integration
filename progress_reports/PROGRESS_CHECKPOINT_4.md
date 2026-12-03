# PROGRESS CHECKPOINT 4 — Comparação de codecs e fidelidade para detecção submarina

**Consolidação: 02/12/2026.** Continuidade do [checkpoint 3](PROGRESS_CHECKPOINT_3.md).
Cobre os **26 relatórios de 125 a 150**, pela numeração do [índice](README.md).

**Resultado geral:** a **VQ densa fold0** manteve a melhor relação entre
tamanho e erro perto da sua taxa de operação nos painéis FEBUS e monomodo
externo. Os outros métodos têm instalações menores e, em alguns pontos,
obtêm menos erro ao transmitir mais dados. No EGS, separar e codificar a
média do sinal tornou o ORCAS competitivo com o DASPack naquele acervo.
No OOI, um ensaio com eventos injetados mostrou outra dimensão da fidelidade:
o mesmo detector encontrou **6 de 8 eventos no original e 3 de 8 após a VQ**.
Nenhum modelo neural novo foi treinado nesta rodada.

## Guia de leitura: métodos, dados e métricas

| Método | Como representa o sinal |
|---|---|
| **VQ densa fold0** | Rede neural com quantização vetorial. O encoder escolhe códigos discretos para representar o sinal; o decoder neural usa esses códigos para reconstruí-lo. Usamos a versão congelada do [111](111-FEBUS_TRAIN_INFERENCE_CONTEXT_ALIGNMENT.md). |
| **[DASPack](https://doi.org/10.1093/gji/ggaf397)** | Codec clássico, sem rede neural ou pesos treinados. No modo testado, arredonda amostras numa grade uniforme e comprime os inteiros resultantes. O parâmetro `ε` é o limite de erro absoluto verificado por amostra; `ε/σ` o expressa em relação a uma escala de calibração do sinal. |
| **[ORCAS](https://github.com/RomanPavelkin/orcas)** | Representação esparsa com dicionário aprendido, sem rede neural. Projeta cada bloco numa base fixa, transmite as posições e os valores quantizados dos `k` maiores coeficientes e reconstrói a partir deles. O **ORC1** é a adaptação usada aqui para preservar todos os canais e tempos, inclusive bordas. |

**De onde vieram os dados:**

- **FEBUS:** 136 recortes já conhecidos, de 43 arquivos do corpus de
  desenvolvimento. São os mesmos recortes para os três métodos.
- **Monomodo externo (SMF, *single-mode fiber*):** seis HDF5 do Google Drive,
  em `DAS → EDAS Comparison`, nas subpastas
  [Horizontal → SMF](https://drive.google.com/drive/folders/1yPne4kWlsdk0EmvaB7yKYG_j0Dz3uMN0) e
  [Vertical → SMF](https://drive.google.com/drive/folders/1W6DT5HDAD37iiCpD-EWcdg9z_3LBo2l-).
  Elas contêm o conjunto de 36 arquivos SMF separado do painel FEBUS.
  No [79](79-ENCODER_RATE_AND_TILE_WEIGHTING.md#protocolo-externo-de-stress-antes-de-ler-sinais-novos),
  foram escolhidos pelos metadados: horizontal e vertical, cada uma com os
  rótulos de excitação 200, 1.000 e 10.000 Hz. Leituras parciais por HTTP
  extraíram o segundo central do primeiro bloco dos HDF5. O [136](136-EXTERNAL_SMF_FROZEN_VQ_CODEC_MATRIX.md)
  reaproveitou uma janela de **50 ms, nos 551 canais da Zone1**, por arquivo.
  A taxa de amostragem é **20 kHz** em todos. É desenvolvimento externo ao
  painel FEBUS, sem independência de aquisição demonstrada.
- **Utah FORGE e EGS Collab:** acervos públicos de pesquisa geotérmica.
  **EGS** significa *Enhanced Geothermal Systems* (sistemas geotérmicos
  aprimorados). Nesta síntese, EGS se refere ao
  [Experimento 2 do EGS Collab](https://gdr.openei.org/submissions/1606),
  medido por um Terra15 em velocidade (m/s), a 36 kHz. O painel FORGE
  armazena taxa de deformação (*strain rate*), a 1 kHz.
- **OOI (*Ocean Observatories Initiative*):** HDF5 brutos do cabo Sul
  baixados do [servidor público da Universidade de Washington](http://piweb.ooirsn.uw.edu/das/data/Optasense/SouthCable/TransmitFiber/),
  da [campanha de novembro de 2021](https://doi.org/10.58046/5J60-FJ89).
  O [manifesto](../results/experiments/ooi_snr_pick_replay_20261201/raw_sources.json)
  registra URLs, tamanhos e hashes. Os ensaios de compressão usaram trechos
  do bruto de 04/11/2021 às 02:04:14 UTC, a 200 Hz. Os
  [mapas e anotações NOAA](https://doi.org/10.25921/v2vh-8w16) são outro
  produto da campanha, usado na trilha de chamadas naturais.

**Como ler os números:** **bpc** é o número de bits transferidos por amostra
de um canal, incluindo os metadados que acompanham os dados. Para calcular
o **NRMSE\***, medimos a raiz do erro quadrático médio (RMSE) por canal,
dividimos pela variabilidade do sinal original (com um piso para canais
muito quietos) e agregamos os erros normalizados. Menor é melhor nas duas
métricas. **P90** é o valor abaixo do qual ficam aproximadamente 90% dos
erros por canal; **SSE** soma os erros quadráticos e pode dar mais peso aos
sinais de maior amplitude. Compare os métodos **dentro de cada painel**:
o conteúdo e a agregação variam entre acervos.

## 1. O que a VQ ganha e o que custa, contra codecs executáveis

A referência é o receptor congelado da VQ densa fold0 do
[111](111-FEBUS_TRAIN_INFERENCE_CONTEXT_ALIGNMENT.md). No painel FEBUS de
136 recortes, todos os braços preservam a cobertura avaliada e o alvo
armazenado. Os pontos clássicos foram escolhidos no ajuste, sem interpolar
empates de taxa e sem usar teste ou reservas.

![Pontos medidos de transporte e erro: a VQ tem menor erro perto da sua taxa nos dois painéis](figures/checkpoint4_rate_distortion.png)

Cada marcador é um ponto medido; dois pontos DASPack do painel FEBUS
quase coincidem na figura. O canto inferior esquerdo combina menos
bytes e menos erro. O gráfico exclui a instalação do decoder.

| Painel | Método | Transporte (bpc ↓) | NRMSE\* (↓) |
|---|---|---:|---:|
| FEBUS | **VQ densa** | **0,69969** | **0,49034** |
| FEBUS | ORCAS `k=32` | 0,45433 | 0,83631 |
| FEBUS | ORCAS `k=64` | 0,84197 | 0,75743 |
| FEBUS | ORCAS `k=256` | 2,04218 | 0,47728 |
| FEBUS | DASPack `ε/σ=1` | 1,57936 | 0,78284 |
| Monomodo externo | **VQ densa** | **0,8760** | **0,6631** |
| Monomodo externo | ORCAS `k=64` | 0,8928 | 0,8167 |
| Monomodo externo | ORCAS `k=256` | 1,9480 | 0,5301 |
| Monomodo externo | DASPack `ε/σ=1` | 2,8806 | 0,3188 |

- **FEBUS** ([125](125-FEBUS_RATE_DISTORTION_BENCHMARK_PLAN.md), [126](126-FEBUS_ORCAS_FULL_COVERAGE_BENCHMARK.md)):
  o ORCAS `k=32` transmitiu menos que a VQ, com erro maior. O `k=256`
  reduziu o erro médio entre grupos em **2,66%**, mas com **191,87% mais
  transporte** e erro **35,59% maior** no grupo monomodo FEBUS. Nenhum
  ponto DASPack medido chegou perto de 0,70 bpc; até um controle com
  entrada zerada ocupou 1,31278 bpc na configuração testada.
- **Monomodo externo** ([136](136-EXTERNAL_SMF_FROZEN_VQ_CODEC_MATRIX.md)):
  o ORCAS `k=64`, ponto mais próximo da taxa VQ, usou **1,91% mais bytes**
  e teve **23,16% mais erro**, com piora nos seis arquivos. ORCAS `k=256`
  e DASPack `ε/σ=1` reduziram o erro médio com **122%** e **229%** mais
  transporte, respectivamente.

### Como fica um recorte real

![Mapa de tempo e canal do sinal original e das reconstruções VQ, ORCAS e DASPack](figures/checkpoint4_smf_reconstruction.png)

É o primeiro arquivo do manifesto do [136](136-EXTERNAL_SMF_FROZEN_VQ_CODEC_MATRIX.md),
na ordem já fixada: horizontal, rótulo de excitação de 200 Hz. Os três
painéis foram redecodificados dos arquivos comprimidos do ensaio e
conferidos contra as métricas registradas para esse recorte. Cores e
eixos são compartilhados; a escala de amplitude satura no percentil 98
do módulo do original **só para visualização**, e cinza indica amostras
não finitas. As taxas no título são deste recorte, não médias. O DASPack
aparece no ponto mais fiel medido, bem acima da taxa da VQ.

**Comparabilidade e avanço de engenharia.** O particionador original do ORCAS
retinha 88,93% do painel FEBUS. O ORC1 preservou as bordas e recortes estreitos
com padding, cobrou as escalas e reconstruiu na unidade original, sem filtrar
ou reamostrar. Foram 132 controles sintéticos e 544 frames reais redecodificados
no [126](126-FEBUS_ORCAS_FULL_COVERAGE_BENCHMARK.md). O modelo e quantizador públicos
ficaram congelados; os resultados são da interface adaptada em FEBUS de 20 kHz,
não uma reprodução do pipeline ORCAS nativo de uma base treinada a 100 Hz.

No painel FEBUS, a instalação original era de **~114 MB para a VQ**,
**~4,54 MB para o ORCAS** e **~0,40 MB para o DASPack**, supondo
infraestrutura comum disponível. No
[129](129-FEBUS_VQ_ORCAS_INSTALLATION_ENVELOPE.md), a mesma embalagem reversível
poupou **9,37% da instalação VQ** e **7,16% da ORC1**, com 270 arquivos
restaurados byte a byte. A ordem dos tamanhos dos objetos curtos não mudou.
É economia de entrega da instalação, sem alterar pesos, streams ou waveforms.
Por exemplo, no painel monomodo externo, a VQ e o ORCAS `k=64`
transferiram em média **~60 e ~61 kB por arquivo**, respectivamente.
Com uma instalação por arquivo, os totais subiram para **~114 MB e
~4,61 MB**. Isso inverte o ranking por tamanho, mantendo a diferença
de fidelidade entre os dois pontos.

**A escolha da métrica também muda a leitura.** No
[127](127-FEBUS_F0_APPLICATION_DECISION.md), o DASPack teve SSE somado
menor no FEBUS, com o ganho concentrado nas duas configurações multicore;
melhorou o NRMSE* dos canais relativamente fortes em só **2 de 43 pares**.
Preservar métricas por configuração e caudas ao interpretar a média.

## 2. Acervos geotérmicos: por que o ORCAS melhorou no EGS

Aqui a comparação foi **ORCAS × DASPack**. A VQ ficou fora destes ensaios.
As variações de transporte abaixo excluem a instalação.

| Ensaio | Referência DASPack | Transporte do ORCAS | NRMSE\* do ORCAS |
|---|---|---:|---:|
| [FORGE: ORCAS `k=64`](130-EXTERNAL_FORGE_ORCAS_DASPACK_TRANSFER.md) | `ε/σ=2` | **43,56% menor** | **14,09% menor** |
| [EGS: mesmos parâmetros, sinal bruto](131-EXTERNAL_EGS_ORCAS_DASPACK_REPLICATION.md) | `ε/σ=2` | 36–37% menor | **10–13 vezes maior** |
| [EGS: média transmitida à parte](134-EXTERNAL_EGS_CENTERED_ORCAS_CATALOG_TEST.md) | `ε/σ=1` | **33,62% menor** | **25,94% menor** |
| [EGS: média e correções para respeitar o mesmo teto por amostra](135-EXTERNAL_EGS_ORCAS_ABSOLUTE_ERROR_GUARD.md) | `ε/σ=1` | **88–129% maior** no ajuste | ~37% menor; sem violações do teto |

No EGS, o [diagnóstico](132-EXTERNAL_EGS_DC_DIAGNOSTIC.md) mostrou que
a média de cada canal por bloco respondia por **mais de 99,7%** da
energia quadrática no ajuste. Subtrair a média, comprimir as variações
com o ORCAS e transmitir a média para repô-la no decoder reduziu taxa
e erro em quatro gravações adicionais da mesma montagem. O P90 piorou
**1,03%** numa delas, e o erro máximo absoluto foi maior. Com instalação
por objeto, o DASPack continuou menor (~0,60 MB contra ~4,68 MB).
Ao exigir do ORCAS o mesmo limite de **5,63×10⁻⁵ m/s por amostra**,
o custo de transmitir as correções eliminou a economia. No FORGE, os
quatro pares da primeira linha correspondem a dois eventos em dois poços;
com instalação por evento, o DASPack `ε/σ=1` foi menor e mais fiel que
os ORCAS `k=32/64/128`.

## 3. DAS submarino: da compatibilidade física a uma falha mensurável

O [141](141-SUBSEA_DAS_EVENT_DETECTION_PLAN.md) definiu guardas de pesquisa:
queda de sensibilidade de até **2 pontos percentuais** no geral e **5** no quartil
fraco (à mesma taxa de falsos alarmes), **até um alarme adicional por 24 h** com
o limiar fixo e **95%** dos eventos detectados nos dois sinais com diferença
de tempo de até **um passo do detector**. O alvo continua sendo o waveform
armazenado, incluindo a realização do ruído; detecção é uma guarda adicional.

- **Primeiro stream no OOI nativo.** A conversão direta de `int32` para `float32`
  alterava **50,29%** de uma região do OOI; subtrair uma âncora inteira por canal
  permitiu restaurar o alvo exatamente antes de aplicar qualquer codec
  ([143](143-OOI_COHERENT_RAW_DETECTION.md)). No [145](145-OOI_VQ_NATIVE_WAVEFORM_PREFLIGHT.md),
  10 s de desenvolvimento (1,96 milhão de células) foram entregues pela VQ a
  **0,63025 bpc**, contando âncoras, índice e geometria, contra **25,37333 bpc**
  do zlib sem perdas. A diferença de **40,26×** é de transporte e compara
  reconstruções de fidelidades diferentes: NRMSE mediano por canal **0,335**,
  P90 **0,563** na VQ; erro zero no zlib. Instalação por objeto favoreceu zlib.
- **Primeira falha de detecção isolada em teste controlado.** No
  [150](150-OOI_INJECTED_EVENT_VQ_STRESS.md), 32 frames foram redecodificados.
  No nível mais forte, o detector fixo encontrou **6/8 injeções no original
  e 3/8 após VQ**. Nos 40 s sem injeção, houve **2 vs. 20 disparos**;
  sem revisão do fundo, não são falsos alarmes confirmados. Os 24 frames com
  injeção diferiram dos respectivos controles. Duas perdas vieram com forte
  atenuação na resposta diferencial; outra ocorreu apesar de ganho de
  **1,137** na chegada. Um dos três acertos mantidos também tinha disparo
  próximo no controle VQ. O resultado justifica investigar o mecanismo,
  mas não uma perda que apenas amplifique o pulso nem aprovação/reprovação
  operacional dos limites do 141.

**Ainda falta validar a detecção de chamadas naturais no bruto.** O alinhamento do
[142](142-OOI_ANNOTATED_CALL_PREFLIGHT.md) cobriu 10/10 traços anotados com os
picks publicados, contra zero no controle temporal, mas o piloto no bruto
não detectou sua única chamada elegível. O [144](144-OOI_SNR_PICK_REPLAY.md)
recuperou **141/141 picos de detecção** exatamente **dos mapas de relação
sinal–ruído (SNR) publicados**, e não dos brutos. Do bruto ao mapa, a
implementação local recuperou **32/43 picos de baixa frequência (LF)**,
um abaixo da guarda; a versão de abertura completa subiu para **39/43**, mas
associou aos mapas publicados só **39/55 picos locais LF** e **33/62 de
alta frequência (HF)** ([146](146-OOI_RAW_SNR_RECONSTRUCTION_PILOT.md)–[148](148-OOI_FULL_APERTURE_LF_MAP.md)).
Deslocar o mapa pronto por menos de um segundo não recuperaria as 11
faltas LF do primeiro desenho. A avaliação operacional também está limitada
pela exposição: **51 min 40 s nominais por cabo** nos lotes anotados, nem tudo
fundo, sem somar cabos simultâneos. No [149](149-SUBSEA_DETECTION_CORPUS_BUDGET.md),
mesmo tratando toda essa exposição como fundo com zero alarmes adicionais,
o limite Poisson ilustrativo seria **83,5/dia**. Mais picks não compensam
essa falta de tempo revisado.

## 4. Mapa das iniciativas e hipóteses encerradas

- **Ajustar o arredondamento do ORCAS?** No
  [128](128-FEBUS_ORCAS_COEFFICIENT_ATTRIBUTION.md), eliminar esse
  arredondamento, mantendo os mesmos coeficientes, fechou só **2,3% e
  5,8%** da lacuna de erro em dois pontos próximos à taxa VQ no ajuste.
- **Escolher um codec diferente por bloco?** Das **2.430 combinações**
  avaliadas no [138](138-FEBUS_TWO_TILE_ALLOCATION.md), usar VQ nos dois
  blocos foi a melhor escolha nos **30 arquivos** sob o teto de transporte.
  Incluir a instalação mudou algumas escolhas, sem gerar um ótimo misto.
- **Corrigir tons ou nível médio na VQ FEBUS?** A atenuação tonal se repetiu
  em **5 de 12** arquivos com tom mensurável
  ([139](139-FEBUS_NOMINAL_TONE_FIDELITY.md)). Uma correção ideal e gratuita
  do nível médio reduziria o erro agregado em só **0,256%**
  ([140](140-FEBUS_DC_ERROR_OPPORTUNITY.md)). Nenhum resultado justificou
  alterar a função de perda de forma geral.
- **Promover um detector submarino a partir dos pilotos?** Os pilotos
  [141](141-SUBSEA_DAS_EVENT_DETECTION_PLAN.md)–[150](150-OOI_INJECTED_EVENT_VQ_STRESS.md)
  ainda não permitem julgar os critérios de sensibilidade, alarmes por
  dia e erro temporal em chamadas naturais. A falha com injeções dá um
  alvo reproduzível para a próxima etapa.

## 5. Estado e prioridades

1. **Replicar o ensaio de injeção em fundos públicos OOI distintos**, com
   geometria, detector e intensidade fixados antes dos scores e calibração
   disjunta quando necessária. Medir perdas, coincidências com controles,
   deslocamento e disparos adicionais. Isso não depende de nova aquisição
   FEBUS nem de rótulos manuais. Só desenhar uma intervenção neural se a
   falha se repetir e houver um mecanismo testável a bytes comparáveis.
2. **Separar piloto de chamadas naturais de validação operacional.** Para
   chamadas, validar o detector no original com referência revisada, ou
   obter a receita do exportador e a origem temporal subsegundo do NOAA.
   Para alarmes por dia, adquirir/revisar fundo contínuo suficiente.
   Não usar a réplica sintética para aprovar os limites do 141.
3. **Preservar a VQ como referência de baixo transporte**, com os marcos
   de investimento do [114](114-FEBUS_DEPLOYMENT_DECISION_AUDIT.md):
   2–3% menos NRMSE* sem mais bytes ou 3–5% menos bytes com fidelidade
   preservada. Nenhuma hipótese da rodada autorizou novo treino, novo
   *learning rate* ou reabertura de H1–H5/F4-B nos desenhos anteriores.
4. **Manter em aberto a confirmação FEBUS que realmente exige novos dados.**
   A política marginal/contextual congelada do [122](122-FEBUS_ROUTING_CONFIRMATION_PREFLIGHT.md)
   continua candidata seletiva à mesma reconstrução quantizada, separada
   dos contrastes VQ/ORCAS/DASPack. Nova *single-mode/Configuration 8*
   responderia à pergunta específica de rota. Aquistore ou equivalente
   pareado segue necessário para a pergunta de fibra; preservar teste
   fold0 e EDAS Polyimide/Acrylate.

Síntese dos experimentos existentes. As figuras reutilizam as métricas
registradas e, na imagem do recorte, os arquivos comprimidos preservados.
Os relatórios vinculados registram protocolos, hashes, populações e
artefatos de cada etapa.
