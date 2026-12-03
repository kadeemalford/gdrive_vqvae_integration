# Progress reports — índice por etapa

**Sínteses:** [Checkpoint 1](PROGRESS_CHECKPOINT_1.md) · [Checkpoint 2 — relatórios 60–79](PROGRESS_CHECKPOINT_2.md) · [Checkpoint 3 — relatórios 80–124](PROGRESS_CHECKPOINT_3.md) · [Checkpoint 4 — relatórios 125–150](PROGRESS_CHECKPOINT_4.md).

Os relatórios 1–89 não foram alterados. A consolidação inicial reuniu os 32 registros históricos de 90–121 em **13 documentos**; novas etapas foram acrescentadas depois. A numeração atual segue em sequência a partir do 90. Os números dos registros históricos e suas âncoras foram preservados.

| Documento | Registros anteriores | Etapa e conclusão |
|---|---|---|
| [90 — Revisão de fidelidade por bit](90-FIDELITY_PER_BIT_NEXT_RESEARCH_REVIEW.md) | 90 | Direção e hipóteses da sequência; não é resultado de codec. |
| [91 — Preparação prospectiva e oportunidade espacial](91-PROSPECTIVE_PREPARATION_AND_SPATIAL_OPPORTUNITY.md) | 91 | Preparação e contrato de métricas/taxa, com diagnóstico inicial. |
| [92 — H1 — lifting, coder e alocação por subbanda](92-LEARNED_LIFTING_STUDY.md) | 92, 93, 94, 95 | Quatro braços concluídos; economia lossless do coder não promoveu H1 sobre o VQ. |
| [93 — H2 — âncoras neurais e inovação](93-NEURAL_ANCHOR_INNOVATION_STUDY.md) | 96, 97, 98 | Preflight congelado e treino conjunto separados; ganho contra o controle, não contra o VQ maduro. |
| [94 — Observação completa no encoder](94-ENCODER_OBSERVATION_STUDY.md) | 99, 100 | Ganho pequeno; gate de extensão reprovado, sem promoção. |
| [95 — Validação de desenvolvimento congelada](95-FROZEN_DEVELOPMENT_VALIDATION.md) | 101, 102 | Cobertura integral dos cinco modelos; sem reseleção ou confirmação independente. |
| [96 — Diagnóstico de gargalos full-tile](96-FULL_TILE_BOTTLENECK_DIAGNOSTIC.md) | 103, 104 | Descritores de erro, índices e covariância; não são limites informacionais. |
| [97 — Produto VQ denso e curva de taxa congelada](97-DENSE_PRODUCT_AND_RATE_MATCH_STUDY.md) | 105, 106, 107, 108 | Economia de bytes com mais erro; a grade medida não demonstrou dominância RD. |
| [98 — Metadados físicos, clocks e proveniência](98-PHYSICAL_METADATA_AND_PROVENANCE.md) | 109, 110, 111, 112 | Cabeçalhos e relógios distinguem recortes, mas não certificam independência de aquisições. |
| [99 — Oportunidade multicore nominalmente alinhada](99-CLOCK_ALIGNED_MULTICORE_OPPORTUNITY.md) | 113, 114 | Linear e magnitude condicional concluídos sem oportunidade: 24/24 fallbacks por braço; modelo acrescentou 0,135% aos bytes. Sem extensão. |
| [100 — Normalização interna local](100-LOCAL_INTERNAL_NORMALIZATION_STUDY.md) | 115, 116 | Via residual ativa, sem avanço prático; sem extensão. |
| [101 — Consolidação dos budgets e decisões](101-RESEARCH_SEQUENCE_CONSOLIDATION.md) | 117 | Registro inicial de 245.760 updates preservado; fechamento posterior totaliza 356.352, com CNN/MLP, tipos de exposição e coortes discriminados. |
| [102 — Decisão discreta de índices e auditoria ampliada](102-DIRECT_DISCRETE_INDEX_STUDY.md) | 118, 119, 120, 121 | Redução escalar com regressões físicas; sem promoção ou distilação. |
| [103 — H4: correção com erro controlado](103-ERROR_BOUNDED_RESIDUAL_STUDY.md) | — | Garantia verificada; residual neural causal economizou 0,378% com bits físicos idênticos, abaixo do gate. Sem extensão. |
| [104 — Dados: composição e diversidade](104-SEMISYNTHETIC_AUGMENTATION_STUDY.md) | — | Composição reprovada; curva 4/6/10 concluída, não monotônica e sem ganho de fidelidade por bit demonstrado. Sem extensão ou promoção. |
| [105 — H3: condicionamento físico](105-PHYSICAL_CONDITIONING_STUDY.md) | — | Três braços concluídos; hardware falhou nos quatro critérios do gate, com mais bytes e pior erro que categoria nas combinações excluídas. Sem extensão. |
| [106 — Viabilidade e novo direcionamento](106-FEBUS_FEASIBILITY_AND_RESEARCH_REDIRECTION.md) | — | Revisão crítica de dados, modelo, taxa e literatura após H1–H5. Verificação de metadados/artefatos; recomenda diagnóstico de viabilidade e sessões documentadas antes de outra candidata neural. Sem treino ou leitura de waveforms. |
| [107 — Contratos e execução delegável](107-FEASIBILITY_CONTRACT_AND_EXECUTION_HANDOFF.md) | — | Definições F0–F4, métricas prospectivas, planejamento de contexto e painel F1 de 20 arquivos. Pool F2 reduzido a 32 arquivos por vínculos temporais; ordens de execução e gates explícitos. Sem inferência ou treino FEBUS. |
| [108 — Diagnósticos de viabilidade](108-FEASIBILITY_DIAGNOSTICS_EXECUTION.md) | — | F1 concluído: 414 forwards e sensibilidade de contexto, sem ganho de codec demonstrado. D2b validado em 50 casos sintéticos, roundtrip bit-exato e zero violações; D2c bloqueado por semântica dos clocks. |
| [109 — Contexto com cobertura e taxa completas](109-FEBUS_FULL_COVERAGE_CONTEXT_CONTRAST.md) | — | `part8` reduz o erro do FiLM em 48,5%, com 140,3% mais bytes; não supera a referência madura. |
| [110 — Sensibilidade do contrato temporal](110-FEBUS_TEMPORAL_CONTRACT_SENSITIVITY.md) | — | Envelopes condicionais tornam o plano candidato mais restrito e retiram o contraste multicore; D2c não foi liberado. |
| [111 — Compatibilidade de treino e inferência](111-FEBUS_TRAIN_INFERENCE_CONTEXT_ALIGNMENT.md) | — | F4-B melhora o controle de crop, mas perde para a VQ madura em erro e bytes. |
| [112 — Redundância em janelas de 50 ms](112-FEBUS_SHORT_WINDOW_ENTROPY_TRIAGE.md) | — | Triagem F2: economia de transporte, mas não no objeto autocontido. |
| [113 — Amortização e transferência](113-FEBUS_FROZEN_INSTALLATION_AMORTIZATION.md) | — | Economia líquida em outros arquivos, sem passar o critério nas duas precisões. |
| [114 — Decisão de implantação](114-FEBUS_DEPLOYMENT_DECISION_AUDIT.md) | — | Taxas com instalação e marcos provisórios de progresso. |
| [115 — Tabelas contextuais compartilhadas](115-FEBUS_POOLED_CONTEXT_TABLES.md) | — | Menor instalação, mas mais bytes totais. |
| [116 — Wire VQ compacto](116-FEBUS_COMPACT_VQ_WIRE_PROTOCOL.md) | — | Economia de 2,9944%, concentrada em dois tiles literais. |
| [117 — Curva F2 contínua](117-FEBUS_CONTINUOUS_F2_PROBE.md) | — | Economia de 30,38–41,27% no transporte nas precisões primárias; com instalação, o critério conjunto por família/configuração não passou. |
| [118 — Instalação reversível](118-FEBUS_LOSSLESS_INSTALLATION_ENVELOPE.md) | — | Contraste de empacotamento da instalação congelada, sem modificar CDFs ou sinais. |
| [119 — Resultado da instalação reversível](119-FEBUS_LOSSLESS_INSTALLATION_RESULTS.md) | — | Ganho agregado de 10,19–32,36%, mas guardas por família/configuração reprovadas, sem F4-A. |
| [120 — Roteamento decidido no fit](120-FEBUS_FIT_ONLY_INSTALLATION_ROUTING.md) | — | Protocolo de seleção marginal/contextual sem consultar o check, com uma instalação paga. |
| [121 — Resultado do roteamento fit-only](121-FEBUS_FIT_ONLY_INSTALLATION_ROUTING_RESULTS.md) | — | Economia líquida de 21,75–31,82%, sem regressão material por configuração; não passa como vantagem generalista. |
| [122 — Confirmação do roteamento](122-FEBUS_ROUTING_CONFIRMATION_PREFLIGHT.md) | — | Política e instalações conferidas e congeladas; aguarda novas sessões documentadas. |
| [123 — Roteamento em DAS externo](123-EXTERNAL_DAS_ROUTING_EGS.md) | — | Quatro gravações EGS/Terra15: a política ficou no marginal; ganho da diversidade de ajuste inferior a 0,28%. |
| [124 — Roteamento Utah FORGE](124-EXTERNAL_DAS_ROUTING_FORGE.md) | — | Economia seletiva repetida em três das quatro combinações poço/precisão; totais 4,36% e 15,83%. |
| [125 — VQ densa versus DASPack](125-FEBUS_RATE_DISTORTION_BENCHMARK_PLAN.md) | — | Comparação nos 136 recortes do 111: sem interseção a taxa ou fidelidade macro equivalentes; custo de instalação muda a ordem dos tamanhos. Triagem de codecs externos. |
| [126 — ORCAS com cobertura integral](126-FEBUS_ORCAS_FULL_COVERAGE_BENCHMARK.md) | — | VQ mantém a vantagem próximo de 0,70 bpc; ORC1 iguala a ordem de erro macro a ~2,04 bpc, piora monomodo e paga instalação menor. |
| [127 — F0 e decisão de aplicação](127-FEBUS_F0_APPLICATION_DECISION.md) | — | SSE agregado concentrado em multicore; contraste pareado por faixa de canal. Decisão operacional ainda requer tarefa e tolerâncias. |
| [128 — Diagnóstico de coeficientes do ORCAS](128-FEBUS_ORCAS_COEFFICIENT_ATTRIBUTION.md) | — | No ajuste, coeficientes exatos no mesmo top-k pouco reduzem a lacuna próxima à taxa VQ. Sem retunagem de quantizador ou leitura dos checks. |
| [129 — Instalação reversível da VQ e do ORC1](129-FEBUS_VQ_ORCAS_INSTALLATION_ENVELOPE.md) | — | Menos 9,37%/7,16% na instalação, com 270 arquivos restaurados byte a byte; ordem de implantação inalterada. |
| [130 — ORCAS e DASPack no Utah FORGE](130-EXTERNAL_FORGE_ORCAS_DASPACK_TRANSFER.md) | — | Dominância de transporte do ORCAS sobre pontos grosseiros; instalação por evento favorece DASPack. Sem dados FEBUS novos. |
| [131 — ORCAS e DASPack no EGS/Terra15](131-EXTERNAL_EGS_ORCAS_DASPACK_REPLICATION.md) | — | Vantagem do FORGE não se repetiu no produto velocidade, com os mesmos pontos. |
| [132 — Diagnóstico de DC no EGS](132-EXTERNAL_EGS_DC_DIAGNOSTIC.md) | — | Transmitir a média baixou NRMSE*, bytes e P90 contra DASPack no ajuste, não confirmado. |
| [133 — Admissão para confirmar o ORCAS centrado](133-EXTERNAL_EGS_CENTERED_ORCAS_CONFIRMATION.md) | — | Um candidato compatível de três; abaixo do mínimo, sem abrir amplitudes. |
| [134 — ORCAS centrado em outros inícios EGS](134-EXTERNAL_EGS_CENTERED_ORCAS_CATALOG_TEST.md) | — | Quatro inícios, menos bytes e NRMSE* nos quatro, mas P90 pior no quarto; instalação ainda favorece DASPack. |
| [135 — ORCAS centrado com limite absoluto](135-EXTERNAL_EGS_ORCAS_ABSOLUTE_ERROR_GUARD.md) | — | Mesmo limite do DASPack verificado, mas o custo das correções elimina a economia de transporte no ajuste. |
| [136 — Matriz externa SMF com a VQ fold0](136-EXTERNAL_SMF_FROZEN_VQ_CODEC_MATRIX.md) | — | Menor erro da VQ perto de 0,88 bpc; ORCAS e DASPack ganham fidelidade em pontos de mais transporte. Fechamento das etapas executáveis do 125. |
| [137 — Próximas hipóteses de fidelidade por bit](137-FEBUS_NEXT_RATE_DISTORTION_HYPOTHESES.md) | — | Proposta: medir o espaço para redistribuição de bits no mesmo objeto e diagnosticar uma falha física antes de outro treino. Sem execução. |
| [138 — Redistribuição de bits em dois tiles](138-FEBUS_TWO_TILE_ALLOCATION.md) | — | No ajuste, VQ/VQ foi ótima em 30/30 arquivos sob teto de transporte; não construir roteador para este horizonte. |
| [139 — Fidelidade na frequência nominal](139-FEBUS_NOMINAL_TONE_FIDELITY.md) | — | Atenuação consistente em 5/12 arquivos suportados, não generalista; sem treino de perda tonal. |
| [140 — Limite da correção de DC na VQ](140-FEBUS_DC_ERROR_OPPORTUNITY.md) | — | Offset perfeito e gratuito reduziria o NRMSE* macro em 0,256% no ajuste; sem codec ou treino. |
| [141 — Detecção de eventos em cabos submarinos](141-SUBSEA_DAS_EVENT_DETECTION_PLAN.md) | — | Triagem de acervos e piloto MedSea no original: 0/1 chamada detectada ao limiar fixo, sem fundo validado para alarmes/dia. VQ não avaliada. |
| [142 — Alinhamento dos rótulos no OOI](142-OOI_ANNOTATED_CALL_PREFLIGHT.md) | — | Cabo Sul: picks publicados cobrem 10/10 traços anotados e 0/10 com deslocamento temporal. Desenvolvimento, sem taxa de falsos alarmes validada. |
| [143 — Detector coerente no bruto OOI Sul](143-OOI_COHERENT_RAW_DETECTION.md) | — | Passa-banda e f-k saturaram o detector; âncora recupera exatamente a interface int32/float32 antes de qualquer codec. VQ não avaliada. |
| [144 — Replay dos picks nos mapas SNR OOI](144-OOI_SNR_PICK_REPLAY.md) | — | 141/141 índices reproduzidos em duas janelas disjuntas do piloto, sem extras; bruto→mapa ainda não validado. |
| [145 — VQ no waveform nativo do OOI](145-OOI_VQ_NATIVE_WAVEFORM_PREFLIGHT.md) | — | Stream VQ ancorado a 0,63025 bpc em 10 s de desenvolvimento; erro físico medido, sem teste de detecção. |
| [146 — Piloto bruto→SNR do OOI](146-OOI_RAW_SNR_RECONSTRUCTION_PILOT.md) | — | Concordância alta com os mapas NOAA; LF recuperou 32/43 picks, abaixo da guarda de 75%. Sem avaliação VQ. |
| [147 — Picks LF sem par no OOI](147-OOI_LF_MISSED_PICK_ATTRIBUTION.md) | — | Deslocar o mapa pronto em menos de 1 s não recupera nenhuma das 11 faltas; oito se concentram no mesmo instante. |
| [148 — SNR do OOI com abertura completa](148-OOI_FULL_APERTURE_LF_MAP.md) | — | Mais pares LF, porém menos de 75% de associação dos picks locais em ambas as bandas. VQ não avaliada. |
| [149 — Exposição anotada para detecção submarina](149-SUBSEA_DETECTION_CORPUS_BUDGET.md) | — | Teto nominal de 51 min 40 s por cabo no OOI; insuficiente para medir a guarda de alarmes/dia. |
| [150 — Eventos injetados em fundo OOI](150-OOI_INJECTED_EVENT_VQ_STRESS.md) | — | Ensaio controlado da VQ com tempos e intensidades conhecidos; não substitui detecção de chamadas naturais. |

## Rastreabilidade

- As referências do roadmap usam os números atuais da primeira coluna. Registros históricos dentro das etapas conservam seus identificadores originais.
- Dentro de cada etapa, protocolo e resultado continuam explicitamente separados.
- Os números em protocolos, artefatos e relatórios antigos não foram renumerados.
- [Originais byte a byte, incluindo README/roadmap anteriores](archive/post_89_consolidation_20261115/originals.tar.gz).
- [Manifesto SHA-256 da consolidação](archive/post_89_consolidation_20261115/manifest.json).

Resultados, checkpoints, fontes congelados e datasets não foram movidos ou reescritos. Para próximas etapas, atualizar o mesmo documento com protocolo e resultado, em vez de criar um progress report por atualização operacional.
