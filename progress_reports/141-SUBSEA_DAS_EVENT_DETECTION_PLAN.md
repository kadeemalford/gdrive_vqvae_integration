# 141 — Reconstrução de DAS submarino: plano de avaliação para detecção de eventos

**26/11/2026 · Protocolo prospectivo, sem resultados experimentais.** A primeira
pergunta é se a **VQ densa congelada do fold0** mantém os eventos detectáveis
no waveform original sem criar alarmes no fundo. O produto continua sendo o
sinal reconstruído na unidade, banda e cobertura armazenadas, **incluindo a
realização do ruído**. A detecção é uma guarda adicional. As tolerâncias abaixo
foram aceitas como critérios iniciais de pesquisa; ainda não foram validadas
para operação em um cabo submarino.

## 1. Critérios de aceitação

Comparar original e reconstrução nos mesmos eventos, segmentos de cabo, canais
e intervalos válidos. Sensibilidade é o número de eventos rotulados detectados
dividido pelo total de eventos rotulados elegíveis, incluindo os que nenhum
dos dois sinais permitiu detectar.

| Guarda | Critério mantido | Como medir |
|---|---|---|
| Detecção geral (primária) | Queda de sensibilidade ≤ **2 pontos percentuais** à mesma taxa de falsos alarmes | Comparar a sensibilidade do detector no original e na reconstrução no mesmo ponto de operação de falsos alarmes por tempo de fundo. |
| Eventos fracos | Queda ≤ **5 pontos percentuais** no quarto de eventos rotulados com menor relação sinal–ruído (SNR) | Ordenar pela SNR medida **no original**, sem condicionar ao acerto do detector. Usar o mesmo ponto de operação geral, sem escolher limiar próprio para eventos fracos. |
| Falsos alarmes em implantação | No máximo **1 alarme adicional por 24 h**, no mesmo segmento monitorado | Aplicar **o mesmo detector e o mesmo limiar numérico** do original à reconstrução. Calcular `24 × (FP_recon − FP_orig) / horas_de_fundo_pareado`. Contar alarmes agrupados em eventos, não disparos por canal. |
| Tempo do evento | Em **≥95%** dos eventos detectados nos dois sinais, diferença absoluta de instante ≤ **um passo temporal do detector** | Usar os alarmes pareados ao mesmo evento rotulado no ensaio de limiar fixo. Publicar o passo em segundos e o denominador. Um evento perdido conta na sensibilidade; não recebe atraso zero. |

Os dois testes de alarme respondem a perguntas distintas: comparar sensibilidade
à mesma taxa de falsos alarmes mede capacidade discriminativa; reutilizar o
limiar do original mede o que aconteceria com um detector já instalado. Um
teste não substitui o outro. O passo temporal não é o intervalo entre amostras
DAS: 100 ms só se aplica se o detector produzir uma decisão a cada 100 ms.

## 2. Ordem de execução e decisões

1. **Admitir um acervo submarino antes de escolher um codec novo.** Exigir
   waveform, catálogo ou anotações de eventos, e períodos contínuos de fundo
   com cobertura conhecida. Registrar origem, licença, produto/unidade, taxa
   amostral, geometria e extensão do segmento, relógios, lacunas, sessões e
   incerteza dos rótulos. Não declarar trecho sem anotação como negativo
   confiável por padrão. Separar por gravação/sessão e manter o mesmo evento
   e seus canais simultâneos na mesma partição. Reservar avaliação antes do
   ajuste. Se houver só clipes disparados, a guarda de alarmes por dia fica
   **não avaliável**. Um acervo externo mede transferência para aquele cabo,
   não confirmação independente das quatro famílias FEBUS.
2. **Fixar a tarefa no desenvolvimento, usando o original.** Escolher um
   detector reproduzível que use a coerência espacial quando pertinente;
   registrar versão/pesos, banda, normalização, canais, janela e passo.
   Fixar segmento, classes elegíveis, associação um-a-um entre alarme e
   evento, tolerância de associação conforme o catálogo, agrupamento de
   disparos, tratamento de duplicatas e de bordas. Definir fórmula de SNR
   (banda, janela de evento e fundo local), empates no quartil e regra
   para SNR indisponível. Medir sensibilidade e falsos alarmes do **original**
   por classe e SNR. Se o detector já não enxerga a classe relevante no
   original, registrar a limitação: um empate no fracasso não valida o codec.
3. **Congelar comparação, receptor e orçamento.** No desenvolvimento, fixar
   a taxa de falsos alarmes de referência e o limiar numérico do original.
   Para o teste a taxa igual, pré-especificar a leitura das curvas
   sensibilidade × falsos alarmes nesse ponto fixo e o tratamento de valores
   discretos; se a taxa não for sustentada pelos dados, não extrapolar.
   Para implantação, não recalibrar o limiar na reconstrução. Congelar
   manifestos, hashes, detector, scripts e receptor da VQ do
   [111](111-FEBUS_TRAIN_INFERENCE_CONTEXT_ALIGNMENT.md). Validar primeiro a
   interface do codec na grade nativa e a cobertura de bordas, lacunas e
   especiais. Não filtrar o alvo ou recortar canais para fazê-lo caber.
4. **Executar a VQ congelada, sem treino.** Decodificar a partir dos bytes
   entregues e rodar o mesmo detector no original e na reconstrução, em
   ordem temporal, com contexto, resets e regiões válidas idênticos. Além
   das quatro guardas, medir bytes completos por célula, instalação à parte,
   NRMSE*, SSE e viés físicos, caudas por canal, amplitude/fase no suporte
   do alvo e erro do fundo contra o fundo original. Declarar a escala de
   NRMSE* antes da avaliação. As bandas devem respeitar a grade do acervo.
5. **Decidir com contagens e incerteza.** Publicar horas pareadas, eventos
   elegíveis, detectados por ambos, perdidos e recuperados, falsos alarmes
   por segmento, e distribuição dos atrasos em passos e segundos. Relatar
   por gravação, classe e quartil, além do total. Antes de abrir a avaliação,
   usar a prevalência e a taxa basal no desenvolvimento para planejar a
   precisão dos contrastes. Proposta de decisão: limites unilaterais de 95%
   para as diferenças pareadas, preservando a dependência por gravação/sessão.
   **Passa** se todas as guardas ficam do lado aceitável inclusive no limite
   de incerteza; **falha demonstrada** se ao menos uma fica inteiramente do
   lado inaceitável; nos demais casos, **inconclusivo**. Poucos eventos fracos,
   poucas gravações ou fundo curto não viram aprovação por ausência de falhas.
6. **Alterar o codec apenas conforme o diagnóstico.** Se a VQ passar, mantê-la
   como referência e só investir em candidato que preserve as guardas e
   melhore a relação taxa–distorção. Os marcos do
   [114](114-FEBUS_DEPLOYMENT_DECISION_AUDIT.md) continuam **2–3% menos
   NRMSE\*** sem mais bytes, ou **3–5% menos transporte** com fidelidade
   preservada. Se falhar, localizar o mecanismo no desenvolvimento: perda de
   coerência em eventos fracos, deslocamento temporal ou artefato de borda
   que gera alarmes, por exemplo. Só então congelar **uma intervenção** e
   um controle pareado; uma mudança de perda exige comparar mesmos pesos
   iniciais, exemplos, geometria e updates, e confirmar em gravações não
   usadas para escolhê-la. Se inconclusivo, obter mais exposição ao fundo
   ou mais eventos rotulados antes de retunar.

## 3. Entrega imediata e limites

A próxima entrega é **um manifesto de admissão e um protocolo do detector
com linha de base no sinal original**, não um checkpoint novo. Anexar depois
a este relatório os metadados congelados, o balanço de eventos e horas, os
resultados pareados e a decisão. A redistribuição em dois tiles
([138](138-FEBUS_TWO_TILE_ALLOCATION.md)), a amplitude na frequência nominal
([139](139-FEBUS_NOMINAL_TONE_FIDELITY.md)) e o limite de correção DC
([140](140-FEBUS_DC_ERROR_OPPORTUNITY.md)) não mediram detecção submarina.
Preservar teste fold0 e reservas EDAS. Não usar esses negativos nem os
limiares de pesquisa para certificar desempenho de produto.

## 4. Triagem de admissão e ensaio de desenvolvimento — 26/11/2026

Antes de pontuar: primeiro ensaio de instrumentação em **MedSea**, parte
do depósito [Goestchel et al., Zenodo 15008561](https://doi.org/10.5281/zenodo.15008561),
CC BY 4.0. Reservar os outros dois sítios deste depósito sem selecionar
pelos resultados. Há uma linha de anotação por sítio, não um catálogo
exaustivo. Fixar um teste assistido pela localização publicada: canais a
até 500 m do ápice de 35.350 m (distâncias no vetor do cabo); procurar no
clipe inteiro sem usar o tempo rotulado para escolher o pico. Template
senoidal com frequência linear descendente 24→14 Hz, 0,70 s, Hann. Escore
por tempo: mediana entre canais do módulo da correlação normalizada pelo
produto das normas, com DC local removido. Índice temporal é o início da
janela; passo de uma amostra. Limiar exploratório fixo 0,30, instantes acima
dele a ≤1 s agrupados, instante do máximo por grupo. Associar um único
alarme a ±1 s de `início da fonte + offset/1490`, aproximação do ápice,
não verdade de chegada por canal. O segundo arquivo é controle nominal,
não fundo certificado. Se não detectar nem este positivo no original,
registrar o negativo e não atribuir falha à VQ. Não ajustar o limiar ou
segmento pelo resultado, nem usar o ensaio para aceitar qualquer guarda.

### Resultado e decisão

O [inventário versionado](../results/experiments/subsea_detection_preflight_20261126/inventory.json)
traz DOI, licença, tamanho e checksum publicados por arquivo:

- Marlinks-NS (15611778): dez dias e rótulos AIS, porém só energia
  espectral distribuída; sem séries originais, não admite o roundtrip VQ.
- DeepSubDAS (16014744): os 74 HDF5 públicos têm o prefixo temporal
  `20211102T152000`. Um objeto foi verificado pelo MD5 publicado e contém
  `patch` float32 300×4000 e `mask` float64 3×300×4000, sem unidade ou
  relógio nos atributos desses datasets. Não são 74 sessões independentes.
- DAS4Whale (5823343): exemplos selecionados, canais distribuídos em vários
  arquivos; não são dias de negativos revisados. O produto de associações
  OOI (21220346) é uma pista para rótulos, não um substituto do waveform nem
  anotação independente de todos os alarmes.
- [RAPID/OOI](https://doi.org/10.58046/5J60-FJ89): a campanha de 1–5/11/2021
  teve mudanças de configuração e troca de fibras. O [recorte regional
  USGS](../results/experiments/subsea_detection_preflight_20261126/usgs_regional_screen.geojson)
  retornou seis terremotos (1–6/11 UTC, raio 200 km de 45,2°N, 124°W).
  Não são seis chegadas identificadas no cabo. OOI também integra a história
  de inicialização da VQ; requer auditoria de sobreposição antes de qualquer
  alegação externa independente.

**MedSea, original:** dois HDF5 recuperados por HTTP Range e verificados
com tamanho e CRC do membro ZIP. Produto armazenado `rad/(s*m)`,
245 canais `[8541,8786)`, dt=13,75 ms, exposições 9,996 e 9,928 s.
O pico de escore ocorreu a **1,554 s**, perto da chegada aproximada de
**1,594 s**, mas ficou em **0,285**, abaixo do limiar 0,30: **0/1
detectado**. No segundo clipe o máximo foi **0,290**, ainda maior, sem
disparo. A proximidade temporal do primeiro pico não é um acerto e baixar
o limiar nesse par não demonstraria discriminação. Isto não reproduz o
detector dos autores (que usa, entre outros passos, filtragem f-k).

**Estado: inconclusivo para os quatro critérios.** Um positivo e ~10 s de
controle nominal, sem certificação de fundo, não permitem estimar queda
de sensibilidade, quartil fraco, alarmes/dia ou percentil de atraso.
Sem inferência ou treino da VQ. Próxima prioridade: vincular registros
contínuos a anotações com cobertura revisada por intervalo, incluindo
silêncios e alarmes não associados, e validar o detector em originais
de desenvolvimento disjuntos. Não usar os três exemplos escolhidos por
chamada como amostra representativa da vigilância geral.

[Protocolo anterior aos escores](../results/experiments/subsea_detection_preflight_20261126/pilot.original.md)
e [resultados com hashes](../results/experiments/subsea_detection_preflight_20261126/pilot.json).
