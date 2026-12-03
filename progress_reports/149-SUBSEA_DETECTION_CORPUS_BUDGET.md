# 149 — Exposição anotada para o teste submarino

## Protocolo de auditoria, sem ler waveforms

Usar o índice NOAA congelado no 142. Parear cada CSV com o NC pelo
cabo e início UTC. Medir a união dos suportes nominais de 70 s
documentados pelos autores, por lote e cabo, e a união entre cabos.
Isto é um teto de tempo com produtos anotados, não fundo revisado.
Para contextualizar a guarda de +1 alarme/24 h, mostrar a exposição
necessária para que zero alarmes adicionais dê limite unilateral
de 95% ≤1/dia em um modelo Poisson simples de alarmes adicionais.
Esse cenário não substitui a inferência pareada do 141.

Em paralelo, conferir se o exemplo público de um detector alternativo
(`DASWhaleCalls`) contém waveform nativo, rótulo independente e fundo
contínuo antes de admiti-lo. Não avaliar a VQ em recortes já filtrados
como se fossem o alvo nativo.

## Resultado

O [inventário calculado](../results/experiments/subsea_annotation_exposure_20261201/results.json)
pareia os 120 CSVs com os 120 NCs: cinco lotes de 12 janelas por cabo.
A união é de **620 s nominais por lote**, incluindo a cauda sobreposta
da última janela, ou **3.100 s (51 min 40 s) por cabo** em dois dias
de calendário da mesma campanha. Os dois cabos são simultâneos; a união
temporal conjunta continua de 3.100 s. O [artigo](https://doi.org/10.1121/10.0044257)
descreve cinco subconjuntos de dez minutos, com 20 s de sobreposição entre
janelas. Portanto 3.100 s é teto nominal da união dos arquivos, não
certificação de cobertura integral dos rótulos.

Mesmo se todo esse teto fosse fundo válido e fossem observados **zero
alarmes adicionais**, o limite superior ilustrativo de 95% seria
**83,5 alarmes/dia**. Sob o modelo Poisson simples seriam necessários
**2,996 dias** de fundo para chegar a 1/dia nesse cenário de zero
alarmes. Correlação, detecção de eventos não rotulados e variações de
regime exigem outro tratamento; não converter esse número em mínimo
universal ou afirmar que o OOI tem zero falsos alarmes. Isso permite
separar dois trabalhos: piloto de chamadas anotadas e auditoria de
fundo contínuo para avaliar uso operacional.

### Via independente

No [repositório DASWhaleCalls](https://github.com/b-csi/DASWhaleCalls/tree/4593762b785bf3cffb9e32bc33e69527a9a53ebd)
do [estudo do Estreito de Gibraltar e do Mar de Alborão](https://arxiv.org/abs/2608.02387),
os dois HDF5 de demonstração são **strain float64 filtrado e recortado**,
2.001 canais a 10 m, 100 Hz e cerca de 100 s contíguos. O CSV inicial
é lido pela etapa de agrupamento e salvo pela etapa KVP; não é um
catálogo manual independente. O artigo informa avaliação contra seis
cantos anotados, mas os exemplos públicos inspecionados não fornecem
essa referência pronta para o contraste nem fundo suficiente. O
identificador DIGITAL.CSIC citado pelos HDF5 aponta para um depósito de
**picking sísmico**; o índice do ZIP SAFE disponível lista um HDF5 de
15/12/2023, não os brutos de 13/01/2024 referidos na demonstração.
Não admitir esses recortes como substitutos do waveform nativo.

**Decisão:** a limitação de fundo anotado persiste mesmo com detector
perfeito. OOI continua útil como bancada de desenvolvimento de
chamadas; os quatro critérios do 141 dependem de exposição revisada
adicional. Não ampliar o download de mapas nem retunar a aproximação
de 148 para responder uma guarda que o acervo não comporta. Não houve
leitura de amplitudes nesta etapa, nem avaliação ou treino da VQ.
