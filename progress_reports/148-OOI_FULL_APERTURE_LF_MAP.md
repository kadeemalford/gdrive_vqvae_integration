# 148 — SNR LF com a abertura espacial publicada

## Protocolo antes dos escores

Testar se o contraste do [147](147-OOI_LF_MISSED_PICK_ATTRIBUTION.md)
melhora com a abertura espacial NOAA completa (20.325 canais do mapa) e
aproximação mais fiel ao `main_timepicking.py` congelado no 144.
Usar a mesma janela de desenvolvimento 02:05:02,029 UTC do 146,
os mesmos oito canais, ±0,25 s, 5 dB, 3 s e corte de borda.
Sem reajustar offset ou limiar. O 146 permanece negativo.

Implementar taper temporal Tukey 0,03, sem taper espacial, e máscara f-k
quadrante positivo estrito conforme o código publicado, suavização
gaussiana σ=40 e simetrização por espelhamento conforme os índices
do código. Usar SciPy refletido no lugar de OpenCV: não reivindicar
identidade do backend/precisão. Manter chirp, normalização, envelope
e suavização final do 146. É uma intervenção conjunta de abertura
e filtro; não atribuir diferenças causalmente só à abertura.
Neste diagnóstico, publicar LF e HF e controle +10 s, com as guardas
75%/75% sem alterar o critério. Melhora nesta janela já vista não basta
para aceitar detector nem testar a VQ: requer repetição em janela
sem valores brutos usados para escolher a implementação.

## Resultado

Foram processados **20.325 × 14.000 valores** para gerar os mapas.
No contraste dos oito canais, ampliar a abertura e mudar a máscara
recuperou mais picks LF, mas acrescentou muitos picks sem par:

| Banda | NOAA | Locais | Pares | NOAA recuperados | Locais associados | Controle +10 s | Correlação mediana | RMSE mediano |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HF | 36 | 62 | 33 | 91,67% | 53,23% | 1/27 | 0,962 | 0,580 dB |
| LF | 43 | 55 | 39 | 90,70% | 70,91% | 0/35 | 0,967 | 0,590 dB |

LF ganhou sete pares em relação ao 146 (32 → 39), porém ficou abaixo
de 75% de associação dos picks locais. HF também ficou abaixo. A
correlação mediana caiu e o RMSE subiu nas duas bandas. Isso não
significa aumento medido de falsos alarmes: os comparadores são
picks processados por canal, sem revisão de todos os alarmes.

Um controle sintético verificou a indexação da máscara contra a
simetrização direta em dimensões pares e ímpares. Detectou-se uma
duplicação indevida da linha central em dimensão par; a condição foi
corrigida e o caso real, de dimensão ímpar, foi reexecutado com os
mesmos parâmetros e resultados. A execução inicial foi preservada.

**Decisão:** não usar esta implementação para atribuir efeitos à VQ,
nem abrir a segunda janela para selecionar parâmetros. A aproximação
local e a de abertura completa falham por motivos diferentes; não
escolher a melhor métrica de cada uma após ver os dados. Para reproduzir
o exportador, faltam a receita/versão efetivamente empregadas e a
origem subsegundo. Uma via separada é validar outro detector em
sinal original com anotações de evento e fundo revisado, sob desenho
prospectivo. O [141](141-SUBSEA_DAS_EVENT_DETECTION_PLAN.md) permanece
sem estimativa válida de detecção após compressão.

[Protocolo congelado](../results/experiments/ooi_full_aperture_20261201_verified/protocol.original.md)
· [resultados por canal](../results/experiments/ooi_full_aperture_20261201_verified/results.json).
