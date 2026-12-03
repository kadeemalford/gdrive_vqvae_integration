# 146 — Da fase óptica ao mapa SNR no OOI: piloto de desenvolvimento

## Protocolo antes dos escores

Testar a receita de [`main_timepicking.py`](https://github.com/DAS4Whales/DAS4Whales/blob/606452f1e63f0f25ec74e1a13734f0bb150e35dc/scripts/main_timepicking.py)
em 02:05:02, com os dois HDF5 e os oito canais do [144](144-OOI_SNR_PICK_REPLAY.md).
Fixar 14.000 amostras a partir da primeira amostra ≥02:05:02,025 UTC
(hipótese transferida do exemplo do autor, não origem comprovada).
Não estimar offset por correlação. Manter 39,5–42,5 km na FFT, usando
a decimação espacial e índices físicos do mapa publicado; só pontuar os oito
canais predefinidos. Isso é uma **implementação local**, não uma tentativa de
reproduzir bit a bit a FFT sobre o cabo inteiro. Aproximar f-k com máscara
retangular em velocidade 1400–3300 m/s nas bandas 14–30 e 32–48 Hz,
Tukey 0,1; no restante seguir a estrutura publicada: chirps hiperbólicos
LF/HF, correlação normalizada, envelope de ruído com média móvel de 100
amostras, SNR em dB, suavização gaussiana e truncamento de SNR negativo.
Fixar convolução refletida para a suavização 9×73, aproximação do OpenCV.

Comparar SNR sem deslocamento e picks com associação um-a-um até 0,25 s
(altura 5, separação 3 s). Excluir 3 s das bordas na comparação, após
gerar picks, igualmente nos dois mapas. Como requisito de desenvolvimento
para usar esse detector em piloto VQ, exigir ≥75% dos picks NOAA
recuperados e ≥75% dos picks locais associados, **em cada banda**;
comparar também a concordância temporal com o controle +10 s. É uma
guarda de reprodução aproximada, não sensibilidade por evento nem uma
substituição dos critérios do [141](141-SUBSEA_DAS_EVENT_DETECTION_PLAN.md).
Se falhar, não ajustar no mesmo intervalo nem abrir a segunda janela.

## Resultado

A hipótese de relógio selecionou 02:05:02,029 UTC (4 ms após o
instante solicitado), sem ajuste por escores. O recorte atravessou a
emenda sem lacunas. Nas oito séries por banda:

| Banda | NOAA | Locais | Pares em ±0,25 s | NOAA recuperados | Locais associados | Correlação mediana | RMSE mediano |
|---|---:|---:|---:|---:|---:|---:|---:|
| HF | 36 | 37 | 34 | 94,44% | 91,89% | 0,977 | 0,425 dB |
| LF | 43 | 40 | 32 | 74,42% | 80,00% | 0,981 | 0,422 dB |

O controle deslocado associou **zero** (0/27 HF e 0/35 LF após o corte
de borda). Há concordância forte de forma nas séries, mas **a guarda LF
falhou por um pick**: 32/43, quando seriam necessários 33/43.
Os picks são observações de canal, não chamadas independentes. Não
arredondar o resultado para aprovar 75%, reinterpretar a tolerância,
nem ajustar pela segunda janela. Este desenho não separa o efeito da
origem temporal do efeito da FFT espacial recortada e da máscara
aproximada.

**Decisão:** não usar esta implementação para atribuir perdas à VQ.
O teste estreitou o bloqueio para a geração exata do mapa LF e a
proveniência da janela; não é uma falha generalizada do detector. O
script publicado tem leitor de parâmetros de lote, mas a versão
inspecionada usa `.025000` só para a janela de 02:00:02, com duração
de 60 s. Não foi encontrado no checkout o manifesto que fixe a
fração de segundo e os parâmetros da janela NOAA de 02:05:02.
Uma reprodução mais fiel exige esse vínculo e a receita original
do filtro. Alternativamente, outro detector pode ser validado em
originais anotados de desenvolvimento, sob um protocolo novo,
sem alegar reprodução do NOAA. Não houve comparação com VQ,
ajuste de limiar, abertura da segunda janela bruta ou treino.

[Protocolo anterior aos escores](../results/experiments/ooi_raw_snr_pilot_20261201/protocol.original.md)
· [resultados e hashes](../results/experiments/ooi_raw_snr_pilot_20261201/results.json).
