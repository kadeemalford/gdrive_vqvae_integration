# 144 — Separar mapa SNR e extração de picos no OOI

Protocolo antes dos escores: cabo Sul, 04/11/2021 02:05:02 e 02:08:22
UTC, 70 s por janela, lote 1. Desenvolvimento disjunto no tempo do
02:00:02, não outra campanha. Índices espaciais pares de 7000 a 7014
da matriz processada (oito canais próximos a 41 km); nenhuma escolha
por rótulo/energia. Ler somente LF e HF desses canais dos NC NOAA.
Comparar `scipy.signal.find_peaks(height=5, distance=3*fs)`, regra
de `pick_times` DAS4Whales com parâmetros no nome dos picks Sul, aos
índices de amostra do pacote de associação congelado no 142. Publicar
interseção exata sem tolerância temporal, extras e faltas. Não ajustar
limiar/IPI para aumentar concordância. Se houver discrepância, verificar
se os picks publicados são máximos locais, satisfazem o limiar e qual
SNR o arquivo de picks atribui à mesma célula. Não tratar picks como
eventos rotulados ou inferir falsos por dia. Se houver equivalência,
a próxima dependência é a geração do mapa desde os inteiros, não a VQ.

Referências conferidas: [`pick_times` em DAS4Whales](https://github.com/DAS4Whales/DAS4Whales/blob/606452f1e63f0f25ec74e1a13734f0bb150e35dc/src/das4whales/detect.py)
usa `find_peaks` diretamente em cada série com altura e distância. O
[exemplo de filtro casado](https://github.com/DAS4Whales/DAS4Whales/blob/606452f1e63f0f25ec74e1a13734f0bb150e35dc/scripts/main_mfdetect.py)
inclui passa-banda, f-k e templates HF/LF distintos, mas sua etapa final
usa `pick_times_env` sobre correlogramas. Não presumir que reproduz a
receita de `Denoised_SNR` ou os arquivos publicados só por pertencer ao
mesmo pacote. Os dados analisados aqui são produtos derivados, não
waveforms nem reconstruções.

## Resultado e passagem à geração do mapa

Nos oito canais, todos os **141 picks** foram recuperados no índice de
amostra exato: 36 HF/43 LF no primeiro intervalo, 32 HF/30 LF no
segundo; zero extras, faltas ou valores não finitos. A diferença máxima
de SNR nas células dos picks foi zero. Isso valida a etapa **mapa→pick**
nestas fatias, não a etapa bruto→mapa nem a associação um-a-um por evento.
[Manifesto e resultados](../results/experiments/ooi_snr_pick_replay_20261201/).

A receita pública mais próxima é
[`main_timepicking.py`](https://github.com/DAS4Whales/DAS4Whales/blob/606452f1e63f0f25ec74e1a13734f0bb150e35dc/scripts/main_timepicking.py):
filtros f-k de sinal 14–30 Hz e ruído 32–48 Hz, chirps hiperbólicos
LF/HF, correlação, envelopes, suavização e limiar. O exemplo tem janela
de 60 s e parâmetros finais 4/2 s, diferentes do artefato Sul de 70 s
e 5/3 s. A versão atual do script é candidata, não proveniência
certificada daquela matriz.

Próximo ensaio: primeiro intervalo do contraste (02:05:02); recuperar
arquivos nativos consecutivos de 02:04:14 e 02:05:14. Verificar
continuidade e duração antes de calcular SNR. Se o par não cobrir a
grade real dos 70 s, não preencher amostras ou deslocar pelo maior
score. Congelar a hipótese de alinhamento temporal pelos metadados,
incluindo a fração de segundo; testar uma única receita e comparar
séries com a referência NOAA. A segunda janela não serve para reajuste.

O [relógio NOAA](../results/experiments/ooi_snr_pick_replay_20261201/noaa_clock.json)
contém `time` relativo em passos de 5 ms, mas `utc_time` inteiro em
segundos desde 02:05:02 (repetições dentro de cada segundo). Logo,
não fornece sozinho o offset UTC subsegundo. Para atribuir divergências
à geração de SNR será preciso verificar a convenção do recorte nos
scripts/arquivos originais; não estimar esse offset pelos picos.

**Brutos recuperados e verificados em disco:** a coleta inicial terminou
com erro ao consultar `dtype` após fechar o HDF5; os dois downloads já
estavam completos. O reexame conferiu `Content-Length`, SHA-256 local,
int32, 47.500×12.000 e `RawDataTime` nos dois objetos.
O [manifesto bruto](../results/experiments/ooi_snr_pick_replay_20261201/raw_sources.json)
registra o intervalo 02:04:14,834–02:06:14,829 UTC e uma emenda de
5.000 µs entre amostras, idêntica aos intervalos internos. A janela
inteira de 70 s cabe na sequência sem preencher lacunas.

**Admissão temporal:** o loader publicado `load_mtpl_das_data` seleciona
a primeira amostra com tempo ≥ UTC solicitada; o script do exemplo
retém somente segundos no atributo exportado. Para 02:05:02 existem
200 primeiros índices compatíveis com o segundo rotulado (9434–9633,
base zero no primeiro bruto). O exemplo usa `.025000` para **02:00:02**,
não documenta esse valor para 02:05:02. Transferir a mesma fração como
hipótese daria índice 9439 e UTC 02:05:02,029; não equivale a identificar
o índice verdadeiro. Nem a ausência de lacunas nem os 141 picks exatos
no mapa resolvem essa ambiguidade. O replay bruto→mapa em índice absoluto
continua pendente da origem subsegundo ou do manifesto gerador da janela;
não escolher o deslocamento de maior correlação no intervalo avaliado.
