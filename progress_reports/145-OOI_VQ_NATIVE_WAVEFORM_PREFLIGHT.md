# 145 — VQ congelada no waveform nativo do OOI

## Protocolo antes do ensaio

Enquanto o replay bruto→SNR do [144](144-OOI_SNR_PICK_REPLAY.md) depende
do relógio subsegundo do exportador, testar a interface de waveform
sem usar rótulos. Usar o arquivo de desenvolvimento do 142
(`02:00:14` no nome), segmento 40–42 km e as primeiras 2.000 amostras
do próprio HDF5: 10 s, a 200 Hz, duas divisões temporais de 1.000
amostras e divisão espacial 512 + restante. Não reamostrar.

Comparar VQ congelada fold0, com a registry do 111, a um controle
lossless zlib-6 sobre os mesmos inteiros little-endian. Ambos pagam
geometria e índice dos quatro tiles. Para a VQ, cobrar int32 da
primeira amostra por canal e tile: calcular residual em int64 e
exigir a identidade do cast float32 antes da compressão. Depois de
decodificar, arredondar residual ao inteiro mais próximo e repor a
âncora, sem clipping. Conferir o que foi gravado e decodificar sem
acesso ao alvo. Medir SSE/RMSE, P90 do NRMSE por canal (desvio do
alvo, sem piso em unidades FEBUS; constantes excluídas e contadas),
viés e máximo no domínio original. Cobrar a instalação do 111 e
o leitor incremental, separada do transporte.

Esse é um teste de compatibilidade e custo por waveform, não um
teste de detecção, validação por sessão ou comparação em fidelidade
igual. O arquivo é da mesma campanha da trilha OOI; não alegar
independência do pré-treino. Sem seleção por valores, treino, EDAS ou
teste fold0.

**Disponibilidade antes da execução:** o arquivo do 142 deixou de estar
no diretório temporário. Sem scores produzidos, usar o primeiro dos dois
brutos já verificados no 144 (`02:04:14` no nome), com exatamente a
mesma regra de segmento e primeiras 2.000 amostras. Fixar o SHA-256
pelo manifesto bruto do 144. Ambos são desenvolvimento da mesma campanha.

## Resultado

Foram entregues quatro tiles e reconstruídas **1.960.000 células**
no grid nativo (980 canais × 2.000 amostras), de 02:04:14,834 UTC
em diante. A conversão ancorada foi exata antes da VQ em todos os
tiles. O controle lossless recuperou todos os inteiros exatamente.

| Método | Transporte | Bits/célula | Total com instalação |
|---|---:|---:|---:|
| VQ fold0 com âncoras | 154.411 B | 0,63025 | 114.171.692 B |
| zlib-6 lossless | 6.216.465 B | 25,37333 | 6.223.482 B |

O transporte da VQ foi 40,26 vezes menor que o do controle, **com
perda**. As âncoras custaram 7.840 B, ou 5,08% do transporte VQ.
A mediana do NRMSE por canal foi **0,335** e o P90 **0,563**,
sem canais constantes. O RMSE foi **93.337 unidades armazenadas**
(≈8,95 rad na escala nominal do cabeçalho); máximo **1.221.879**
(≈117 rad). Esses valores não são comparáveis diretamente ao NRMSE*
FEBUS e não certificam tolerância para detectar chamadas.

**Decisão:** a interface física e a entrega da reconstrução foram
demonstradas neste recorte. O forte ganho de transporte não valida
detecção e tampouco vence no tamanho de um objeto curto que precisa
levar a própria instalação. Nenhuma mudança de perda foi autorizada.
Para a etapa do 141, falta um detector que funcione no original em
dados anotados, com relógio e cobertura de fundo adequados. Validar
taxa de alarmes e associação em uma coorte separada; não aprovar
uma guarda usando estes 10 s de waveform sem rótulo.

[Protocolo](../results/experiments/ooi_native_waveform_preflight_20261201/protocol.json)
· [Resultados e hashes dos streams](../results/experiments/ooi_native_waveform_preflight_20261201/results.json).
