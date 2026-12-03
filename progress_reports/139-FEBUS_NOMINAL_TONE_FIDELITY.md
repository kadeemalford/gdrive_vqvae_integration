# 139 — Fidelidade na frequência nominal, somente no ajuste FEBUS

## Protocolo antes das reconstruções

Usar as mesmas duas janelas e os mesmos 30 arquivos do 138, pesos,
registry e wire VQ fold0 idênticos. Admitir para amplitude/fase somente
nomes com frequência explícita em Hz, estritamente abaixo de Nyquist;
não escolher um pico pelo espectro reconstruído. Multimodo sem rótulo e
10 kHz a 20 kHz ficam fora desta pergunta, não da cobertura dos estudos
anteriores. Nome não certifica que a excitação esteja presente.

Por canal/janela, ajustar por mínimos quadrados offset + seno + cosseno
à frequência nominal, na grade temporal nativa. Suporte **só pelo alvo**:
potência temporal da projeção AC ≥ 25% da variância do alvo e amplitude
≥ 5×P0 do grupo. São filtros exploratórios, não SNR instrumental ou
tolerância científica. Carregar ganho de amplitude (reconstruído/alvo),
ângulo absoluto com fase ausente para amplitude reconstruída < P0
(penalidade π), erro do restante do waveform após subtrair só os termos
senoidais e SSE total. Usar janelas separadas, sem interpolar o intervalo.
Resumir primeiro por arquivo (medianas nos canais/janelas suportados),
depois por grupo/família; não misturar milhares de canais como réplicas.
Reportar cobertura inclusive zero e o número de arquivos com ganho <1.

Só considerar a subestimação nominal uma direção consistente para
investigação se a mediana for <1 nos dois tiles separadamente em pelo
menos 75% dos arquivos com suporte nos dois tiles, em ao menos duas
famílias com dois arquivos cada. Se houver sinal consistente, avaliar
também o controle de sinal **sem treino**: variação relativa entre as
amplitudes do alvo nas duas janelas, nos mesmos canais; distinguir
variabilidade temporal do viés de reconstrução. Sem limiar operacional,
não iniciar treino nem usar este suporte estreito para trocar o objetivo
de reconstrução integral por recuperação de tons.

## Resultado — 25/11/2026

Dos 30 arquivos, três multimodo não tinham rótulo em Hz e dois
monomodo estavam em Nyquist. Nos 25 restantes (50 tiles) houve suporte
em **2.301 de 5.248 observações canal/janela**, distribuídas por 12
arquivos com suporte em ambos os tiles. Os outros 13, inclusive os quatro
multicore, não fornecem evidência de ganho/fase pelo critério adotado.
Dos canais/janelas suportados, nenhum perdeu fase pelo piso P0.

| Família/configuração | Arquivos com suporte | Ganho mediano por arquivo, depois por grupo | Penalidade de fase (rad), mesma agregação |
|---|---:|---:|---:|
| Dopada / 5m SMF | 3 | 0,938 | 0,033 |
| Monomodo / 3 | 1 | 0,916 | 0,065 |
| Monomodo / 4 | 1 | 1,059 | 0,025 |
| Monomodo / 7 | 1 | 1,001 | 0,022 |
| Monomodo / 8 | 2 | 1,029 | 0,050 |
| Monomodo / 11 | 2 | 1,011 | 0,048 |
| Monomodo / 12 | 2 | 1,019 | 0,020 |

**O critério não passou:** atenuação nos dois tiles em **5/12**
arquivos (41,7%, contra 75%): 3/3 dopados, porém apenas 2/9 monomodo.
Nos dopados houve somente 2–7 canais suportados por tile. Não transformar
essa observação seletiva em correção geral. O controle entre janelas deu
mediana entre arquivos de 0,53% de variação relativa da amplitude no
alvo (apenas canais comuns). Não é uma tolerância de aplicação.

Nas observações suportadas, **80,65% do SSE somado** permanece após
subtrair do erro a projeção na frequência nominal. Isso não classifica
o restante como ruído: pode conter DC, harmônicos, transientes e fundo.
O resultado tampouco exclui erro de pico em transientes não rotulados.
**Decisão:** não iniciar perda de amplificação de tons nem retunar o
suporte. Nenhum novo treino, check ou reserva. Uma tarefa de pico/chegada
com rótulos ou tolerâncias justificaria um protocolo separado.

A primeira execução foi interrompida por dimensão transposta na aplicação
da pseudoinversa antes de produzir scores. A correção foi validada em seno
de 50 Hz com ganho 0,5, fase 0,3 rad e offset conhecido. A execução válida
preserva o [protocolo congelado](../results/experiments/febus_nominal_tones_20261125_verified/protocol.json)
e os [resultados](../results/experiments/febus_nominal_tones_20261125_verified/results.json).
