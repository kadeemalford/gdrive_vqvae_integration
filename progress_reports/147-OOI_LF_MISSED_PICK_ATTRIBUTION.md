# 147 — O que explica os picks LF sem par?

## Protocolo de diagnóstico, sem retunagem

Repetir o mapa congelado do 146 em 02:05:02, oito canais. Exigir
reprodução das contagens antes de interpretar. Para cada pick LF de
referência sem par, verificar se existe algum pick local em até 1 s
(margem conservadora: menos de 1 s entre inícios admissíveis mais
tolerância de 0,25 s, reportar também 1,25 s); medir ainda o máximo do
SNR local em ±1,25 s. Se esse máximo ficar abaixo de 5 dB, nenhum
deslocamento comum subsegundo do **mapa pronto** tornaria aquela
vizinhança supralimiar. Isso não abrange recalcular o mapa com outra
janela de entrada, pois o processamento depende do contexto.
Contar por canal e por região temporal, não como eventos independentes.
Não escolher offset, modificar normalização, filtro, limiar ou
separação, nem abrir a segunda janela. Este diagnóstico não promove
detector e não mede efeito da VQ.

## Resultado

As contagens do 146 foram reproduzidas canal a canal. **Nenhum dos
11 picks LF sem par** tinha pick local a até 1 s ou até 1,25 s:
as menores distâncias foram de 2,32 a 7,195 s. Portanto deslocar
o mapa pronto por qualquer offset subsegundo não recuperaria nenhum
deles sob a tolerância de 0,25 s; a guarda LF (33/43) continuaria
inatingível por esse ajuste sozinho.

- Oito faltas concentram-se em **36,835–36,865 s**, uma por canal.
  Em seis canais há sinal local ≥5 dB na vizinhança, mas sem pick
  correspondente; nos outros dois, o máximo ficou abaixo do limiar.
  O pick local mais próximo fica 2,32–2,335 s longe, abaixo do intervalo
  de 3 s aplicado pelo picker. Isso é compatível com competição entre
  picos, mas não prova que só ela causou a perda.
- As outras três faltas ocorreram em 4,350 e 49,650–49,655 s.
  Nenhuma atingiu 5 dB na vizinhança local de ±1,25 s. Ao todo,
  **cinco de 11** ficaram abaixo de 5 dB.

**Decisão:** esclarecer o relógio continua necessário para reprodução
exata, mas não é motivo para esperar que um deslocamento resolva a
admissão. É preciso reproduzir a geração do SNR e o contexto espacial
do exportador, ou validar um detector independente no original com
rótulos e fundo revisados. Uma mudança da janela de entrada pode
alterar a geração dos escores e não foi testada. Não retunar limiar
ou separação nestes canais; não abrir a segunda janela e não atribuir
as faltas à VQ. As oito observações da mesma região temporal não são
oito chamadas independentes.

[Diagnóstico por pick](../results/experiments/ooi_lf_missed_pick_20261201/results.json)
· [protocolo original](../results/experiments/ooi_lf_missed_pick_20261201/protocol.original.md).
