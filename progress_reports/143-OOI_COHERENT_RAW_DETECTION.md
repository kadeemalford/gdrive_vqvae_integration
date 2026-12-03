# 143 — Detector coerente no bruto OOI Sul

## Protocolo antes dos escores

Mesmo HDF5, intervalo, segmento 40–42 km e chamada LF elegível do
[142](142-OOI_ANNOTATED_CALL_PREFLIGHT.md). Fixar guarda espacial de 500 m
de cada lado, usada só no filtro; descartar guarda na pontuação. Remover
DC e converter unidades da fase no detector, não no alvo do codec.
Comparar dois detectores: (A) passa-banda 14–24 Hz e (B) máscara
frequência–número de onda nas mesmas frequências, velocidades aparentes
1350–3450 m/s em ambas as direções. Usar taper Tukey 0,1 nas duas
dimensões antes da FFT. Usar o mesmo chirp em quadratura, agregação e
limiar 0,30 do 142, nas duas saídas. Descartar 3 s em cada borda do
arquivo na busca. Fixar os 16 canais por bloco e o passo de 0,1 s.
Associação à anotação até 1 s; publicar também o controle deslocado
10 s, todos os alarmes e seus escores. Este é um contraste de mecanismo
inspirado no pipeline público, não uma reprodução exata do detector
dos autores. Filtragem exclusivamente no detector.

Só avançar para o piloto VQ se B recuperar a chamada sem associação
também ao controle, e o segmento escolhido do original int32 for
representável exatamente em float32 antes de codificar. Nesse caso
usar VQ fold0 congelada em tiles de 512 canais por 1000 tempos, bordas
incluídas. Rodar B com o mesmo limiar no segmento original e na saída
dos frames persistidos, incluindo a guarda para filtragem. Contar bytes
e erro no waveform armazenado, não apenas no sinal filtrado. Uma
chamada não avalia as quatro guardas nem autoriza modificar o treino.

## Resultado

O passa-banda gerou um alarme a 27,934 s (escore 0,754) e o f-k gerou
um a 22,734 s (0,870), tempos relativos ao início do CSV. Nenhum
coincidiu com a chamada a 38,372 s ou com o controle deslocado. Não são
falsos positivos confirmados. Além disso, o int32 armazenado na região
com guarda **não é representável exatamente** por conversão direta a
float32. Os dois requisitos de entrada para o piloto VQ falharam.

### Diagnóstico pós-resultado, sem nova regra de decisão

Reexecutar os mesmos escores para localizar se o agrupamento fundiu
instantes supralimiar; publicar extensão das sequências e máximo local
em ±1 s da anotação, sem trocar o limiar. Auditar também contagem de
células inexatas em float32 e testar, somente como diagnóstico de
interface, a subtração de uma âncora int32 por canal (primeira amostra)
em int64, conversão do residual para float32 e soma reversa em int64.
Se for exata, documentar o custo das âncoras; não inferir fidelidade VQ
nem validar um codec ainda. Não usar a anotação para recalibrar.

- **Saturação do detector:** ambos os braços ficaram acima de 0,30
  em **541 de 541 decisões** na região válida. O agrupamento colapsou
  toda a procura em um único alarme. No f-k, o máximo local junto à
  chamada foi 0,766 e no controle deslocado foi 0,824. Isso localiza
  a falha: acrescentar esse filtro tornou o escore de correlação
  normalizada pouco seletivo; simplesmente alterar o agrupamento
  não demonstraria separação.
- **Interface:** 8.864.927 das 17.628.000 células mudam com cast direto
  (50,29%, máximo 8 unidades armazenadas), mas **zero** mudam com
  âncora e residual, antes de qualquer codec. O maior residual foi
  2.721.453; a tabela literal de 1.469 âncoras custa 5.876 B antes de
  framing e mapa. Âncora compartilhada exige disponibilidade pelo
  receptor; não é uma medição do stream VQ ou de acesso independente.

**Decisão:** não usar VQ neste piloto, nem reajustar este proxy no
mesmo positivo. A interface tem um caminho exato antes da compressão;
agora o bloqueio principal é o detector no original. O próximo teste
justificado é recuperar a etapa que gera os mapas SNR/picks publicados
e fixar uma implementação verificável com a normalização e as janelas
de referência em dados de desenvolvimento disjuntos. O repositório
companheiro fornece scripts que partem de picks/mapas já disponíveis;
este contraste não verificou equivalência desde o int32. A duração e
a anotação continuam insuficientes para aprovar as guardas do 141.

[Plano antes do piloto](../results/experiments/ooi_manual_alignment_20261130/coherent.original.md) ·
[escores](../results/experiments/ooi_manual_alignment_20261130/coherent_pilot.json) ·
[diagnóstico de saturação e conversão](../results/experiments/ooi_manual_alignment_20261130/coherent_diagnostics.json).
