# 135 — ORCAS centrado com o limite absoluto do DASPack

## Protocolo antes da execução

O [134](134-EXTERNAL_EGS_CENTERED_ORCAS_CATALOG_TEST.md) mostrou ganho
repetido de bytes e NRMSE*, mas não passou a guarda P90 e não garante
erro máximo por célula. Pergunta: a economia de transporte sobrevive
se a saída do ORCAS tiver a mesma garantia absoluta do DASPack?

Usar somente A/B do EGS, com os mesmos hashes do ajuste do 131/132.
Fixar `k=64`, média por canal/frame paga e restauração conforme 134.
Referência DASPack ε/σ=1. Usar como teto **o passo float32 efetivamente
usado pelo DASPack dividido por dois**, não um teto aumentado para facilitar
o ORCAS. Codificar escapes exatos nas posições violadoras, em ordem
crescente por frame: `(índice uint32, padrão float32 uint32)`, zlib nível 6,
o mesmo princípio dos escapes DPF1. Uma variante, sem varrer códigos ou
reservar orçamento retrospectivamente. Cobrar os vetores de média,
posição/valor, framing, CRC, geometria, índice e fonte do novo leitor.
Nenhuma amostra será filtrada ou removida; redecodificar e verificar
limite célula a célula em todos os frames. Reportar taxa, NRMSE*, P90,
SSE, máximo, contagem de escapes e bytes por componente.

Autorizar confirmação somente se, **em A e B**, a variante preservar
o limite e usar menos bytes de transporte que o DASPack sem piorar
NRMSE* ou P90. Cobrar e mostrar instalação separadamente. Os quatro
checks usados no 134 e C/D continuam fora. Este diagnóstico testa
correções esparsas literais pós-decode, não esgota os formatos possíveis.

## Resultado

Limite compartilhado: **5,631323438×10⁻⁵ m/s**. Todos os **16 frames**
foram redecodificados dos quatro objetos persistidos: 1.072.000 células
por gravação e braço, zero violações. Sem leitura de checks.

| Ajuste | Transporte ORCAS limitado / DASPack | NRMSE* | P90 | Escapes e bytes de correção |
|---|---:|---:|---:|---:|
| A | 393.421 / 172.018 B (2,936 / 1,284 bpc) | 0,366 / 0,579 | 0,379 / 0,566 | 52.778 (4,92%); 278.942 B |
| B | 323.842 / 171.905 B (2,417 / 1,283 bpc) | 0,394 / 0,630 | 0,414 / 0,611 | 39.519 (3,69%); 209.429 B |

O ORCAS limitado melhorou NRMSE* em **36,76%/37,44%**, mas cobrou
**128,71%/88,38% mais transporte**. Os totais instalados foram
4.965.106/4.895.527 B para ORCAS e 602.802/602.689 B para DASPack.
Portanto, **a economia do ORCAS com média não sobreviveu ao teto
absoluto neste desenho**, embora a fidelidade média tenha melhorado.

Com o ORCAS base, médias e framing fixos, o orçamento de correções
para só **empatar** em bytes com o DASPack seria 57.539/57.492 B:
**1,09/1,45 B por reparo**, ante **5,29/5,30 B medidos**. Isso
dimensiona o que um código alternativo teria de mudar; não é limite
de entropia. O principal custo está nos escapes, não no CRC ou no
vetor de médias.

**Decisão:** o critério de avanço falhou em A e B; não usar as gravações
de confirmação para retunar. Para o teto absoluto medido, manter DASPack
como referência de baixo custo; para transporte com instalação
compartilhada e sem esse requisito, manter separada a evidência do 134.
Não iniciar treino, não retomar F4-A e não declarar o ponto ORCAS
equivalente ao DASPack apenas por compartilhar o teto.

[Protocolo e parâmetros congelados](../results/experiments/external_egs_orcas_bounded_20261125/protocol.json)
e [resultados e hashes](../results/experiments/external_egs_orcas_bounded_20261125/results.json).
Reprodução: `python -m finetuning.diagnose_external_egs_orcas_bounded
--output <novo>` com os wheels arquivados. Passaram 15 testes selecionados.
