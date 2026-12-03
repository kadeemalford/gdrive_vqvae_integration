# 131 — ORCAS e DASPack em velocidade nativa do EGS/Terra15

## Protocolo antes da execução

O [130](130-EXTERNAL_FORGE_ORCAS_DASPACK_TRANSFER.md) encontrou vantagem
de transporte do ORCAS sobre pontos grosseiros do DASPack em strain rate.
Testar se o contraste entre os **mesmos pontos** se repete no acervo externo
EGS [123](123-EXTERNAL_DAS_ROUTING_EGS.md), GDR 1606, CC BY 4.0, produto
velocidade em m/s, 36 kHz, 268 canais, sem converter produto, remover média,
filtrar ou reamostrar. Não misturar agregados dos acervos.

Reusar o plano com hashes do 123: sessões A/B para ajuste e C/D para
avaliação, janelas `[57600,59600)` e `[576000,578000)` em cada sessão.
Usar todos os canais e tempos, dois frames de 1.000 amostras por janela,
nenhum frame atravessa o intervalo entre janelas. Fixar ORC1 k=32/64/128/256
e DASPack ε/σ=1/2/32/64, mesmas instalações do 125/126, sem compressão
extra. Calibrar apenas σ pela mediana dos desvios positivos dos canais e
janelas A/B, com piso de NRMSE* σ/100. Calcular por canal agrupando as duas
janelas, sem tratar o intervalo como contínuo no tempo.

Cobrar os quatro frames, índice de comprimentos e geometria JSON/zlib com
origem, tempos, canais e contrato físico. Contar uma instalação por
sessão, com fonte do leitor de índice, separada do transporte. Exigir
decodificação dos arquivos persistidos e publicar NRMSE*, P90 entre
canais, SSE em (m/s)², máximo e viés. Primário: ORC1 k=64 contra
DASPack ε/σ=2; secundário: k=256 contra ε/σ=1. Publicar todos os pontos
medidos; dominância exige ≤ bytes e menor erro nas duas sessões para o
mesmo par de pontos. O painel já foi usado para roteamento no 123: isto
é outra hipótese de codec e outro produto, não confirmação FEBUS nem
evidência causal sobre amostragem, instrumento ou fibra.

## Resultado

Escala congelada: σ = **5,6313×10⁻⁵ m/s**. Cada ponto mediu 1.072.000
células por gravação (2.144.000 nas duas). Todos os 16 objetos foram
decodificados a partir dos bytes persistidos, 64 frames.

| Ponto | bpc C / D | NRMSE* C / D |
|---|---:|---:|
| ORC1 `k=32` | 0,421 / 0,429 | 17,516 / 4,538 |
| ORC1 `k=64` | 0,788 / 0,796 | 16,566 / 4,249 |
| ORC1 `k=128` | 1,461 / 1,472 | 15,760 / 3,997 |
| ORC1 `k=256` | 2,007 / 1,999 | 15,211 / 3,817 |
| DASPack ε/σ=1 | 1,270 / 1,323 | 0,676 / 0,200 |
| DASPack ε/σ=2 | 1,233 / 1,265 | 1,324 / 0,406 |
| DASPack ε/σ=32 | 1,200 / 1,201 | 24,457 / 6,697 |
| DASPack ε/σ=64 | 1,200 / 1,200 | 24,457 / 6,733 |

O contraste primário do FORGE **não se repetiu**: `k=64` poupou
36,10%/37,04% de transporte, mas teve 12,51×/10,48× o NRMSE*
do DASPack ε/σ=2. No secundário, DASPack ε/σ=1 dominou o ORCAS
`k=256` nas duas gravações, mesmo sem contar a diferença de instalação
(412.228 B vs. 4.550.314 B). Pagando instalação, ε/σ=1 e 2 dominaram
todos os ORCAS medidos em NRMSE* e bytes. Os ORCAS `k=32/64` ainda
dominaram os pontos extremamente grosseiros ε/σ=32/64 em transporte,
mas todos têm erro alto. NRMSE* acima de 1 é permitido: o denominador
é variabilidade do canal com piso, não energia total do sinal.

**Decisão:** não generalizar a dominância do FORGE. A dimensão da falha
justificou um diagnóstico específico de nível médio [132](132-EXTERNAL_EGS_DC_DIAGNOSTIC.md),
antes de mexer em peso, quantizador ou LR.

[Protocolo](../results/experiments/external_egs_codec_transfer_20261124/protocol.json),
[ajuste](../results/experiments/external_egs_codec_transfer_20261124/fit.json) e
[resultados por gravação](../results/experiments/external_egs_codec_transfer_20261124/results.json).
