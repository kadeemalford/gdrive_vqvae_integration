# 128 — ORCAS: atribuição da lacuna próxima à taxa da VQ

## Protocolo antes da execução

O 126 deixou uma pergunta prática: em torno da taxa da VQ, é promissor
trocar apenas os 20 níveis Lloyd–Max ou o erro já está presente quando
se mantêm os mesmos coeficientes sem quantizá-los? O suporte é também um
custo relevante no ORC1; separar as duas observações.

Usar **somente os 30 arquivos de ajuste** do 125/126, nas mesmas janelas,
sem medir outro ponto nos checks. Medir em CPU, no mesmo dicionário, escalas,
padding, projeção e suporte exato do ORC1. Os k serão os quatro selecionados
pelo ajuste do 126, mais k=1024 como controle numérico/denso. Em cada k:

1. Reproduzir o ORC1 quantizado e exigir os mesmos bytes e NRMSE* do ajuste
   congelado.
2. Na mesma máscara, substituir os níveis reconstruídos pelos coeficientes
   float32 originais da projeção. Medir NRMSE* após inversão e recorte.
   Não atribuir bitrate a esse braço: os valores exatos são um diagnóstico,
   não um codec e não um limite sobre todos os códigos. Nem são o melhor
   ajuste de mínimos quadrados no domínio físico: escalas por canal e
   recorte de padding mudam o peso dos resíduos.
3. Mostrar bytes do ORC1 por componente e o piso **condicional** de
   manter todos os componentes exceto suporte; não chamar esse piso de
   limite universal nem supor que suporte possa ser gratuito.

Se retirar a quantização não fechar a maior parte da diferença até o NRMSE*
de referência, não investir em retunar só os níveis para este suporte.
A linha histórica 0,49034 vem de outra coorte e é apenas uma referência
de engenharia, não um contraste pareado com a VQ neste ajuste.

## Resultado — 24/11/2026

Foram reproduzidos todos os cinco pontos congelados em **2.694.000 células
de ajuste** cada, sem ler waveforms do painel. O braço exato não tem taxa.

| k | ORC1 bpc | ORC1 NRMSE* | NRMSE* com os coeficientes exatos no mesmo suporte | ORC1 bpc sem cobrar suporte (hipotético) |
|---:|---:|---:|---:|---:|
| 32 | 0,46140 | 0,79865 | 0,79168 | 0,14798 |
| 64 | 0,85176 | 0,71170 | 0,69883 | 0,26010 |
| 128 | 1,55111 | 0,59637 | 0,56975 | 0,48052 |
| 256 | 2,04853 | 0,44888 | 0,39537 | 0,93490 |
| 1024 | 4,85951 | 0,20957 | 2,55×10⁻⁷ | 3,74587 |

Em `k=32/64`, a substituição dos níveis reduz o erro em **0,87%/1,81%**
e fecha somente **2,3%/5,8%** da distância escalar até a referência
histórica de engenharia. Mesmo cobrando zero pelo suporte, com os outros
bytes inalterados, o primeiro ponto quantizado medido no ajuste que passa
abaixo de 0,49034 (`k=256`) excede a taxa VQ (0,93490 vs. 0,69969 bpc).
No extremo denso a inversão exata funciona; a perda de quantização lá é
importante, mas isso ocorre em outro regime de taxa.

**Decisão:** não retunar apenas os níveis nem trocar apenas o formato do
suporte do ORC1 para perseguir ~0,70 bpc. O top-k medido deixa erro
substancial mesmo com valores sem quantização. Isso delimita **esta
representação e esta regra de suporte**, não o limite informacional do
FEBUS. O resultado não justifica novo treino neural, LR ou retomada de F4-A.

[Protocolo e grade congelados](../results/experiments/febus_orcas_coefficient_attribution_20261124/protocol.json)
e [resultados por família e bytes](../results/experiments/febus_orcas_coefficient_attribution_20261124/results.json).
