# 130 — Transferência externa de ORCAS e DASPack no Utah FORGE

## Protocolo antes da execução

Testar a prioridade de comparação externa do [125](125-FEBUS_RATE_DISTORTION_BENCHMARK_PLAN.md):
qual dos métodos congelados oferece menor erro pelo transporte nos eventos
FORGE de strain rate? O dicionário ORCAS foi treinado a 100 Hz, e estes
SEG-Y são a 1 kHz (FEBUS era 20 kHz). Não testar efeito causal da fibra,
confirmação do roteamento FEBUS ou independência por poço.

- Reusar a seleção e os hashes de proveniência do 124 (GDR 1824, CC BY 4.0):
  dois estágios de ajuste 16A_4/5 e dois de avaliação 16A_8/9, dois poços
  por estágio, 256 canais `[500,756)` × 3.000 tempos por objeto. Conferir
  ETags, cabeçalhos e unicidade das fatias. O painel foi usado no 124;
  as aquisições são externas ao FEBUS, não uma nova validação do FORGE.
- Congelar ORC1 k=32/64/128/256, pesos/níveis e wire do 126. Congelar
  DASPack DPF1, wheel do 125 e suas quatro razões ε/σ = 1, 2, 32, 64.
  Apenas a escala σ do DASPack é calibrada no ajuste do FORGE por poço,
  como mediana dos desvios temporais positivos por canal. Não adaptar
  pesos nem selecionar grade pelo check. Não usar VQ FEBUS como
  concorrente sem receptor/normalização validados nesse produto.
- Três frames contíguos de 1.000 amostras por evento para ambos, sem
  reamostrar, filtrar ou descartar dados. Cobrar geometria SEG-Y do 124 e
  um índice comum com comprimentos dos três frames. Pagar as instalações
  originais (descobertas em 125/126), uma vez por evento; infraestrutura
  Python/NumPy/Torch/SO comum. Cuidados com bitarray e wheel nativo
  idênticos aos ensaios anteriores. Decodificar do stream persistido.
- Métrica primária: NRMSE* médio por canal no evento, com piso σ/100 por
  poço, e média com peso igual aos quatro pares poço–evento. Mostrar pontos
  por poço/estágio, SSE na unidade declarada (multiplicar erro por 11600
  antes de elevar ao quadrado), p90 entre canais, viés e máximo físico.
  Sem reutilizar as bandas FEBUS; fase não é estimando primário deste ensaio.
  Há dominância replicada se o **mesmo par de pontos** apresentar ≤ bytes
  e menor NRMSE* nos quatro pares, sem interpolação. Examinar transporte e
  total instalado separadamente. Tratar caudas e pior caso como guardas
  descritivas, não tolerâncias de produto. Não ajustar pelos resultados.

## Resultado

Foram avaliadas **3.072.000 células por ponto**, quatro objetos e dois
eventos pareados. As escalas fixadas no ajuste foram 25,28429 (16B) e
48,50097 (78B), na escala numérica armazenada. O primeiro ensaio parou no
particionamento, antes de medir qualquer ponto: o leitor SEG-Y entrega
`[tempo, canal]`, e os codecs usam `[canal, tempo]`. A execução verificada
transpôs explicitamente para a interface correta, no novo diretório e sem
alterar pontos, escala, fontes SEG-Y, geometria ou ordem dos sinais.

| Ponto | Transporte (bpc) | NRMSE* ↓ | P90 entre canais | Total médio por evento |
|---|---:|---:|---:|---:|
| ORC1 `k=32` | 0,480 | 0,823 | 0,861 | 4.597.032 B |
| ORC1 `k=64` | 0,820 | 0,739 | 0,776 | 4.629.714 B |
| ORC1 `k=128` | 1,450 | 0,618 | 0,652 | 4.690.197 B |
| ORC1 `k=256` | 1,886 | 0,448 | 0,477 | 4.732.038 B |
| DASPack ε/σ = 1 | 1,837 | 0,535 | 0,706 | 589.242 B |
| DASPack ε/σ = 2 | 1,453 | 0,860 | 0,960 | 552.377 B |
| DASPack ε/σ = 32 | 1,271 | 1,001 | 1,001 | 534.973 B |
| DASPack ε/σ = 64 | 1,271 | 1,001 | 1,001 | 534.973 B |

- **Transporte:** os pontos ORC1 `k=32` e `k=64` dominaram DASPack
  ε/σ = 2, 32 e 64 nos quatro pares (mesmo par de pontos, menor taxa
  e menor NRMSE* em cada um). Para `k=64` versus ε/σ = 2, as médias
  deram **43,56% menos bytes, 14,09% menos NRMSE*** e 17,65% menos SSE.
  Não houve dominância replicada sobre o ponto mais fiel do DASPack:
  `k=256` teve menos erro nos quatro pares, mas a taxa média subiu
  **2,67%**. Nesse contraste, o NRMSE* caiu **16,15%** e o P90 médio
  **32,52%**.
- **Instalação por evento:** DASPack ε/σ = 1 dominou `k=32`, `64` e
  `128` nos quatro pares em NRMSE* e bytes totais. ORC1 `k=256` ainda
  apresentou NRMSE* menor, mas não é a opção menor por evento. A conta
  pagou 412.910 B e 4.550.996 B de instalação respectivamente, incluindo
  o fonte que contém o leitor de índice dos eventos.
- **Alcance:** há transferência útil do ORCAS congelado para esse produto,
  contra **estes** pontos do DASPack; o efeito não prova que a menor
  diferença de frequência de amostragem é a causa. O painel não mede
  fase/coerência nem substitui a VQ em FEBUS. Dois poços simultâneos
  não são quatro repetições independentes.

**Decisão:** manter ORCAS como controle de transporte externo e DASPack
como controle de instalação leve. O contraste não dá motivo para reabrir
LR ou treino de uma perda física, nem para escolher um codec pelos checks
ou extrapolar para outras fibras.

[Protocolo congelado](../results/experiments/external_forge_codec_transfer_20261124_verified/protocol.json),
[ajuste](../results/experiments/external_forge_codec_transfer_20261124_verified/fit.json)
e [32 pontos por evento e hashes](../results/experiments/external_forge_codec_transfer_20261124_verified/results.json).
Os 32 objetos foram decodificados a partir dos bytes gravados (96 frames);
conferidos seus hashes e os de quatro geometrias. Reproduzir em CPU com
`python -m finetuning.run_external_forge_codec_transfer --output <diretório novo>`
e os wheels arquivados em 125/126. Sem treino ou acesso a waveforms FEBUS.
