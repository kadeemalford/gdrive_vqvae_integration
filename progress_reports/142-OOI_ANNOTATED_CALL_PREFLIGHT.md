# 142 — OOI: verificar correspondência entre traços anotados e picks publicados

## Protocolo de desenvolvimento, antes da pontuação

Fonte: [NOAA DCLDE](https://doi.org/10.25921/v2vh-8w16), derivada da
[campanha OOI](https://doi.org/10.58046/5J60-FJ89). Fixar somente o
primeiro intervalo lexical do lote 1, cabo Sul; demais lotes sem ajuste.
Usar CSV manual e NC de detecções da mesma janela, sem tratar associações
calculadas pelo algoritmo como verdade independente. Conferir UTC, cabo,
fs, dimensões e grade de distância. Para cada ponto manual, considerar
apenas picks da mesma classe (HF/LF) a até 10 m e 0,25 s. Agrupar por
classe e call_id dentro do arquivo; traço coberto se ≥50% dos seus pontos
tiverem vizinho. Comparar com controle deslocado +10 s módulo duração
da matriz. Medir também cobertura de pontos; não somar os canais como
eventos. Diagnóstico de alinhamento, não detector operacional: usa o traço
manual na avaliação, não associa alarmes únicos, e não mede falsos/dia.
Se não separar o controle, não prosseguir à VQ com este proxy.

## Resultado da associação

O índice NOAA retornou 242 objetos, incluindo 120 NC de produtos derivados,
sem HDF5 bruto nessa listagem. Foram usados o CSV NOAA e o arquivo de
índices de pico da [implementação dos autores](https://github.com/Ocean-Data-Lab/Goestchel_JASA_2025b/tree/8307e512b47a568860700616d34daa7462221e18).
Ambos identificam 04/11/2021 02:00:02 UTC no cabo Sul; o grid de picks
tem 70 s a 200 Hz. As janelas publicadas avançam 50 s; somar durações
brutas superestimaria a exposição. Não somar Norte e Sul como réplicas.

| Classe do autor | Traços locais cobertos / anotados | Pontos anotados com pick próximo | Controle +10 s |
|---|---:|---:|---:|
| HF | 7/7 | 121/122 | 0/7 traços; 8/122 pontos |
| LF | 3/3 | 44/44 | 0/3 traços; 1/44 pontos |

Este positivo justifica trabalhar com os relógios e posições anotados,
não aceitar a sensibilidade geral da VQ. As anotações referenciam mapas
de SNR processados, podem favorecer a família de detectores usada na
anotação e não estabelecem que toda detecção sem par é falsa. O
[manifesto](../results/experiments/ooi_manual_alignment_20261130/manifest.json)
fixa gerações, checksum, fonte e protocolo; o
[resultado](../results/experiments/ooi_manual_alignment_20261130/results.json)
inclui cada trajetória.

## Próxima verificação no original

Um HDF5 nativo de 02:00:14 UTC do mesmo cabo está listado pelo servidor
da UW (1.210.457.242 B); a resposta HTTP ao pedido de Range foi 200,
sem suporte a leitura parcial verificada. Para um piloto de 60 s usar
somente esse objeto, limitar-se à interseção efetiva com as anotações.
Não considerar o basename como confirmação de relógio: verificar
`RawDataTime`, taxa, unidade e grade no HDF5. Primeiro em desenvolvimento,
antes de comparar qualquer reconstrução, com intervalos e canais
idênticos entre braços. O resultado não deve incluir o restante dos
arquivos derivados nem inferir exposição de fundo de 24 h.

### Protocolo do piloto bruto (antes dos escores)

Desenvolvimento, somente LF. Escolher por geometria o segmento fixo
40–42 km; dividir em blocos de 16 canais consecutivos. Sem realinhar pelo
sinal: usar timestamps do HDF5 e a origem de anotação 02:00:02 UTC.
Usar chirp Hann de 24→14 Hz em 0,7 s com duas quadraturas; normalizar
por energia local sem DC e combinar em cada bloco pela mediana espacial.
Passo de 0,1 s, limiar fixo 0,30; agrupar picos do segmento separados
por até 1 s, mantendo o maior. Elegibilidade: traço LF com ao menos um
ponto manual no segmento e intervalo pontuável. Referência: mediana dos
instantes anotados elegíveis por call_id. Associação um-a-um até 1 s.
Não confundir diferenças de início/pico do template com atraso do codec.
Sem positivo elegível ou sem detecção no original, encerrar esse
contraste sem mover o segmento ou ajustar limiar. Alarme não associado
não equivale a falso positivo. Este detector simples não reproduz o
pipeline f-k dos autores.

**Resultado no bruto:** download integral concluído, tamanho conferido e
SHA-256 local `dd074023dfcd7db632910ca06f8788031efcd51c6c1502179f024c657aba3d6a`.
HDF5 QuantX, `int32` em `rad * 2PI/2^16`, 47.500×12.000;
11.999 intervalos consecutivos de 5.000 µs. O arquivo começa **12,834 s**
após a origem do CSV. No segmento congelado (980 canais), uma chamada LF
elegível, ID 15, teve tempo mediano 38,372 s relativo ao CSV. O detector
no original não disparou (máximo 0,079, limiar 0,30): **0/1**. A
correspondência com os picks publicados não equivale a reproduzir seu
detector no waveform. Não reduzir o limiar com base neste resultado,
nem avaliar preservação de atraso em um par sem detecção no original.
A próxima dependência é reproduzir o pré-processamento/detector publicado
em desenvolvimento, incluindo tratamento de fase óptica e coerência
espaço-temporal; os quatro critérios do 141 continuam inconclusivos.
[Resultado](../results/experiments/ooi_manual_alignment_20261130/raw_pilot.json)
e [protocolo anterior ao escore](../results/experiments/ooi_manual_alignment_20261130/raw.original.md).
