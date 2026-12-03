# 150 — Eventos injetados em fundo OOI: teste controlado da VQ

## Protocolo antes dos scores

Testar se a VQ congelada conserva detecção de um transiente coerente
de forma conhecida. O [149](149-SUBSEA_DETECTION_CORPUS_BUDGET.md)
não admite uma estimativa operacional de falsos alarmes. Usar somente
o registro bruto publicado das 02:04:14 do [144](144-OOI_SNR_PICK_REPLAY.md),
em 64 canais consecutivos começando no primeiro canal a ≥40 km. Doze
tiles de 1.000 amostras/5 s em ordem temporal, sem recorte por valores.
Quatro primeiros tiles para escala/limiar no original, oito últimos
para o contraste de desenvolvimento. Nenhuma nova aquisição FEBUS.

Gerar chirp hiperbólico 24→14 Hz de 0,70 s com Hann e média zero.
Injetar uma cópia por canal com atraso crescente, quantizado à amostra,
de acordo com velocidade aparente fixa de 1.500 m/s. A posição do canal
de referência é escolhida por uma receita fixa: amostras 300, 500 e 700
em ciclo pelos oito tiles. A forma, velocidade e separação do teste
são conhecidas pelo detector, mas o início não é fornecido. A intensidade
é de 3, 6 ou 12 vezes a escala de fundo definida abaixo, em unidades
de resposta esperada do filtro casado. Adicionar em int64, arredondar
só a injeção e verificar a faixa int32, sem editar o fundo real.

Detector: alinhar canais pelos atrasos fixos, calcular pilha média e
correlacionar com o template de energia unitária, no modo válido.
Usar módulo do score; escanear inícios entre 0,5 s e 1 s antes do fim
do suporte válido. Calibrar fundo pela MAD escalada da série de scores
com sinal nos quatro tiles de calibração. Limiar fixo = percentil 99
do módulo no ajuste. Formar alarmes por máximos com separação mínima
de 0,5 s, atribuir ao evento conhecido pelo pico mais próximo em ±0,1 s.
Relatar contagens por nível, deslocamento em segundos e, nos controles
sem injeção, alarmes por tile. O fundo não é livre de chamadas reais
certificadas; os alarmes de controle não são falsos alarmes/dia.

Braços pareados: alvo int32 e VQ fold0 com âncoras por canal e CRC do
[145](145-OOI_VQ_NATIVE_WAVEFORM_PREFLIGHT.md). Decodificar dos frames
persistidos, sem alvo no decoder; cobrar manifesto físico e bytes.
Repetir o mesmo detector e limiar nos dois braços. Medir ainda RMSE,
P90 de erro absoluto e o ganho do score na chegada conhecida, sem
atribuir erro fora da chamada apenas a ruído. A hipótese é útil se
houver um nível com pelo menos seis dos oito eventos detectados no
original, permitindo localizar perdas ou ganhos na VQ. Dois ou mais
perdidos líquidos nesse nível justificam um diagnóstico do mecanismo,
não retreino imediato. Com oito tiles, registrar contagens sem alegar
aprovação das guardas de 2/5 pontos do [141](141-SUBSEA_DAS_EVENT_DETECTION_PLAN.md).
Não tratar os cenários de intensidade no mesmo fundo como exposições
independentes nem substituir observação de chamadas naturais.

## Resultado primário

32 frames persistidos e redecodificados, CPU local. Escala de fundo
175,12 e limiar 1.602,78 em unidades do filtro. Em 40 s de controles
sem injeção, o original teve **2 disparos**, a VQ **20**. Não são
falsos alarmes confirmados. No nível 12, o original detectou **6/8**,
a VQ **3/8**: três mantidos (tiles 5, 7, 10), três perdidos (4, 8,
11), nenhum recuperado. Deslocamentos VQ−original nos três mantidos:
+110, +50 e +30 ms. Nos níveis 3 e 6: 0/8 original, 2/8 VQ em cada
nível; não chamar isso de ganho de sensibilidade. O limiar e a regra
de associação foram compartilhados. O transporte no nível 12 foi
43.549 B (0,68045 bpc), com frames, âncoras e geometria por tile,
sem instalação.
RMSE mediano de 60.873 unidades armazenadas por tile.

## Diagnóstico disparado pelo critério de perdas

Comparar hashes dos frames de cada nível contra o controle sem
injeção no **mesmo fundo**. Se os frames forem idênticos, o decoder
não pode distinguir pulsos presentes no alvo desse controle; isso
é mais forte que igualdade de um único score. Se diferentes, não
atribuir a divergência a componentes específicos do frame. Conferir
também coincidência com alarmes do controle VQ em ±0,1 s da chegada
programada. Não reajustar intensidade, codec ou detector.

Os **24 streams com injeção diferiram** dos controles pareados. No
tile 7, porém, já havia no controle VQ um disparo dentro da janela
programada; a associação do evento nesse tile é ambígua. Isso
afeta um dos dois acertos aparentes nos níveis 3/6 e um dos três
mantidos no nível 12. Não retirar esse tile retrospectivamente do
resultado primário.

### Diagnóstico de resposta diferencial

Sem novo encode, calcular `VQ(fundo + pulso) − VQ(fundo)` a partir dos
frames gravados, somente no nível 12 e seus controles. Usar o ganho
assinado na amostra exata de injeção do mesmo filtro casado, dividido
pela resposta à injeção arredondada isolada. Medir SSE dessa diferença
dentro/fora da máscara da injeção por canal; energia fora dela é
alteração da resposta a uma intervenção localizada, não prova de
artefato detectável. Comparar ganhos dos casos perdidos e mantidos
descritivamente, sem selecionar limiares ou atribuir causalidade ao
codebook, normalização ou decoder em separado.

Nos três casos perdidos, o ganho diferencial na chegada foi
**1,137 / 0,220 / 0,000005** (tiles 4/8/11); nos três mantidos,
**0,468 / 0,986 / 0,581**. Duas perdas vieram com forte atenuação,
mas uma ocorreu apesar de resposta diferencial maior que a injeção.
Logo, uma perda escalar que amplifique o pulso não explica todos os
casos. No tile 11, 93,8% da energia **da diferença** ficou fora do
suporte do pulso; isso é uma fração de um efeito e não uma medida
de magnitude de artefatos. Em todos os outros tiles, menos de 0,3%.

**Decisão:** há uma falha de detecção atribuível ao roundtrip VQ
neste teste controlado. O caminho seguinte de baixo custo é
replicar com fundos OOI distintos e geometria de contexto pré-fixada,
com o mesmo detector e limiar ou calibração disjunta, antes de desenhar
uma intervenção. Não escolher perdas diferentes pelo pior tile.
A hipótese não depende de novos arquivos FEBUS; resultado de
injeção não substitui chamadas reais, revisão de fundo ou teste
operacional do 141.

[Protocolo, calibração e resultados](../results/experiments/ooi_injected_event_stress_20261202/results.json)
· [atribuição por stream](../results/experiments/ooi_injected_event_stress_20261202/attribution.json)
· [resposta diferencial](../results/experiments/ooi_injected_event_stress_20261202/differential.json).
