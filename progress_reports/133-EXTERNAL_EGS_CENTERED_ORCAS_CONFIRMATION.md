# 133 — ORCAS com média transmitida em outras gravações EGS

## Protocolo antes da avaliação

O ganho em A/B do [132](132-EXTERNAL_EGS_DC_DIAGNOSTIC.md) justifica um
contraste em outros objetos do mesmo Terra15. No índice público do GDR
1606, dentre as datas com diretórios não usados em A–D, selecionar o
primeiro início por ordem lexical em cada data (25/02, 17/03 e 18/03).
Procurar exatamente um HDF5 `velocity` `seq_00000000000` por diretório.
Verificar configuração, tamanho, relógio, ETag e as duas janelas como
no 123. Rejeitar o candidato incompatível sem substituição. Usar apenas
os candidatos válidos, dois ou mais para contraste de replicação. Não
contar datas compartilhadas com A/B como novas montagens ou sessões
estatisticamente independentes. São outros inícios de gravação.

Congelar ORCAS `k=64` com os quatro vetores de média float32 por gravação
gravados junto aos quatro frames, e DASPack `ε/σ=1`, com σ fixo de A/B.
Incluir ORCAS `k=64` sem centrar como controle de mecanismo. Nenhuma grade,
pesos ou escalas reajustados. Cobrar índice, médias, geometria e
instalação como no 131; medir contra velocidade nativa. O processamento
float32 não promete reversibilidade exata das operações de ponto
flutuante, mas o nível médio é enviado e restaurado, não removido do alvo.
Exigir menos bytes e menos NRMSE* sem piorar P90 em todos os objetos
admitidos para afirmar replicação de transporte; avaliar também o
contraste pagando uma instalação por gravação. Sem novos sinais FEBUS.

## Resultado da admissão

Só **um dos três** candidatos passou. Não se abriu nenhuma amplitude
dessa coorte para este ensaio, pois o mínimo prospectivo era dois.

| Início (UTC, conforme índice) | Resultado |
|---|---|
| 25/02, 00:01:10.249 | Não foi encontrado exatamente um objeto de velocidade com o sufixo da primeira sequência exigido. |
| 17/03, 14:07:58.054 | O objeto não satisfez a verificação congelada de gravação/geometria do 123. |
| 18/03, 14:29:35.024 | Cabeçalho, relógio e geometria compatíveis. |

Os candidatos rejeitados não foram substituídos. Consequentemente, a
vantagem observada em A/B **não está confirmada em outras gravações**.
Isso é uma limitação de admissão, não uma falha de fidelidade em dados
novos. Se os metadados de outros inícios permitirem um novo desenho,
registrar prospectivamente a enumeração, os motivos de inclusão e os
critérios de geometria antes das amplitudes; não retunar `k` ou σ.

[Plano congelado e motivos de exclusão](../results/experiments/external_egs_centered_confirmation_20261124/protocol.json).
