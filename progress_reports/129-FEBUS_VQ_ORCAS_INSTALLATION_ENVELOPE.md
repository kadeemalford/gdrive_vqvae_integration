# 129 — VQ e ORC1: instalação reversível sob o mesmo formato de entrega

## Protocolo antes da execução

O 126 compara instalações congeladas de tamanhos muito diferentes. Testar se
parte dessa diferença decorre de redundância do formato de entrega. O
[118](118-FEBUS_LOSSLESS_INSTALLATION_ENVELOPE.md) aplicou FIE1 às tabelas
do F2, não aos pesos e fontes destes dois receptores.

- Usar os componentes exatamente cobrados no 111/126: `receiver.pt`, registry,
  contrato e fontes congelados para VQ; pesos publicados, níveis, wheel e
  reader para ORC1. Manter a infraestrutura comum e todos os streams e bytes
  de geometria inalterados. Conferir hashes do manifesto e da instalação.
- Um tar USTAR determinístico, com caminhos relativos, arquivos em ordem
  lexical, metadados zerados e permissões fixas, dentro de um único FIE1
  por instalação. Usar apenas o preset XZ 6 já adotado no 118. Cobrar o
  tar/framing e uma cópia do leitor FIE1. Se o total não reduzir o ledger
  original, manter a entrega original. Não buscar outros presets.
- Recuperar e comparar cada arquivo byte a byte. Usar apenas artefatos
  de instalação e estatísticas congeladas; sem sinais, treino ou leitura
  de reservas. Recalcular o total para o painel e o cruzamento ilustrativo
  entre VQ e ORC1 k=256 com os mesmos resets e taxas, sem declarar
  equivalência física ou ganho de taxa–distorção. Fechar a questão do
  envelope se a ordem de implantação não mudar.

## Resultado

| Receptor | Instalação original | Instalação reversível, com leitor | Economia |
|---|---:|---:|---:|
| VQ densa | 114.010.264 B | 103.322.143 B | 9,37% |
| ORC1 | 4.541.810 B | 4.216.719 B | 7,16% |

Os **270 arquivos** foram recuperados dos envelopes persistidos e
comparados byte a byte; os 8 testes do FIE1 passaram. Nenhum stream, peso
descompactado, waveform ou métrica mudou. Não houve nova decodificação de
sinais. Os totais no painel caem para **104.441.564 B** (VQ) e
**7.483.949 B** (ORC1 `k=256`), sem inverter a ordem. O cruzamento puramente
contábil cai de **652,3 para 590,6 milhões de células** (63,7 → 57,7 s a
512 canais e 20 kHz), se as taxas e os resets se mantiverem. Os pontos
continuam sem equivalência física e não se mediu latência de instalação.

**Decisão:** vale como redução reversível de entrega quando a instalação
precisa ser transmitida. Não resolve a diferença de tamanho de instalação
nem melhora o transporte com o receptor instalado. Encerrar a linha de
empacotamento neste desenho, sem varrer formatos ou reabrir treino.

[Protocolo e membros congelados](../results/experiments/febus_vq_orcas_installation_envelope_20261124/protocol.json)
e [resultados e hashes dos envelopes](../results/experiments/febus_vq_orcas_installation_envelope_20261124/results.json).
Reprodução em CPU: `python -m finetuning.audit_febus_endpoint_installation
--output <diretório novo>`, com os artefatos dos relatórios 111 e 126.
