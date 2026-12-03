# 134 — Confirmação do ORCAS centrado por censo de metadados EGS

## Protocolo antes das amplitudes

O [133](133-EXTERNAL_EGS_CENTERED_ORCAS_CONFIRMATION.md) continua com
zero gravações avaliadas. Este desenho substitui a **regra de amostragem
por data**, não o codec: enumerar todos os diretórios de início no mesmo
prefixo público Terra15 do GDR 1606 e excluir A–D do [123](123-EXTERNAL_DAS_ROUTING_EGS.md).
Incluir todos os objetos que passem o mesmo preflight de 133, não apenas o
primeiro por data; registrar rejeições, sem mudar geometria, janelas,
produto ou política para encaixar candidatos. Congelar a lista antes de
ler valores. Hashes impedem cópias exatas das fatias já usadas; coincidência
de montagem ou estímulo não pode ser descartada só pelo horário.

Se houver ao menos dois inícios compatíveis, usar a comparação de 133:
ORCAS k=64 com médias float32 pagas no frame, o mesmo ORCAS sem centrar e
DASPack ε/σ=1 com σ congelado em A/B. Sem retunar. Cobrar os mesmos
componentes e usar as mesmas métricas. A vantagem de transporte só se
replica no censo se bytes e NRMSE* caírem sem piora de P90 **em todos**
os objetos; publicar ganhos seletivos e regressões mesmo se falhar.
Contar inícios e datas, sem chamar vários inícios do mesmo dia de
réplicas independentes. Instalação por gravação é outra conta.

## Resultado — 25/11/2026

O índice enumerou **18 inícios**. Excluídos A–D, 10 não passaram
(dois sem o primeiro objeto exigido; oito incompatíveis com o preflight).
Os quatro restantes, três em 17/03 e um em 18/03, passaram também nos
controles de conteúdo; nenhum hash de fatia repetido. Mesma montagem e
mesmas datas do ajuste: evidência entre gravações, não entre campanhas.
Foram 4.288.000 células por braço, com 48 frames redecodificados.

| Início UTC | ORCAS centrado / DASPack (bpc) | NRMSE* | P90 |
|---|---:|---:|---:|
| 17/03 14:32:04 | 0,8504 / 1,2822 | 0,4496 / 0,6704 | 0,4982 / 0,6703 |
| 17/03 16:52:13 | 0,8498 / 1,2836 | 0,4653 / 0,6577 | 0,5098 / 0,6381 |
| 17/03 16:55:33 | 0,8521 / 1,2823 | 0,4518 / 0,6210 | 0,4981 / 0,6225 |
| 18/03 14:29:35 | 0,8532 / 1,2822 | 0,4772 / 0,5409 | 0,5378 / 0,5323 |

- **Bytes e NRMSE*:** o ORCAS com média paga ganhou nas quatro gravações.
  Economia agregada de **33,62% de transporte**, **25,94% de NRMSE***
  médio e **38,04% de SSE** somado. O ORCAS sem centrar teve NRMSE*
  entre 13,21 e 16,32; a melhora ao restaurar a média não ficou restrita
  ao ajuste.
- **A guarda de cauda não passou:** P90 melhorou em três inícios, mas
  piorou **1,03%** no quarto (sem margem prospectiva para tolerá-lo).
  O erro absoluto máximo médio por gravação foi **3,40×** maior que o
  do DASPack, que verificou seu limite absoluto nos frames. NRMSE* menor
  não substitui essa garantia. As médias da extensão EGM1 têm hash no
  arquivo de auditoria, mas não são cobertas pelo CRC interno do ORC1;
  este é um stream de pesquisa, não um novo formato homologado.
- **Instalação por gravação:** o ORCAS ocupou **4,68 MB** por objeto
  contra **0,60 MB** do DASPack. Em um cenário ilustrativo de instalação
  compartilhada e mesmos resets, o cruzamento dos totais ficaria em
  ~**76,8 milhões de células** (72 objetos desse tamanho, arredondando
  para cima). Não é medição de gravação longa ou de alcance contínuo.

**Decisão:** evidência de ganho repetido em taxa–NRMSE*, mas não
confirmação integral da guarda nem substituto para erro limitado.
Manter ORCAS centrado como candidato externo quando a instalação é
compartilhada. Não retunar pelos quatro checks, transferir a intervenção
automaticamente ao FEBUS ou iniciar treino. O próximo contraste só é
justificável com uma tolerância física que diga se a piora de cauda
importa, ou com um cenário de implantação que exija outro contrato.

[Plano congelado](../results/experiments/external_egs_centered_catalog_20261125/protocol.json)
e [resultados por gravação](../results/experiments/external_egs_centered_catalog_20261125/results.json).
Reprodução: `python -m finetuning.run_external_egs_centered_catalog`
com `freeze` e `evaluate` e os wheels arquivados em 125/126.
