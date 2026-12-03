# 127 — F0: evidência disponível para a decisão de aplicação

## Protocolo antes da síntese

Não é outro benchmark nem uma aprovação operacional. Usar apenas estatísticas
já acumuladas no painel de desenvolvimento de 111/125/126, sem reler sinais,
treinar, redefinir gates ou consultar reservas. Referência: VQ densa congelada.
Comparadores: DASPack ε/σ = 1 (o contraste com inversão já documentada entre
SSE e NRMSE*) e ORC1 no ponto mais próximo de cada lado da taxa da VQ
selecionado **no ajuste**; lado vazio continua vazio. Não escolher exemplos
pelo maior ganho aparente.

Parear por configuração, arquivo e canal de origem e verificar igualdade de
contagens e momentos do alvo. Em cada par configuração–arquivo com pelo menos
quatro canais, ordenar por desvio padrão do alvo, desempatar por canal de
origem e tomar `floor(n/4)` canais de cada extremo. Comparar a média NRMSE*
de cada faixa por par, dando peso igual aos pares; os canais fracos/fortes são
relativos ao arquivo, não uma classificação de sinal versus ruído. Dar a
contagem de pares com erro menor/igual/maior, sem interpretação de p-valor ou
independência de gravações.

Publicar métricas por configuração: p90 **entre canais**, SSE, viés
médio em módulo por canal, máximo físico e fase/amplitude por banda usando
suporte do alvo. Para métodos com o mesmo produto e unidade em todo o painel,
mostrar a fração do SSE atribuída à configuração de maior energia do alvo
(fixada pela referência); não tratar SSE somado como proteção de todas as
famílias. Não derivar quantis por célula, atraso de chegada, erro de picos ou
resultado de tarefa a partir de estatísticas que não os medem.

Para a decisão do responsável científico, separar opções de prioridade de
requisitos de implantação. Só justificar uma perda nova se houver uma tarefa,
uma falha material mensurável e limiares prospectivos; não usar esta síntese
para inventar uma tolerância de produto.

## Resultado da análise sem reler os sinais — 24/11/2026

Foram pareados 43 pares configuração–arquivo (1.059 canais por faixa,
em cada método). Os nomes `Ch1`/`Ch2` identificam canais de leitura, não
outras unidades: os rótulos do painel são strain rate em nε/s. O grupo
`multicore/C1 and C4` concentra **54,97% da energia do alvo** e
**55,12% do SSE da VQ**. O ganho de SSE somado do DASPack vem quase todo
das duas configurações multicore: juntas reduziram o SSE em
**5,66×10¹⁶ (nε/s)²**, enquanto Configuration 8 monomodo acrescentou
**1,95×10¹⁶ (nε/s)²**. O SSE menor não demonstra que os sinais fortes
sejam mais bem preservados de maneira generalizada.

| Método | NRMSE* nos canais relativamente fracos | NRMSE* nos relativamente fortes | Pares melhores (fracos / fortes) |
|---|---:|---:|---:|
| VQ densa | 0,392 | 0,539 | referência |
| DASPack ε/σ = 1 | 0,508 | 0,909 | 13 / 43 · 2 / 43 |
| ORC1 `k=32` | 0,848 | 0,837 | 0 / 43 · 0 / 43 |
| ORC1 `k=64` | 0,769 | 0,757 | 0 / 43 · 0 / 43 |

Não houve empates e os demais pares pioraram. As faixas são rankings
locais de desvio padrão do alvo, não decis de amplitude de pico nem
limiares de detecção. O contraste não diz que a VQ é adequada para canais
fracos; diz que a alternativa de menor SSE não melhorou o desempenho da
faixa de canais fortes na maioria dos pares.

### Decisão que ainda depende do uso científico

| Se o produto serve para… | O que a evidência permite dizer agora | O que fixar antes de mudar a perda |
|---|---|---|
| Detectar chegadas ou eventos fracos | Erro por canal e energia com fase ausente ajudam a localizar o risco, mas não medem chegadas perdidas nem falsos positivos. | Selecionar detector, banda e eventos pelo alvo; fixar mínimo detectável, atraso admissível e taxa de erro. |
| Medir amplitude ou deformação de um transiente | SSE agregado favorece grupos de alta energia. Viés/DC, cauda por canal e erro espectral não substituem erro de pico. | Definir janela de evento, sinal/polaridade, erro em nε/s e tolerância de pico e tempo, antes de avaliar. |
| Preservar fase ou coerência multicanal | Já há erro de fase ponderado e energia ausente por banda. Nenhum deles mede a quantidade científica final, como atraso ou coerência entre canais. | Fixar banda, pares/canais, estimador e tolerância aplicada à tarefa; tratar fase ausente como falha observável. |
| Arquivar recortes ou servir um stream contínuo | O tamanho pago muda com instalação. Não há equivalência física entre os codecs nem medição de acesso ou latência para o produto. | Definir se há instalação prévia, duração dos objetos, largura de canal, granularidade de acesso e orçamento de latência/memória. |

**Encaminhamento:** F0 exploratório fica documentado, F0 operacional
continua em aberto. Não escolher uma nova perda nem extrapolar aprovação
do produto sem uma tarefa e uma tolerância. As estatísticas detalhadas por
configuração e os pares de canais estão no
[resultado](../results/experiments/febus_f0_application_decision_20261124/results.json),
que vincula também o protocolo original e os dados derivados por hash.
