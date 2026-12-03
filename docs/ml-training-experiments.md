# Experimentos BERTimbau Frozen e Ridge

Data da execução: 2026-12-02. Todas as escolhas de modelo e épocas foram feitas
somente no split de desenvolvimento. O split independente `testing` não foi
carregado para treinamento, seleção ou avaliação nesta etapa.

## 1. Estado inicial e protocolo

- Dados preparados: 3.194 redações de treino e 686 de desenvolvimento.
- SHA-256 do treino: `add99d76bfaddf1b4d3c06547bda98282cb5e05158c1548f5478df783673c64b`.
- SHA-256 do desenvolvimento: `00e1fa758148f881d7fa65b219fda2fde86033f89b8486985b337442c0195560`.
- Baseline histórico TF-IDF + Ridge (`alpha=1`): QWK macro `0.419092`,
  MAE `22.0991`, RMSE `35.6137`.
- BERTimbau Frozen histórico: QWK macro `0.040267` na época 1; as épocas 2 e 3
  obtiveram `0.004849` e `0.035066`. A auditoria anterior documenta o colapso
  das previsões para 120 e a análise das métricas em
  [ml-audit-2026-11-06.md](./ml-audit-2026-11-06.md).
- O encoder continuou congelado em todos os experimentos. Nenhum fine-tuning foi
  executado.
- Ambiente observado: CPU, sem GPU; 31 GiB de RAM e aproximadamente 117 GB livres
  em disco no início das medições. Os treinamentos foram sequenciais, com
  `--cpu-threads 8`.

## 2. Configuração histórica

O checkpoint e os metadados históricos indicam:

| Parâmetro | Valor |
|---|---:|
| Encoder/tokenizer | BERTimbau Base, encoder congelado |
| Objetivo/cabeça | ordinal, cabeça linear e thresholds monotônicos |
| Seed | 42 |
| Learning rate | `2e-5` |
| Weight decay | `0.01` |
| Batch | 4 redações |
| Scheduler/warmup | linear, 10% |
| Épocas máximas / paciência | 8 / 2 |
| `max_length` / overlap | 256 / 32 |
| Pooling | CLS por chunk, ponderado pelo comprimento |
| Precisão | FP32 |

O baseline histórico escolheu `alpha=1`; o sweep atual avaliou alphas novos sem
alterar nem sobrescrever esse artefato.

## 3. Cache de embeddings

Foi executado um smoke test de 4 redações: tensor FP32 `[4, 768]`, finito, em
1,283 s, com RSS observado de aproximadamente 1,29 GB. A extração completa usou
somente treino e desenvolvimento:

| Split | Redações | Chunks | Shape | Tempo |
|---|---:|---:|---|---:|
| Treino | 3.194 | 6.539 | `[3194, 768]`, FP32 | 1.202,91 s |
| Desenvolvimento | 686 | 1.415 | `[686, 768]`, FP32 | 254,47 s |
| **Total** | **3.880** | **7.954** | | **1.459,28 s** |

RSS máximo medido na extração: `1.287.268 KiB` (aprox. 1,23 GiB). Checksums dos
tensores:

- Treino: `164dfb30fcd63e7b2fbaeff4ff0317af27b4d351e1492ca42e77c0dd76de1a98`.
- Desenvolvimento: `4448b6b80d2776eb46e2a2d4d9a8e55c14c767d5a3ba3b96ca4036fadcba6370`.

Durante o controle foi encontrado um cache miss causado pelo `_name_or_path` do
`encoder.config`: o mesmo encoder carregado de outro diretório recebia outra
identidade. A identidade agora ignora somente esse caminho local, assim como já
ignorava o caminho local do tokenizer; hashes dos pesos, configuração sem
caminho, tokenizer serializado, dados, pooling, comprimento, overlap e versões
continuam compondo a identidade. Os arquivos anteriores foram preservados.
Os arquivos canônicos foram migrados sem recálculo e validados contra os
checksums do manifesto. A API leu ambos os caches sem chamar o encoder:
treino em 0,336 s e desenvolvimento em 0,278 s.

Manifesto, chaves e arquivos:
[manifest.json](../artifacts/experiments/20261202-bertimbau-frozen/feature-cache/manifest.json).
As chaves canônicas são `e9949ad9…e37842fe` (treino) e
`ec2006d3…789c11ffa` (desenvolvimento).

## 4. Controle histórico usando o cache

O controle foi executado com o dataset completo e os parâmetros históricos.
O treino parou após 3 épocas por early stopping. Os resultados coincidem
exatamente com o histórico:

| Época | BCE treino | QWK macro dev | MAE macro | RMSE macro |
|---:|---:|---:|---:|---:|
| 1 | 0,460342 | 0,040267 | 28,8513 | 41,9374 |
| 2 | 0,364302 | 0,004849 | 28,6997 | 41,9885 |
| 3 | 0,353160 | 0,035066 | 28,3032 | 41,6553 |

Verificações de paridade:

- `model.safetensors` do controle e do checkpoint histórico têm o mesmo SHA-256:
  `3952fdbdeb410042e88ac6ce59a00dc32cf5398bd73e2531435037884f0d3ac5`.
- Inferência nos 686 exemplos de desenvolvimento: logits iguais bit a bit,
  diferença absoluta máxima `0`; as predições ordinalizadas também são iguais.
- Portanto, o cache preserva a inferência histórica, e não apenas as métricas
  agregadas.

Artefatos:
[controle cacheado](../artifacts/experiments/20261202-bertimbau-frozen/control-lr2e-5-seed42-cache-reuse-v2/),
[log histórico](../artifacts/models/bertimbau-frozen/training_log.json).

## 5. Experimento A — learning rates

Comparação controlada com seed 42, batch 4, até 12 épocas, paciência 5,
weight decay `0.01`, scheduler linear com warmup de 10% e os mesmos splits.
A melhor época foi selecionada por QWK macro de desenvolvimento.

| LR | Melhor época | QWK macro | MAE macro | RMSE macro | QWK C1/C2/C3/C4/C5 |
|---:|---:|---:|---:|---:|---|
| `2e-5` | 12 | 0,205846 | 25,7726 | 39,1372 | 0,2032 / 0,2455 / 0,1347 / 0,2826 / 0,1632 |
| `3e-4` | 12 | 0,437890 | 23,5918 | 36,0822 | 0,3800 / 0,4239 / 0,4093 / 0,4836 / 0,4926 |
| `1e-3` | 11 | 0,463430 | 22,7055 | 35,3102 | 0,4062 / 0,4546 / 0,4192 / 0,5054 / 0,5318 |

Em comparação, o Ridge alpha 0,1 obteve QWK `0,456626`. O LR `1e-3` o supera
por `0,006804` nesta seed, enquanto `3e-4` não o supera. O LR baixo melhorou
com mais épocas, mas permaneceu bem abaixo do Ridge.

As curvas completas de BCE e QWK, por época, estão nos logs. Resumo arredondado
`BCE/QWK`:

- `2e-5`: `0,4756/0,0631`, `0,3716/0,0042`, `0,3538/0,0342`,
  `0,3486/0,0785`, `0,3447/0,1051`, `0,3416/0,1378`,
  `0,3391/0,1627`, `0,3371/0,1770`, `0,3357/0,1868`,
  `0,3347/0,1990`, `0,3340/0,2046`, `0,3336/0,2058`.
- `3e-4`: `0,3846/0,2012`, `0,3220/0,3672`, `0,3083/0,4056`,
  `0,3014/0,4194`, `0,2963/0,4316`, `0,2924/0,4351`,
  `0,2894/0,4285`, `0,2871/0,4369`, `0,2853/0,4301`,
  `0,2841/0,4345`, `0,2832/0,4345`, `0,2826/0,4379`.
- `1e-3`: `0,3577/0,3860`, `0,3036/0,4394`, `0,2879/0,4367`,
  `0,2796/0,4482`, `0,2739/0,4564`, `0,2702/0,4558`,
  `0,2677/0,4613`, `0,2655/0,4530`, `0,2638/0,4570`,
  `0,2629/0,4533`, `0,2617/0,4634`, `0,2608/0,4616`.

As diferenças entre as curvas demonstram que a redução de BCE, sozinha, não
implica melhora monotônica de QWK. Também não se deve comparar diretamente o
controle histórico (scheduler dimensionado para 8 épocas e paciência 2) com a
linha `2e-5` acima (scheduler dimensionado para 12 épocas e paciência 5): a
segunda configuração faz parte do sweep controlado, não da reprodução histórica.

## 6. Experimento B — scheduler e warmup

Seed 42 e LR `1e-3`; cada comparação altera uma variável por vez:

| Scheduler | Warmup | Melhor época | QWK macro | MAE | RMSE | QWK C1/C2/C3/C4/C5 |
|---|---:|---:|---:|---:|---:|---|
| Linear | 10% | 11 | 0,463430 | 22,7055 | 35,3102 | 0,4062 / 0,4546 / 0,4192 / 0,5054 / 0,5318 |
| Linear | 0% | 11 | 0,464411 | 22,7405 | 35,3124 | 0,4081 / 0,4539 / 0,4223 / 0,5086 / 0,5293 |
| Constante | 0% | 7 | 0,466188 | 22,8805 | 35,3209 | 0,3891 / 0,4635 / 0,4309 / 0,5108 / 0,5367 |

Retirar warmup mantendo o scheduler linear alterou QWK em `+0,000981`.
Trocar linear por constante sem warmup alterou QWK em `+0,001777` na seed 42.
São diferenças pequenas nesta seed, portanto não isolam uma explicação completa
do colapso histórico. A repetição da configuração constante em três seeds está
na seção 9.

## 7. Experimento D — Ridge

O sweep usou os mesmos splits e selecionou por QWK macro de desenvolvimento.

| Alpha | QWK macro | MAE macro | RMSE macro | QWK C1/C2/C3/C4/C5 |
|---:|---:|---:|---:|---|
| 0,1 | 0,456626 | 23,3819 | 36,1094 | 0,3587 / 0,4351 / 0,4430 / 0,4876 / 0,5587 |
| 1 | 0,419092 | 22,0991 | 35,6137 | 0,3348 / 0,3899 / 0,3811 / 0,4742 / 0,5155 |
| 10 | 0,180298 | 25,5627 | 39,1034 | 0,1470 / 0,2049 / 0,0797 / 0,2727 / 0,1972 |
| 100 | 0,000000 | 28,7347 | 42,0310 | 0 / 0 / 0 / 0 / 0 |

Alpha 0,1 foi selecionado por QWK, embora alpha 1 tenha MAE e RMSE menores.
Cada candidato inclui, no JSON, as matrizes de confusão, distribuições de notas
e erros por competência:
[training_log.json](../artifacts/experiments/20261202-bertimbau-frozen/ridge-alpha-sweep/training_log.json).

## 8. Diagnóstico do colapso

Distribuição de notas reais por competência, na ordem `[0, 40, 80, 120, 160, 200]`:

| Competência | Treino (n=3.194) | Desenvolvimento (n=686) |
|---|---|---|
| C1 | 69, 16, 247, 1.857, 926, 79 | 15, 5, 57, 386, 202, 21 |
| C2 | 74, 60, 478, 1.201, 1.196, 185 | 20, 13, 101, 269, 244, 39 |
| C3 | 83, 104, 831, 1.492, 581, 103 | 23, 22, 190, 315, 116, 20 |
| C4 | 94, 41, 413, 1.392, 876, 378 | 21, 12, 83, 314, 176, 80 |
| C5 | 211, 185, 715, 1.218, 567, 298 | 49, 41, 162, 249, 127, 58 |

O desbalanceamento é observado, mas não prova sozinho a causa do colapso. Na
época 1 histórica, 3.192 de 3.430 notas previstas eram 120 (93,06%); na época 2,
3.415 de 3.430 (99,56%). C5 teve todas as 686 previsões iguais a 120 na época 2.

No melhor checkpoint de seed 42 da configuração constante sem warmup, as
contagens por nota no desenvolvimento são:

| Competência | Reais `[0,40,80,120,160,200]` | Previstas `[0,40,80,120,160,200]` |
|---|---|---|
| C1 | 15, 5, 57, 386, 202, 21 | 0, 0, 21, 516, 149, 0 |
| C2 | 20, 13, 101, 269, 244, 39 | 0, 5, 54, 361, 266, 0 |
| C3 | 23, 22, 190, 315, 116, 20 | 1, 8, 147, 460, 70, 0 |
| C4 | 21, 12, 83, 314, 176, 80 | 0, 7, 50, 387, 223, 19 |
| C5 | 49, 41, 162, 249, 127, 58 | 7, 41, 188, 346, 90, 14 |

Somando as competências, 2.070/3.430 (60,35%) das previsões ainda são 120,
contra 1.533/3.430 (44,69%) das notas reais. Portanto, a configuração melhora
a discriminação substancialmente, mas mantém viés residual para 120.

O LR `1e-3` com o mesmo encoder congelado atingiu QWK acima do Ridge; isso é
evidência de que as representações CLS contêm sinal discriminativo suficiente
para esta validação. Junto da melhora com LR/scheduler, isso aponta para
otimização da cabeça como fator importante no colapso anterior. Não prova que o
LR, warmup ou desbalanceamento, isoladamente, seja a causa: não foi executada
ablação de loss/ponderação, nem comparação com outros poolings.

As métricas completas de cada época — MAE, RMSE, QWK por competência, matriz de
confusão, distribuições reais/previstas e distribuição de erros — permanecem
nos `training_log.json` de cada experimento.

## 9. Repetição dos dois candidatos mais fortes

Cada checkpoint foi selecionado dentro do próprio split de desenvolvimento.
Seeds BERT `42`, `123` e `2026`; Ridge alpha 0,1 repetido com as mesmas seeds.

| Candidato | Seed | Melhor época | QWK macro | MAE macro | RMSE macro |
|---|---:|---:|---:|---:|---:|
| Frozen, LR 1e-3, constante, sem warmup | 42 | 7 | 0,466188 | 22,8805 | 35,3209 |
| mesmo | 123 | 10 | 0,487056 | 22,4956 | 35,0065 |
| mesmo | 2026 | 11 | 0,482289 | 22,9971 | 35,6584 |
| Ridge, alpha 0,1 | 42 | — | 0,456626 | 23,3819 | 36,1094 |
| mesmo | 123 | — | 0,456626 | 23,3819 | 36,1094 |
| mesmo | 2026 | — | 0,456626 | 23,3819 | 36,1094 |

| Candidato | QWK médio ± desvio-padrão amostral | MAE médio | RMSE médio |
|---|---:|---:|---:|
| Frozen, LR 1e-3, constante, sem warmup | `0,478511 ± 0,010935` | 22,7911 | 35,3286 |
| Ridge, alpha 0,1 | `0,456626 ± 0` | 23,3819 | 36,1094 |

O ganho médio de validação do Frozen é `+0,021885` QWK absoluto sobre o Ridge.
O desvio entre seeds do Frozen é maior que o do Ridge. Por competência, o QWK
médio do Frozen (desvio amostral entre seeds) foi: C1 `0,4209 (0,0280)`,
C2 `0,4663 (0,0121)`, C3 `0,4455 (0,0160)`, C4 `0,5162 (0,0071)` e
C5 `0,5436 (0,0112)`. Ridge alpha 0,1 obteve respectivamente
`0,3587 / 0,4351 / 0,4430 / 0,4876 / 0,5587`.

Como referência adicional, LR `1e-3` com scheduler linear e warmup de 10% teve
QWK `0,463430 / 0,465119 / 0,463117` nas mesmas três seeds:
média `0,463889`, desvio amostral `0,001077`. A comparação pareada com o
scheduler constante sem warmup favorece o último nas três seeds (`+0,002757`,
`+0,021937`, `+0,019172`), mas a diferença e variabilidade devem ser confirmadas
antes de generalizar.

## 10. Tempo, memória e artefatos

- Durações registradas por execução. `treino + validação` soma os tempos das
  épocas no log; `preparo` é a leitura/verificação do cache. Não inclui todo o
  startup do processo nem gravação final do checkpoint.

| Execução | Épocas | Treino + validação (s) | Preparo (s) |
|---|---:|---:|---:|
| Controle histórico cacheado | 3 | 3,47 | 0,621 |
| LR `2e-5`, seed 42 | 12 | 11,74 | 0,612 |
| LR `3e-4`, seed 42 | 12 | 13,59 | 0,607 |
| LR `1e-3`, linear/warmup 10%, seed 42 | 12 | 10,10 | 0,606 |
| LR `1e-3`, linear/sem warmup, seed 42 | 12 | 9,36 | 0,625 |
| LR `1e-3`, constante/sem warmup, seed 42 | 12 | 10,05 | 0,607 |
| LR `1e-3`, linear/warmup 10%, seeds 123 / 2026 | 12 / 12 | 10,24 / 12,54 | 0,602 / 0,628 |
| LR `1e-3`, constante/sem warmup, seeds 123 / 2026 | 12 / 12 | 14,44 / 12,61 | 0,609 / 0,622 |
| Ridge sweep alpha 0,1/1/10/100 | — | 7,071 total | — |
| Ridge alpha 0,1, seed 123 / 2026 | — | 2,742 / 2,354 | — |

- Com cache e 799 batches, as épocas Frozen levaram aproximadamente
  0,8–1,1 s de treino registrado por época nas execuções principais; o restante
  do tempo de processo inclui inicialização e gravação do checkpoint.
- Uma repetição completa de 12 épocas da configuração selecionada foi medida com
  `/usr/bin/time -v`: wall time `21,38 s`, RSS máximo `1.022.216 KiB`
  (aprox. 998 MiB), 8 threads. O log interno registrou 10,28 s de otimização e
  0,61 s de preparação/leitura do cache.
- Os logs dos sweeps anteriores não mediram RSS individual por execução; o valor
  acima é uma medição representativa do mesmo caminho de treino/cache, não uma
  medição separada de cada seed.
- O checkpoint dessa repetição e os logs de recursos estão em
  [resource-profile-seed42](../artifacts/experiments/20261202-bertimbau-frozen/resource-profile-seed42/).
- Resultados por LR, scheduler e seed estão em
  [20261202-bertimbau-frozen](../artifacts/experiments/20261202-bertimbau-frozen/).
  Os diretórios incluem `training_log.json`, `metadata.json` e os checkpoints
  melhores selecionados por desenvolvimento. Não houve backup periódico porque
  cada execução durou menos que o intervalo de 1.800 s.

## 11. Conclusão, limitações e próximos passos

1. A reprodução em cache confirmou paridade bit a bit com o controle histórico.
2. O LR `1e-3` elevou o QWK macro acima do Ridge na validação. A configuração
   constante sem warmup teve média `0,478511` em três seeds contra `0,456626`
   do Ridge alpha 0,1.
3. Esse resultado é evidência quantitativa de melhora em desenvolvimento, não
   uma estimativa imparcial de desempenho final: várias configurações foram
   comparadas no mesmo split e a seleção de épocas também usou esse split.
4. O Frozen ainda tem variabilidade entre seeds e viés de previsão para nota 120.
   Desbalanceamento é um fato; sua contribuição causal permanece hipótese.
5. Não foram realizados fine-tuning do encoder, avaliação no conjunto de teste,
   bootstrap de incerteza, ablação de loss/pesos de classe ou comparação de
   pooling. A autorização do usuário é necessária antes de usar o teste ou
   iniciar fine-tuning.
6. Suíte backend final: **96 testes aprovados**, com um aviso de depreciação
   preexistente do `starlette.testclient`/`httpx`.

## 12. Reprodutibilidade do melhor Frozen

Com `ROOT` apontando para a raiz do projeto:

```bash
cd /tmp
PYTHONPATH="$ROOT/backend" "$ROOT/.venv/bin/python" -m app.ml.train \
  --data "$ROOT/datasets/prepared" \
  --base-model "$ROOT/artifacts/models/bertimbau" \
  --output "$ROOT/artifacts/experiments/20261202-bertimbau-frozen/repro-lr1e-3-constant-seed42" \
  --objective ordinal --epochs 12 --batch-size 4 --learning-rate 1e-3 \
  --weight-decay 0.01 --patience 5 --seed 42 --max-length 256 --overlap 32 \
  --chunk-batch-size 8 --training-mode frozen \
  --embedding-cache "$ROOT/artifacts/experiments/20261202-bertimbau-frozen/feature-cache" \
  --cpu-threads 8 --scheduler-type constant --warmup-ratio 0 \
  --backup-interval-seconds 1800 --max-backups 2 \
  --run-id repro-lr1e-3-constant-seed42 --device cpu
```

Os modelos e saídas são novos; nenhum checkpoint histórico foi sobrescrito.
