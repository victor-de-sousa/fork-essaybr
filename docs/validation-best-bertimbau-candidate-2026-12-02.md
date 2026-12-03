**# Validação do candidato BERTimbau — 2026-12-02

## Escopo e proteção dos dados

Validado o candidato `constant-no-warmup-lr1e-3-seed123` em `artifacts/experiments/20261202-bertimbau-frozen/constant-no-warmup-lr1e-3-seed123`. Esta etapa não treinou modelos, não alterou hiperparâmetros e não abriu nem avaliou o conjunto de teste independente. Foram usados apenas o checkpoint, o código e a validação já registrada nos artefatos.

Os pesos do candidato têm SHA-256 `0d41263d0131e97204c93d9338d859cfad7d5b79b03b231c19c814a952dacdb4`. Os pesos históricos em `artifacts/models/bertimbau-frozen/model.safetensors` têm SHA-256 `3952fdbdeb410042e88ac6ce59a00dc32cf5398bd73e2531435037884f0d3ac5`. Ambos foram conferidos após os testes; não foram sobrescritos. O candidato contém também `checkpoint-last`, igualmente preservado.

## Métricas e distribuição na validação

O `metadata.json` do candidato registra MAE macro 22,4956, RMSE macro 35,0065 e QWK macro 0,487056429 (melhor época 10). Por competência:

| Competência | MAE | RMSE | QWK | Exatidão |
|---|---:|---:|---:|---:|
| C1 | 16,3265 | 29,6136 | 0,4320 | 64,58% |
| C2 | 22,0991 | 34,7251 | 0,4795 | 53,35% |
| C3 | 22,5073 | 34,3537 | 0,4430 | 51,60% |
| C4 | 22,4490 | 34,9927 | 0,5243 | 52,19% |
| C5 | 29,0962 | 41,3476 | 0,5565 | 42,27% |

As cinco matrizes de confusão registradas no metadata foram inspecionadas. Há concentração em 120 pontos em todas as competências; as colunas de predição 120 somam `[445, 370, 443, 388, 332]`, total de 1.978 entre 3.430 notas (57,67%). A distribuição real soma 1.533 notas 120 (44,69%). Portanto, para este candidato, o excesso é 445 notas, ou 12,97 pontos percentuais. 120 é também a classe real mais frequente, o que torna a classe majoritária um fator de contexto, mas não explica por si só o excesso.

### Origem dos 60,35% e consistência dos cálculos

A origem exata dos 60,35% está em `docs/ml-training-experiments.md`, seção 8: aquele parágrafo soma as distribuições previstas do checkpoint de seed 42, época 7. As contagens de 120 daquela tabela são `516 + 361 + 460 + 387 + 346 = 2.070`; `2.070 / (686 × 5) = 60,35%`. O candidato solicitado aqui é seed 123, época 10. Suas matrizes têm `445 + 370 + 443 + 388 + 332 = 1.978`; `1.978 / 3.430 = 57,67%`. A diferença é 92 notas (2,68 pontos percentuais). A distribuição real é a mesma validação nos dois casos: `1.533 / 3.430 = 44,69%`. Assim, os dois resultados originais estão corretos para checkpoints diferentes; a divergência veio de atribuir ao candidato seed 123 o percentual do seed 42 no relatório anterior. Nenhum artefato original foi editado.

As linhas de valor real 120 das matrizes somam 1.111 previsões corretas em 1.533 exemplos (72,47% de recall agregado). Entre as predições 120, as origens reais agregadas são: 43 de 0, 43 de 40, 324 de 80, 1.111 de 120, 396 de 160 e 61 de 200. Isso indica erros nos dois sentidos em torno da classe 120, com maior fluxo indevido vindo de 80 e 160; não é evidência de colapso total, pois há predições de outras notas e QWK positivo em todas as competências. C5 merece atenção: tem maior MAE/RMSE e menor exatidão, embora seu QWK seja o mais alto. O QWK mede concordância ordinal ajustada ao acaso e não substitui MAE/RMSE.

Os cálculos foram refeitos a partir das cinco matrizes do metadata, considerando linhas como notas reais e colunas como previstas (convenção de `sklearn.metrics.confusion_matrix`). Para cada competência, as somas das células são 686; MAE e RMSE ponderados pelas células, e QWK calculado independentemente pela discordância quadrática esperada a **partir** das marginais, coincidem com os valores registrados. As médias aritméticas dos cinco MAEs, RMSEs e QWKs reproduzem as métricas macro do metadata: 22,4956268, 35,0065337 e 0,487056429. A matriz separada de nota total também tem 686 observações e reproduz MAE 100,1166181, RMSE 138,7406919 e QWK 0,583238704. A macro-QWK é média dos cinco QWKs por competência; não se deve somar/mesclar matrizes e tratar o resultado como macro-QWK, pois QWK é não linear. Para a frequência agregada de notas, somar as marginais das cinco matrizes e dividir por 3.430 é correto. A validação também passou em 52 testes focados de métricas, serviço de correção e rubrica (`test_metrics.py`, `test_correction.py`, `test_rubric.py`). Não foi encontrada inconsistência de métrica ou agregação no candidato.

## Carga, pré-processamento e fluxo de correção

- O `Predictor` carregou o diretório do candidato e informou modelo treinado/disponível, tipo ordinal e versão `bertimbau-ordinal-217f18a9e190`.
- Uma inferência real com texto sintético em português retornou cinco notas inteiras na escala permitida `{0, 40, 80, 120, 160, 200}` e a versão esperada. Essa inferência é um teste funcional, não uma estimativa de qualidade.
- Para o mesmo texto, `encode_essays` com o tokenizer do candidato e com o tokenizer-fonte produziu os mesmos IDs, máscaras e associação dos segmentos. A configuração de chunking registrada é `max_length=256`, `overlap=32`; os pesos do encoder candidato também coincidem com os do encoder-fonte. Isso valida a compatibilidade observada do pré-processamento e do encoder com o pipeline registrado.
- A rota real FastAPI de correção foi exercitada em banco temporário: upload, transcrição e correção responderam 201/200/200, e a correção persistida foi recuperada com sucesso. O modelo foi o `Predictor` real do candidato. Para isolar a integração de transporte, validação do formato e persistência, o adaptador de serviço de correção foi substituído por um stub mínimo que invocou o validador real e devolveu os escores reais do modelo; portanto, não foi testada a chamada de produção ao rubricador/Ollama nem a configuração operacional desse serviço.
- `backend/tests/test_ml.py`: 10 testes passaram. O aviso de depreciação emitido pelo TestClient/HTTPX não impediu os testes.

### O que ainda validar operacionalmente no rubricador/Ollama

O código mostra que o escore supervisionado do `Predictor` entra em `CorrectionService.correct` como evidência auxiliar. A correção final do sistema é gerada por duas chamadas independentes ao Ollama e, se houver divergência, uma terceira chamada de revisão; depois são validadas contra a rubrica aprovada e regras especiais podem ajustar notas. Logo, essa rota não é uma inferência pura do candidato e não deve ser usada como substituta da avaliação das previsões brutas do checkpoint.

Nenhuma conexão ao Ollama nem ao endpoint de status foi feita nesta etapa. Antes de validar a correção completa em ambiente operacional, verificar: (1) `MODEL_DIR` aponta explicitamente ao candidato e a versão reportada corresponde a `bertimbau-ordinal-217f18a9e190`; (2) a rubrica ENEM correta foi conferida por pessoa, aprovada, com PDF/fonte e hash íntegros, cinco competências, descritores e regras especiais completos; (3) modelo local de embeddings está instalado e o índice recupera citações da versão aprovada; (4) Ollama está em loopback e o `OLLAMA_MODEL` configurado está instalado (o padrão é `qwen2.5:7b`); (5) o modelo respeita saída JSON/schema, IDs de fatos, citações literais e evidências com posições corretas; (6) as duas avaliações independentes e eventual revisão completam dentro de recursos/timeout; (7) falhas, divergências, regras de anulação e persistência/auditoria são verificadas sem produzir correção incompleta como concluída. O endpoint de status do aplicativo consulta `/api/tags` localmente e pode ser usado nessa verificação operacional; não foi chamado aqui.

## Decisão e pendências

O checkpoint está tecnicamente carregável e o pré-processamento/métricas são consistentes. Está pronto para a avaliação final reservada **se o alvo avaliado for o preditor supervisionado bruto**, com candidato e protocolo de métricas congelados antes de abrir o teste. Isso não certifica ainda a correção ponta a ponta com rubricador/Ollama. O candidato não foi promovido como modelo de produção nem substituiu o diretório configurado por padrão.

Pendências: confirmar em ambiente operacional a integração completa com o rubricador/Ollama caso se pretenda certificar o fluxo de correção completo; congelar por escrito candidato, entrada avaliada (previsões brutas), métricas e regras de reporte usando treino/validação; então executar uma única avaliação no conjunto reservado. A discrepância foi explicada: 60,35% é o seed 42 e 57,67% é o seed 123. Nenhum resultado do conjunto de teste foi usado nesta validação.
**