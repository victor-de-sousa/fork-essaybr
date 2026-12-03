# Validação do candidato BERTimbau — 2026-12-02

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

As cinco matrizes de confusão registradas no metadata foram inspecionadas. Há concentração em 120 pontos em todas as competências; as colunas de predição 120 somam `[445, 370, 443, 388, 332]`, total de 1.978 entre 3.430 notas (57,67%). A distribuição real soma 1.533 notas 120 (44,69%). Portanto, o número de 60,35% informado não é reproduzido pelas matrizes deste checkpoint: para este candidato, o excesso é 445 notas, ou 12,97 pontos percentuais. 120 é também a classe real mais frequente, o que torna a classe majoritária um fator de contexto, mas não explica por si só o excesso.

As linhas de valor real 120 das matrizes somam 1.111 previsões corretas em 1.533 exemplos (72,47% de recall agregado). Entre as predições 120, as origens reais agregadas são: 43 de 0, 43 de 40, 324 de 80, 1.111 de 120, 396 de 160 e 61 de 200. Isso indica erros nos dois sentidos em torno da classe 120, com maior fluxo indevido vindo de 80 e 160; não é evidência de colapso total, pois há predições de outras notas e QWK positivo em todas as competências. C5 merece atenção: tem maior MAE/RMSE e menor exatidão, embora seu QWK seja o mais alto. O QWK mede concordância ordinal ajustada ao acaso e não substitui MAE/RMSE.

## Carga, pré-processamento e fluxo de correção

- O `Predictor` carregou o diretório do candidato e informou modelo treinado/disponível, tipo ordinal e versão `bertimbau-ordinal-217f18a9e190`.
- Uma inferência real com texto sintético em português retornou cinco notas inteiras na escala permitida `{0, 40, 80, 120, 160, 200}` e a versão esperada. Essa inferência é um teste funcional, não uma estimativa de qualidade.
- Para o mesmo texto, `encode_essays` com o tokenizer do candidato e com o tokenizer-fonte produziu os mesmos IDs, máscaras e associação dos segmentos. A configuração de chunking registrada é `max_length=256`, `overlap=32`; os pesos do encoder candidato também coincidem com os do encoder-fonte. Isso valida a compatibilidade observada do pré-processamento e do encoder com o pipeline registrado.
- A rota real FastAPI de correção foi exercitada em banco temporário: upload, transcrição e correção responderam 201/200/200, e a correção persistida foi recuperada com sucesso. O modelo foi o `Predictor` real do candidato. Para isolar a integração de transporte, validação do formato e persistência, o adaptador de serviço de correção foi substituído por um stub mínimo que invocou o validador real e devolveu os escores reais do modelo; portanto, não foi testada a chamada de produção ao rubricador/Ollama nem a configuração operacional desse serviço.
- `backend/tests/test_ml.py`: 10 testes passaram. O aviso de depreciação emitido pelo TestClient/HTTPX não impediu os testes.

## Decisão e pendências

O checkpoint está tecnicamente carregável e integrado ao caminho da API até a persistência dos escores; está apto a ser candidato para a avaliação final reservada. Ainda não foi promovido como modelo de produção nem substituiu o diretório configurado por padrão. Antes da avaliação final, definir e congelar o protocolo/critério de seleção usando somente treino e validação. Depois, executar uma única avaliação no teste independente, sem ajustar o modelo ou os critérios com base nesse resultado.

Pendências: confirmar em ambiente operacional a integração completa com o rubricador/Ollama; rever a discrepância entre 60,35% reportado e 57,67% reconstruído para este checkpoint; e, após congelar candidato e protocolo, executar a avaliação final no conjunto reservado. Nenhum resultado do conjunto de teste foi usado nesta validação.
