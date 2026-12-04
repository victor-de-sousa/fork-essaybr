# Desenho: migração gradual da API para Django REST Framework

## Intenção

Investigar e tornar observáveis os erros HTTP 500 e iniciar uma migração de baixo risco da camada HTTP para Django REST Framework (DRF), sem interferir no treinamento, nos checkpoints ou no comportamento atual do corretor.

## Objetivos

- Registrar exceções não tratadas no log do servidor com traceback, método e rota, preservando uma resposta genérica ao cliente.
- Criar uma aplicação Django/DRF isolada e expor uma pequena fatia sob `/api/v2`, mantendo FastAPI e as rotas existentes.
- Validar compatibilidade de resposta e integração com a aplicação atual antes de mover outras rotas.
- Identificar a causa concreta de 500s futuros com os logs; sem amostra/traceback, a causa dos erros já observados continua desconhecida.

## Fora de escopo

- Migrar de uma só vez todos os endpoints ou trocar o servidor em produção.
- Reescrever serviços, OCR, correção, armazenamento de modelos ou banco SQLAlchemy/SQLite.
- Alterar ou importar mudanças de framework nos módulos `backend/app/ml/` e scripts de treinamento.
- Mudar hiperparâmetros, checkpoints, dados ou contratos atuais da API.
- Registrar texto de redação, imagens, payloads do rubricador/Ollama ou outros dados do usuário em logs.

## Abordagens consideradas

1. **Migração por fatias, escolhida:** manter FastAPI como entrada atual, montar a aplicação ASGI Django/DRF sob `/api/v2`, e migrar endpoints em etapas após testes de paridade. Novas dependências DRF ficam em `backend/requirements-drf.txt`; `backend/requirements-ml.txt` e as rotas atuais permanecem independentes. Permite reversão simples e testes por rota; exige validar a montagem ASGI e a configuração do Django.
2. **Troca integral para Django/DRF:** migrar todos os endpoints e mudar o servidor de entrada numa entrega. Tem uma arquitetura final mais uniforme, mas amplia muito a superfície de regressão e acopla a migração de API ao acesso atual a arquivos, SQLAlchemy e serviços.
3. **Manter FastAPI e apenas melhorar o log:** é o menor risco e ajuda a encontrar as falhas, mas não atende ao pedido de introduzir DRF.

## Decisões e restrições

- O usuário escolheu a migração gradual especificamente para não afetar os treinamentos.
- A primeira fatia proposta é somente leitura: `/api/v2/health` e `/api/v2/model/status`. As rotas atuais permanecem fonte de verdade e nenhum cliente existente é redirecionado nesta fase.
- O log de exceções não inclui corpo da requisição nem conteúdo da redação. A resposta 500 continua sem stack trace e sem detalhes internos.
- O projeto DRF é carregado apenas pelo caminho de API. Instalar suas dependências não será requisito do ambiente de treinamento.
- Os serviços e `Predictor` são reutilizados por interfaces pequenas; não se move nem se duplica a lógica em `backend/app/ml/`.
- Os testes devem cobrir o endpoint DRF direto e a montagem em ASGI/FastAPI, além de provar que o handler de erro registra a exceção sem revelar seus detalhes na resposta.

## Critérios de sucesso da primeira fase

- Uma exceção simulada gera log com traceback, método e rota, mas a resposta cliente preserva código/mensagem genéricos.
- `/api/v2/health` e `/api/v2/model/status` funcionam pela aplicação servida atual com respostas compatíveis com o formato existente.
- As rotas antigas e sua suíte de testes continuam funcionando sem alteração de contrato.
- Instalar/usar o conjunto `requirements-ml.txt` não passa a exigir Django/DRF; nenhum arquivo de treinamento, artefato ou checkpoint é tocado.
- O teste não chama Ollama nem qualquer serviço externo; chamadas a dependências locais são substituídas por doubles.

## O que fica para a implementação

Antes de codificar, o usuário revisa e aprova este desenho. Depois será preparado um plano de implementação com a ordem de diagnóstico/logging, scaffold DRF isolado, primeira fatia de leitura, testes de paridade e verificação da suíte existente. A migração de endpoints com escrita só será proposta após a primeira fatia passar e após a causa dos 500s concretos ser observada.
