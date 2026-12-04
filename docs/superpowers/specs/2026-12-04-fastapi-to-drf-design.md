# Migração do backend FastAPI para Django REST Framework

## Intenção

Substituir o backend HTTP FastAPI existente por Django REST Framework (DRF), mantendo os caminhos, formatos de resposta, regras de negócio, persistência e integração do frontend. Não haverá uma API paralela nem reimplementação de serviços sem necessidade. A migração não deve mudar os treinamentos do corretor, seus comandos, dados ou checkpoints.

## Análise do estado atual

- `backend/app/main.py` cria uma aplicação FastAPI e declara 17 rotas. O frontend usa `/api` e seu proxy Vite aponta para `127.0.0.1:8000`.
- Rotas: health; upload/lista/detalhe/imagem/transcrição/edição/correção/auditoria/exclusão de redações; status de modelos; upload/leitura/aprovação da rubrica; inclusão de referência humana; relatório de validação.
- Entradas tipadas usam Pydantic em `backend/app/schemas/essays.py` e `backend/app/schemas/correction.py`. O contrato de erro inclui `{error:{code,message}}`, campos de validação e códigos HTTP 404, 409, 413, 422, 503 e 500 em situações específicas.
- Persistência usa SQLAlchemy sobre SQLite em `backend/app/database/store.py`, com tabelas já existentes para redações, imagens, transcrições, correções, referências e tentativas. O desenho mantém schema e banco; não migra para Django ORM.
- Regras de negócio vivem em `backend/app/services/`, `backend/app/ml/` e funções de API. Serão extraídas para wrappers reutilizáveis somente quando necessário; os serviços OCR, rubrica, correção/Ollama, `Predictor` e `score_metrics` continuam sendo a implementação de referência.
- Não há login, token, OAuth nem autenticação de usuário no código atual. A migração não adicionará autenticação. Host permitido, proteção CORS/origem e limites de upload atuais devem continuar ativos.
- O handler genérico atual converte exceções não tratadas em 500 sem log de traceback. A migração deve registrar exceção, rota e método no logger sem escrever corpo, texto da redação, imagem ou payloads privados; a resposta externa permanece genérica.
- Django e DRF não estão instalados no ambiente atual. `backend/requirements-ml.txt` inclui `backend/requirements.txt`; portanto os pacotes web serão separados para que treinamento/ML não passe a depender de Django/DRF.

## Objetivos e critérios de sucesso

- O backend principal passa a ser Django/DRF e mantém os mesmos 17 caminhos HTTP, métodos, status codes e formas de JSON consumidos pelo frontend.
- Os fluxos de upload atômico e validação da imagem, OCR e confirmação humana, correção, rubrica aprovada, evidência/citação, regras especiais, auditoria, referência e relatório mantêm o comportamento existente.
- As operações que falharem continuam falhando de forma fechada; respostas de validação e erro não expõem tracebacks, e logs locais identificam exceções não tratadas sem conteúdo de redação.
- O frontend não precisa ser alterado para consumir outra API ou outro prefixo.
- `backend/app/ml/`, artefatos, checkpoints e dados de treinamento permanecem intocados. A instalação de `backend/requirements-ml.txt` não exige Django, DRF ou servidor web; a API tem um requirements file próprio.
- Testes DRF substituem os testes FastAPI e cobrem paridade de caminhos, parsing multipart/JSON, contratos de erro, políticas de segurança, persistência SQLite e casos do corretor. Nenhum teste depende do Ollama real.

## Abordagens consideradas

1. **Trocar a camada HTTP e preservar o domínio, escolhida pelo pedido:** DRF se torna o único backend HTTP; as views chamam os mesmos serviços, Pydantic e repositórios SQLAlchemy. Menor alteração possível para cumprir a migração, mantendo contratos e banco sem uma reescrita ORM.
2. **Migrar também dados para Django ORM:** alinharia tudo a Django, mas exigiria mapear tabelas e relacionamentos e planejar migração do banco atual. Não é necessário para usar DRF e aumenta risco de perda/incompatibilidade.
3. **Executar FastAPI e DRF em paralelo ou prefixo novo:** facilita migração por endpoint, mas o usuário proibiu API paralela e isso duplicaria roteamento/contratos.

## Decisões de implementação

- Usar Django/DRF como único entrypoint de servidor, servindo `/api/...` no mesmo host/porta usados pelo Vite.
- Como o repositório só documenta Uvicorn local na porta 8000 e não contém configuração de produção, o entrypoint suportado será `PYTHONPATH=backend .venv/bin/python -P -m uvicorn app.asgi:application --host 127.0.0.1 --port 8000`; implantação externa que não esteja no repositório permanece fora desta mudança.
- Preservar as funções e objetos de serviço existentes. Reorganizar somente o necessário para torná-los importáveis fora de closures de `create_app`.
- Continuar com SQLAlchemy/SQLite e as tabelas atuais inicialmente; não criar migração de dados.
- Continuar validando entradas com os modelos Pydantic existentes, traduzindo `ValidationError` para o mesmo status e payload. DRF trata parsing HTTP, roteamento, `Response` e serialização de respostas. Evitar duplicar as mesmas regras em novos serializers; usar serializers DRF só onde agreguem validação própria não coberta pelos contratos existentes.
- Definir explicitamente ausência de autenticação/permissões de usuário para manter o comportamento atual, e portar host/origin/upload guards para Django middleware ou parsers com cobertura de teste.
- Colocar Django/DRF/servidor em `backend/requirements-api.txt`; remover dependências exclusivas do FastAPI do conjunto de API/domínio base sem adicioná-las ao conjunto ML. Manter `requirements-ml.txt` independente de Django/DRF.
- Testar instâncias com diretório e banco temporários por injeção/substituição de configuração, sem tocar no banco real, nos dados ou nos checkpoints.
- A causa dos 500 já ocorridos não pode ser confirmada sem rota e traceback de uma ocorrência. O tratamento novo permitirá identificar falhas futuras; exceções reproduzíveis durante os testes serão corrigidas na origem.

## Fora de escopo

- Alterar o pipeline, hiperparâmetros, pesos, checkpoints ou conjunto de teste do ML.
- Refazer rubrica, OCR ou prompt/fluxo do Ollama.
- Trocar SQLAlchemy por Django ORM agora.
- Adicionar autenticação que não existe hoje.
- Alterar o frontend ou introduzir `/api/v2`/endpoint paralelo.

## Validação

1. Criar testes de paridade dos contratos antes de remover a implementação FastAPI.
2. Migrar os grupos de rotas para DRF na mesma API, executar testes a cada grupo e retirar a dependência FastAPI apenas depois de todos os contratos passarem.
3. Executar toda a suíte backend, mais verificações de import/CLI dos módulos ML usando o ambiente de treino.
4. Validar que a configuração de instalação da API inclui Django/DRF e a instalação de treino permanece funcional sem essas dependências.

## Premissa sobre execução dos treinamentos

“Não afetar os treinamentos” significa não modificar módulos, comandos, dependências ou artefatos de treinamento. Esta migração não adiciona limitação de CPU/RAM para dois processos que o operador iniciar simultaneamente; nesses casos ambos ainda compartilham os recursos do computador.
