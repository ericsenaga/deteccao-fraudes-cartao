# Detecção de Fraudes em Cartões de Crédito com Machine Learning

Projeto educacional desenvolvido para o desafio da **DIO**, com foco em identificar fraudes em transações de cartão de crédito usando métricas apropriadas para classes desbalanceadas e técnicas de explicabilidade.

## 1. Problema

A base possui **284.807 transações**, das quais apenas **492 (aproximadamente 0,1727%)** são fraudes. As outras **284.315** são transações normais. Um classificador que previsse sempre a classe normal obteria cerca de **99,83% de acurácia**, mas **recall de 0% para fraude**.

Por isso, o projeto analisa principalmente:

- **Recall (classe 1):** proporção de fraudes reais detectadas.
- **Precisão (classe 1):** proporção de alertas de fraude que estavam corretos.
- **F1-score (classe 1):** equilíbrio entre precisão e recall.
- **Average Precision (AP):** resumo do desempenho ao longo da curva precisão-recall, considerando diferentes limiares.

## 2. Base de dados

Fonte: [Dataset de transações de cartão de crédito](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv).

- **31 colunas:** `Time`, `Amount`, `V1` a `V28` e `Class`.
- **Classe-alvo:** `Class = 0` (normal) ou `Class = 1` (fraude).
- As variáveis `V1` a `V28` foram transformadas por PCA para preservar a privacidade, limitando a interpretação de seu significado original.
- O CSV é carregado diretamente pela URL com `pandas.read_csv()` e **não é versionado neste repositório**.

## 3. Preparação dos dados

1. Exploração das dimensões, valores ausentes e proporção das classes.
2. Separação de `X` (30 atributos) e `y` (`Class`).
3. Transformação de `Amount` com `np.log1p()` e substituição pela coluna `Amount_log`.
4. Separação estratificada em **80% treino** (227.845 registros, 394 fraudes) e **20% teste** (56.962 registros, 98 fraudes), com `random_state=42`.
5. Padronização com `StandardScaler` ajustado somente no treinamento para a Regressão Logística. O Random Forest e o XGBoost foram treinados sem essa padronização.
6. Tratamento do desbalanceamento por pesos: `class_weight='balanced'` no Random Forest e `scale_pos_weight` no XGBoost. **Não foi realizada reamostragem do conjunto de teste.**

## 4. Modelos treinados e resultados iniciais

Resultados obtidos no **conjunto de teste inicial**, com o limiar padrão de decisão. As métricas de precisão, recall e F1 correspondem exclusivamente à **classe 1 (fraude)**.

| Modelo | Precisão | Recall | F1-score | AP |
|---|---:|---:|---:|---:|
| Regressão Logística | 83,12% | 65,31% | 73,14% | 0,7386 |
| Random Forest | **96,05%** | 74,49% | **83,91%** | **0,8543** |
| XGBoost | 50,00% | **84,69%** | 62,88% | 0,8384 |

- A **Regressão Logística** detectou 64 das 98 fraudes.
- O **Random Forest** detectou 73 das 98 fraudes, com 3 falsos positivos.
- O **XGBoost** detectou 83 das 98 fraudes, mas gerou 83 falsos positivos.

O Random Forest apresentou o melhor **F1-score e AP** nessa comparação inicial; o XGBoost teve o maior **recall**. A acurácia, embora superior a 99% nos três casos, não foi usada como critério principal.

## 5. Ajuste do limiar e hiperparâmetros

Para explorar limiares, foi separado um conjunto de **validação** a partir dos dados de treino originais, contendo **45.569 transações e 79 fraudes**. Foram comparados os limiares de 0,5 e 0,3:

| Modelo e limiar | Precisão | Recall | F1-score | Fraudes detectadas | Falsos positivos |
|---|---:|---:|---:|---:|---:|
| RF original, 0,5 | 93,44% | 72,15% | 81,43% | 57 | 4 |
| **RF original, 0,3** | **89,71%** | 77,22% | **82,99%** | 61 | 7 |
| RF otimizado, 0,5 | 85,92% | 77,22% | 81,33% | 61 | 10 |
| RF otimizado, 0,3 | 76,83% | **79,75%** | 78,26% | **63** | 19 |

O `GridSearchCV`, com validação cruzada estratificada em três divisões e busca por **recall**, selecionou:

- `n_estimators=50`
- `max_depth=10`
- `min_samples_split=2`
- **Recall médio na validação cruzada: 0,7937**

**Escolha experimental:** Random Forest original com limiar **0,3**, por apresentar o maior F1-score nesse conjunto de validação. O Random Forest otimizado com limiar 0,3 encontrou duas fraudes a mais, mas gerou doze falsos alarmes adicionais. A escolha depende do custo de não detectar fraudes versus o custo das revisões indevidas.

> **Limitação de avaliação:** o conjunto de teste inicial foi consultado durante a comparação de algoritmos, antes da escolha final. Assim, os valores iniciais de teste **não devem ser interpretados como uma estimativa independente de desempenho da configuração final (RF original com limiar 0,3)**. Uma validação mais rigorosa exigiria um novo conjunto intocado ou um protocolo de validação aninhada. Os resultados da tabela de limiares são de validação, não do teste inicial.

## 6. Explicabilidade e SHAP

O ranking de importância global do **Random Forest original**, baseado em redução de impureza, destacou:

| Variável | Importância |
|---|---:|
| V14 | 0,179857 |
| V10 | 0,115442 |
| V12 | 0,096206 |
| V4 | 0,095646 |
| V17 | 0,095113 |

Para uma explicação local, foi usado **SHAP TreeExplainer** no modelo `rf_ajustado` (Random Forest do experimento de validação, treinado no subconjunto de treino). A transação selecionada tinha **classe real 1** e recebeu pontuação estimada de fraude **0,99**.

No gráfico *waterfall*, as maiores contribuições positivas para a saída explicada foram:

- `V14`: aproximadamente +0,12
- `V10`: aproximadamente +0,09
- `V12`: aproximadamente +0,07
- `V17`: aproximadamente +0,07
- `V4`: aproximadamente +0,06

Nesse exemplo, o gráfico parte de um valor de referência de aproximadamente **0,499** e chega a **0,99**. Esse valor de referência SHAP **não corresponde à taxa de fraudes na base**. A explicação é sobre o comportamento do modelo nessa transação; não demonstra causalidade nem revela o significado original das componentes PCA.

## 7. O que foi acrescentado em relação ao roteiro do desafio

Além da comparação dos classificadores:

- Foi medida a **Average Precision** na comparação das curvas precisão-recall.
- Foram testados os limiares **0,5 e 0,3** em validação separada.
- O Random Forest original foi comparado ao selecionado por **GridSearchCV**, incluindo falsos positivos e F1-score.
- Foi realizada uma explicação de uma transação específica com **SHAP**.

## 8. Como executar

1. Abra `deteccao_fraudes_cartao_credito.ipynb` no [Google Colab](https://colab.research.google.com/).
2. Instale as dependências indicadas em `requirements.txt`, se necessário.
3. Execute as células na ordem, desde o carregamento do CSV pela URL.
4. Examine os relatórios, matrizes de confusão, curvas ROC/precisão-recall, importâncias e gráfico SHAP.

**Dependências principais:** `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `xgboost` e `shap`.

## 9. Limitações e próximos passos

- A classe de fraude é extremamente rara; pequenas variações no número de acertos alteram bastante o recall.
- O limiar selecionado depende do equilíbrio desejado entre falsos positivos e fraudes não detectadas.
- As variáveis PCA limitam a interpretação de negócio das contribuições SHAP.
- A comparação foi exploratória e utilizou uma separação aleatória estratificada; seria interessante avaliar generalização temporal, calibração das pontuações e protocolo de teste independente.
- Como extensão, testar *undersampling* e *oversampling* **apenas nos dados de treinamento e dentro das divisões de validação cruzada**.

---

**Contexto:** projeto educacional de portfólio. Os resultados apresentados não qualificam o modelo para uso financeiro em produção sem validação e monitoramento adicionais.
