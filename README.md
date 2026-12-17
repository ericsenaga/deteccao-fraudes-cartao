Detecção de Fraudes em Cartões de Crédito com Machine Learning

2. Sobre o projeto

Explique:

Qual problema você tentou resolver.
Por que detectar fraude é importante.
Por que a acurácia não é suficiente.

Mencione que aproximadamente 0,17% das transações são fraudulentas.

3. Tecnologias utilizadas

Liste:

Python
Pandas
NumPy
Matplotlib
Seaborn
Scikit-learn
XGBoost
SHAP
Google Colab
4. Sobre o dataset

Registre:

284.807 transações.
284.315 transações normais.
492 transações fraudulentas.
31 colunas.
Variável-alvo: Class.

Também inclua o link original do dataset:

Base de dados de transações de cartão de crédito

Explique que o arquivo não está incluído no repositório.

5. Preparação dos dados

Descreva:

Separação de entrada e resposta.
Transformação de Amount com np.log1p.
Divisão estratificada.
Padronização para Regressão Logística.
Ponderação da classe minoritária nos modelos que utilizaram esse recurso.
6. Resultados

Inclua a tabela comparativa que construímos no Passo 3.

Destaque que:

O XGBoost apresentou maior recall no teste inicial.
O Random Forest apresentou maior precisão, F1-score e AP naquela comparação.
7. Otimização

Explique que você testou diferentes limiares.

Registre os resultados de 0,5 e 0,3 e descreva por que considerou o limiar 0,3 uma escolha provisória.

Inclua os hiperparâmetros encontrados pelo GridSearchCV:

max_depth=10
min_samples_split=2
n_estimators=50

Recall médio na validação cruzada: 79,37%.

8. Explicabilidade com SHAP

Aqui está uma das partes mais interessantes!

Explique que:

A transação analisada era fraudulenta.
O modelo atribuiu uma pontuação de 0,99.
V14 apresentou a maior contribuição positiva.
V10, V12, V17 e V4 também contribuíram.
As variáveis PCA não permitem identificar diretamente as características originais da compra.
9. Melhorias em relação às aulas

Registre o que você acrescentou ao projeto, por exemplo:

Comparação do Average Precision.
Experimentação dos limiares 0,5 e 0,3.
Comparação entre Random Forest original e otimizado.
Interpretação de uma transação específica com SHAP.
10. Como executar

Explique:

Abrir o notebook no Google Colab.
Executar as células de instalação das bibliotecas.
Executar o restante das células na ordem.
Aguardar o treinamento e observar os resultados.
