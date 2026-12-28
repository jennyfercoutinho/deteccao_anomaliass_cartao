# Detecção de Fraudes em Transações de Cartão de Crédito

Projeto prático de Machine Learning para identificar transações fraudulentas em um cenário altamente desbalanceado, desenvolvido em Python no Google Colab durante o Bootcamp **Santander - Dados com Python e IA** da [DIO](https://dio.me).

## O problema e por que a acurácia engana

A base utilizada (`creditcard.csv`, carregada diretamente pelo link oficial sem subir o arquivo para o repositório) contém transações reais de cartão de crédito, com as variáveis `V1` a `V28` anonimizadas por PCA, além de `Time`, `Amount` e a classe alvo `Class` (`0` = normal, `1` = fraude).

Ao analisar a distribuição das classes, o desbalanceamento fica evidente:
- **Transações normais (`0`):** ~99,83% (`0.998273`)
- **Fraudes (`1`):** ~0,17% (`0.001727`)

Nesse cenário, um modelo que simplesmente respondesse "não é fraude" para todas as compras teria **~99,83% de acurácia**, mas não detectaria **nenhuma** fraude. Por isso, o foco da avaliação sai da acurácia e vai para as métricas da **classe de fraude (`1`)**:
- **Recall:** entre todas as fraudes reais, quantas o modelo conseguiu encontrar.
- **Precisão:** entre os alertas de fraude disparados, quantos eram realmente fraude.
- **F1-score:** equilíbrio entre precisão e recall.

## Preparação dos dados

1. Carregamento do dataset diretamente pela URL com `pandas` (protegido com `try/except`).
2. Transformação logarítmica do valor da transação com `np.log1p` (`Amount_log`) para reduzir o impacto de valores muito extremos, removendo a coluna `Amount` original da matriz de entrada `X`.
3. Separação em treino (80%) e teste (20%) com `train_test_split(..., test_size=0.2, random_state=42, stratify=y)` para manter a mesma proporção de fraudes (`0,17%`) nos dois conjuntos (`98` fraudes entre `56.962` transações no teste).
4. Padronização das features com `StandardScaler` **após** a divisão (`fit_transform` apenas no treino e `transform` no teste), evitando vazamento de dados (*data leakage*).

## Comparação entre modelos (classe `1` — Fraude)

| Modelo | Precision | Recall | F1-score | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| Regressão Logística *(baseline, limiar `0.5`)* | `0.83`* | `0.65`* | `0.73`* | `1.00` |
| Random Forest *(`class_weight='balanced'`, limiar `0.5`)* | `0.96` | `0.76` | `0.85` | `1.00` |
| Random Forest *(`class_weight='balanced'`, limiar `0.3`)* | `0.94` | `0.83` | `0.88` | `1.00` |


Nas curvas de avaliação do Random Forest:
- **Curva ROC:** `AUC = 0.95`
- **Curva Precisão-Recall:** `AP = 0.87` *(métrica mais informativa para dados desbalanceados)*

## Limiar de decisão escolhido e o que o SHAP mostrou

- **Limiar escolhido (`0.3` no Random Forest):** baixar o ponto de corte de `0.5` para `0.3` elevou o **recall** de **76% para 83%** (encontrando mais fraudes reais), mantendo a **precisão** em **94%** e subindo o **F1-score** de **`0.85` para `0.88`**. Em fraude, reduzir fraudes não detectadas compensa investigar alguns poucos alertas extras.
- **Importância das variáveis:** as mais relevantes foram `V14`, `V10`, `V12`, `V4`, `V11`, `V17` e `V3`.
- **SHAP (amostra de 200 transações do teste):** confirmou o mesmo grupo de variáveis no topo. Valores **baixos** em `V12`, `V14`, `V10`, `V3` e `V17` empurram a previsão para **fraude** (`1`), enquanto em `V4` e `V11` acontece o inverso (valores **altos** empurram para **fraude**).

## O que mudou em relação à abordagem da Expert

- A padronização com `StandardScaler` foi aplicada **depois** do `train_test_split` (em vez de antes no `df` inteiro) para evitar vazamento de dados.
- Foi adicionado tratamento de exceção (`try/except`) ao carregar a base pelo link.
- O ajuste de limiar (`0.5` → `0.3`) foi aplicado e comparado diretamente no **Random Forest** com `class_weight='balanced'`.
- O gráfico SHAP foi calculado em uma amostra de `200` linhas do conjunto de teste, tratando o formato retornado tanto em versões antigas quanto recentes da biblioteca `shap`.
