# Detecção de Usuários e Comunidades de Discurso de Ódio em Redes Sociais: Uma Análise Comparativa entre Aprendizado de Máquina Tradicional e Redes Neurais em Grafos.

## Objetivo

O projeto tem como objetivo analisar e identificar usuários e comunidades associados à disseminação de discurso de ódio no Twitter, investigando como características individuais e relacionais podem contribuir para a detecção desses usuários.

## O que foi desenvolvido

- **Análise exploratória:** investigação das características dos usuários e comparação entre os grupos *hateful* e *normal*.
- **Análise de redes:** estudo das propriedades estruturais da rede de retweets, incluindo métricas de centralidade e homofilia.
- **Detecção de comunidades:** aplicação dos algoritmos Louvain, Leiden e Label Propagation para identificar comunidades e analisar sua associação com usuários classificados como *hateful*.
- **Classificação de usuários:** comparação entre modelos tradicionais de aprendizado de máquina (Regressão Logística, SVM, Random Forest e XGBoost) e redes neurais (MLPs e GraphSAGE).
- **Comparação de características:** avaliação de diferentes combinações de atributos individuais, estruturais e de vizinhança.
- **Avaliação experimental:** comparação dos modelos utilizando métricas como PR-AUC, ROC-AUC, F1-score, precisão, recall e acurácia.

## Dataset

Foi utilizado o dataset **Hateful Users on Twitter**, que contém aproximadamente 100 mil usuários e uma rede de retweets, com cerca de 5 mil usuários anotados como *hateful* ou *normal*.

- [Acessar dataset no Kaggle](https://www.kaggle.com/datasets/manoelribeiro/hateful-users-on-twitter)

## Artigo de referência

O projeto utiliza como referência o artigo:

**Characterizing and Detecting Hateful Users on Twitter** (Ribeiro et al., 2018).

O trabalho propõe uma abordagem centrada nos usuários, explorando características de seus perfis e conexões na rede social para identificar usuários associados ao discurso de ódio.

- [Acessar artigo](https://arxiv.org/abs/1803.08977)
- [Acessar versão publicada (ICWSM 2018)](https://doi.org/10.1609/icwsm.v12i1.15057)
