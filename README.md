# Análise e Modelagem de Dados de Filmes (MovieLens)

Projeto de portfólio focado em **transformação e modelagem de dados com pandas**: parte de um dataset relacional bruto (filmes, avaliações, tags e links externos), limpa, modela em formato analítico e extrai insights com visualizações.

## Dataset

[MovieLens ml-latest-small](https://grouplens.org/datasets/movielens/) (GroupLens Research, Universidade de Minnesota) — 100.836 avaliações de 610 usuários sobre 9.742 filmes. Os dados **não estão versionados no repositório**; são baixados localmente via script.

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems.

## Estrutura

```
scripts/download_data.py   # baixa e extrai o dataset oficial em data/
src/transform.py           # funções de limpeza, transformação e modelagem (testadas)
tests/test_transform.py    # testes unitários das funções de transformação
notebooks/analise_filmes.ipynb  # extração -> diagnóstico -> transformação -> análise
```

## Como rodar

```bash
python -m venv .venv
.venv\Scripts\activate       # Windows
source .venv/bin/activate    # Linux/Mac

pip install -r requirements.txt
python scripts/download_data.py
jupyter notebook notebooks/analise_filmes.ipynb
```

## Testes

```bash
pytest -q
```

## O que o projeto demonstra

- Modelagem de um dataset relacional (múltiplas tabelas ligadas por `movieId`/`userId`) em uma tabela analítica única (`movie_summary`) e uma tabela fato de gêneros (`movie_genres`)
- Transformações comuns em dados reais: extração de features via regex (ano embutido no título), parsing de campos multivalorados (gêneros separados por `|`), conversão de timestamp Unix
- Cálculo de métrica ponderada (score bayesiano) para lidar com viés de baixo volume de amostras
- Separação entre lógica de transformação (testável, em `src/`) e storytelling/visualização (notebook)

## Stack

- pandas
- matplotlib
- Jupyter
- pytest
