# Memecoins: Pump or Dump? (Kaggle)

Minha solução para a competição [Memecoins: Pump or Dump?](https://www.kaggle.com/competitions/memecoins-pump-or-dump): decidir, 60 segundos depois que um token migra do pump.fun, se vale comprar e com qual take-profit. É um problema de decisão sob incerteza com dados on-chain, eventos raros e restrição de tempo.

## Destaques

- **Pipeline completo, do dado bruto à decisão:** milhões de swaps em Parquet viram 97 features para mais de 50 mil tokens, com 18,5 milhões de pares token–carteira na reputação.
- **Dentro do limite com folga:** o notebook final treina do zero em CPU, sem internet, e rodou em **8 minutos** no Kaggle, com limite de 1 hora.
- **Vazamento zero:** um teste automático apaga os tokens posteriores e confere o histórico a cada execução. Diferença: **0,0**.
- **Reprodutível:** a execução no Kaggle bateu com a local até **1e-15**, mesmo com versões diferentes do LightGBM.
- **417 configurações de 37 famílias** comparadas no mesmo período, com duas seeds.
- **12.015 combinações de features** avaliadas contra 40 placebos, com checkpoint em SQLite e execução em partes.

## O problema

Para cada token, a decisão é um take-profit `tp ∈ {0} ∪ [3, 100]`:

- se o pico do preço atinge `tp`, o resultado é `tp − 1,3`;
- se não atinge, o resultado é `max(final_x − 1,3, −1)`;
- `tp = 0` significa não comprar.

As regras exigem treino dentro da execução, uso só de tokens já resolvidos (1 h depois da decisão) e decisão isolada por token, sem ranking dentro do dia.

## Abordagem

**Features.** Leio um dia por vez, só com as colunas necessárias:

- fita da curva de bonding e primeiro minuto de negociação no pool;
- estrutura de holders e histórico do criador;
- características do lançamento;
- reputação das carteiras compradoras, calculada de forma cumulativa;
- regime de mercado.

**Modelos.** Estimo `P(pico ≥ k)` para 3x, 4x, 5x, 7x e 10x de três formas: binários separados (`sep`), cadeia de hazard em tempo discreto (`haz`) e multiclasse por faixas de pico (`mc`).

**Decisão por valor esperado.** `EV(k) = P(k)·(k − 1,3) + (1 − P(k))·h_k`, onde `h_k` é o resultado médio de quem não atingiu `k`.

**Solução final.** Um LightGBM multiclasse dá o EV de cada nível e um CatBoost prevê o pico. A combinação dos dois decide a compra e ajusta o `tp` dentro da faixa escolhida.

## Resultados

Log loss somada nos cinco níveis, em 58 dias de walk-forward (menor é melhor):

| modelo | 30 dias iniciais | 21 dias do meio | 7 dias finais |
|---|---|---|---|
| `sep` (referência) | 1,0987 | 0,9981 | 0,9866 |
| `mc` | 1,0957 | 0,9958 | 0,9851 |
| `haz` | 1,0962 | 0,9964 | **0,9808** |
| média dos três | **1,0946** | **0,9957** | 0,9831 |

- A **média dos três modelos superou a referência nos três períodos**.
- Modelar a **estrutura ordinal** ajudou onde os eventos são mais raros: `haz` teve log loss menor que a referência em todos os níveis e períodos.
- Nos 2% de tokens com maior chance prevista de 10x, o `haz` previu **6,5%** e a frequência real foi **6,6%**.

## Testes

| teste | escala | controle |
|---|---|---|
| comparativo de modelos | 417 configurações, 37 famílias, 4.788 tokens de teste | corte temporal com embargo de 2 h, duas seeds |
| ensembles | 51 combinações em 3 conjuntos de features (153 configurações) | parâmetros escolhidos com uma janela de fora |
| combinações aritméticas | 12.015 receitas em 4.005 pares | 40 placebos e teste de permutação |
| features novas dos swaps | 25 features em 6 famílias | 8 placebos, 4 janelas, 4 seeds e período inédito |
| target encoding | 775 treinos, 0 falhas | categorias embaralhadas e período inédito |
| target encoding nos modelos | 39 combinações em 6 modelos | 3 controles e regra de aprovação fixada antes |
| hiperparâmetros | 9 buscas de 30 tentativas com Optuna | seleção em períodos anteriores ao teste |

Nesses testes, a feature que não se confirmou fora do período de escolha ficou fora do modelo.

## Código

| caminho | conteúdo |
|---|---|
| [`notebooks/pump_or_dump_final.ipynb`](notebooks/pump_or_dump_final.ipynb) | solução final, do dado bruto ao `submission.csv` |
| `src/features.py` | as 90 features da base e o teste de vazamento |
| `src/final.py` | modelo final e decisão |
| `src/modelos_ev.py` | `sep`, `haz`, `mc`, regra de EV e walk-forward |
| `features_manuais/` | 25 features novas dos swaps e avaliação contra placebos |
| `binario_3x/` | busca de 12.015 combinações, retomável |
| `binario_te/` | target encoding com controles embaralhados |
| `tools/build_nb.py` | monta o notebook a partir das partes de `src/` |

```bash
python tools/build_nb.py notebooks/pump_or_dump_final.ipynb src/features.py src/final.py
```

Os dados da competição não são redistribuídos. O notebook roda no Kaggle com a competição anexada.

## Stack

Python, pandas, NumPy, LightGBM (CPU e CUDA), CatBoost, XGBoost, RAPIDS, Optuna, scikit-learn, SciPy, SQLite, Parquet.

## Créditos

Base no notebook oficial *Pump or Dump 1: Minimal submission* e ideias das soluções abertas de Petro S, emoslut e viktorparamonov: features da fita, reputação de carteiras e decisão por valor esperado.
