# sentiment-bourse

**Le ton des actualités annonce-t-il la bourse, ou ne fait-il que la raconter ?**

Réponse sur 28 millions d'articles (2013-2026) et 91 000 tweets (2014-2016) : **il la
raconte.** Le ton suit nettement les cours des jours passés. Une fois ce ton connu, il ne
dit rien de mesurable sur la séance suivante, ni pour le marché ni pour choisir entre
grandes entreprises américaines.

![Lien entre le ton et les rendements, séance par séance](docs/img/moment.png)

*Chaque point mesure le lien entre le ton et le rendement d'une séance, avec son
intervalle de confiance à 95 %. À gauche, en orange, les séances déjà passées. En bleu,
la première séance où l'on peut agir.*

## Les trois tests

Le protocole a été [écrit et enregistré avant les résultats](docs/PROTOCOLE.md).

| Test | Effet sur la séance suivante | Intervalle à 95 % | *t* | *p* après Holm |
|---|---|---|---|---|
| Ton du marché, sur SPY | −0,3 pb par écart-type | −2,7 à +2,1 | −0,2 | 1,00 |
| Actualités, entre entreprises | corrélation de +0,3 % | −0,3 à +0,8 | 0,9 | 1,00 |
| Tweets, entre entreprises | corrélation de +0,2 % | −3,1 à +3,5 | 0,1 | 1,00 |

Un point de base (pb) vaut 0,01 %. À titre de comparaison, le même écart de ton
correspond à un marché qui avait déjà monté de 23 pb deux séances plus tôt (*t* = 12).

« Rien de mesurable » ne veut pas dire « exactement zéro ». Avec 80 % de chances de le
voir, l'étude aurait détecté un effet d'environ 3,5 pb par jour sur SPY, ou une
corrélation de 0,8 % entre entreprises pour les actualités. Pour les tweets, la limite
est bien plus haute, près de 5 % : ce test ne peut exclure qu'un effet fort.

## Trois pièges que l'étude rend visibles

**Confondre le jour de la nouvelle et le lendemain.** Le jour même, la corrélation des
tweets avec les rendements est de 6,8 % (*t* = 4,6). En datant mal les textes de quelques
heures, on « découvre » une stratégie qui n'existe pas.

**S'arrêter à une période favorable.** De 2013 à 2019, le ton des actualités semble
prédire les entreprises gagnantes (*t* = 2,1, *p* = 0,04). De 2020 à 2026, l'effet change
de signe (*t* = −0,7). La période mise de côté sert à cela.

**Juger un modèle sur ce qu'il a déjà lu.** Un modèle qui apprend lui-même les mots qui
« font monter » atteint 34 % de corrélation sur 2014, son année d'entraînement, puis
0,2 % sur la suite. Parmi ses mots préférés : *merck*, *june* et *awesome*.

## Et en argent ?

Chaque jour, on achète à l'ouverture le cinquième d'entreprises au ton le plus positif,
on vend le cinquième le plus négatif, et on solde à la clôture.

| Frais par transaction | Gain moyen par jour | Ratio de Sharpe |
|---|---|---|
| 0 pb | +0,1 pb | 0,02 |
| 2 pb | −7,9 pb | −1,98 |
| 5 pb | −19,9 pb | −4,99 |

Il n'y a rien à gagner même sans frais. Avec quatre transactions par jour, les frais
font le reste.

## Comment ça marche

1. **Mesurer le ton.** Pour les articles, GDELT compte le pourcentage de mots positifs
   moins le pourcentage de mots négatifs. Pour les tweets, le dictionnaire VADER est
   complété par des mots de bourse (*bullish*, *downgrade*...).
2. **Dater honnêtement.** Le fichier GDELT d'un jour paraît vers 07:00 UTC le lendemain :
   il sert à la séance qui suit. Un tweet compte pour la séance du jour s'il est écrit
   avant 09:00 à New York.
3. **Comparer au passé récent.** Le signal est le ton du jour moins sa moyenne sur 60
   séances, divisé par son écart-type. Une entreprise toujours critiquée n'est donc pas
   négative par nature ; seul le changement compte.
4. **Tester.** Pour le marché, une régression. Entre entreprises, une corrélation de rang
   par jour, dont on teste la moyenne. Les erreurs types de Newey-West tiennent compte du
   fait que les jours voisins se ressemblent, et la correction de Holm du fait qu'on fait
   trois tests.
5. **Vérifier par placebo.** Le signal est décalé au hasard dans le temps 1 000 fois. Le
   vrai signal ne fait pas mieux que ces faux signaux (*p* de 0,80, 0,33 et 0,92).

## Limites

- **Grandes entreprises seulement.** Ce sont les plus suivies, donc les plus vite
  corrigées. [Lopez-Lira et Tang](https://arxiv.org/abs/2304.07619) trouvent une
  prévision surtout pour les petites entreprises et les mauvaises nouvelles, et la voient
  baisser avec le temps. [Heston et Sinha](https://www.federalreserve.gov/econresdata/feds/2016/files/2016048pap.pdf)
  trouvent un effet d'un à deux jours avec un flux de nouvelles professionnel.
- **Une vitesse quotidienne.** L'étude ne dit rien des minutes qui suivent une dépêche.
- **Un ton grossier.** Compter des mots ne comprend ni l'ironie ni « moins mauvais que
  prévu ». Un modèle de langue comme FinBERT serait l'étape suivante.
- **Biais du survivant.** La liste des 91 entreprises vient du S&P 100 de 2015, reconstitué
  à la main, sans celles qui ont disparu depuis. Les actions suivies avec les tweets
  existaient toutes encore en 2017, ce qui laisse un biais plus faible.
- **Des trous.** GDELT n'a pas de fichier pour 24 jours sur 5 010, surtout en juin 2025.

## Reproduire

```bash
pip install -e ".[dev]"
pytest
python studies/run.py       # environ 1 min 30, télécharge StockNet et les cours
python studies/figures.py
```

Les moyennes quotidiennes de GDELT sont dans `data/`. Pour les recalculer depuis
l'archive (environ 180 Go lus en mémoire, 25 minutes sur 4 cœurs) :
`python -m sentiment_bourse.gdelt`.

| Fichier | Rôle |
|---|---|
| `gdelt.py`, `tweets.py`, `prices.py` | lire les données |
| `universe.py` | reconnaître une entreprise sous ses différents noms |
| `signals.py` | dater les textes et construire le signal |
| `stats.py` | tests, placebo et stratégie |
| `learned.py` | modèle qui apprend le ton des mots |

## Sources

Actualités : [The GDELT Project](https://www.gdeltproject.org/). Tweets :
[StockNet](https://github.com/yumoxu/stocknet-dataset) (Xu et Cohen, 2018, licence MIT).
Cours : Yahoo Finance. Projet d'apprentissage, pas un conseil d'investissement.
