# Protocole, écrit avant de voir les résultats

Ce fichier a été enregistré dans l'historique git avant le premier croisement entre
le ton des nouvelles et les cours. Il sert à ne pas choisir après coup le réglage qui
donne le plus beau résultat. Tout écart est noté à la fin.

## Question

Le ton des actualités ou des réseaux sociaux annonce-t-il le mouvement suivant de la
bourse, ou ne fait-il que décrire un mouvement déjà passé ?

## Données

| Source | Période | Contenu |
|---|---|---|
| GDELT, graphe de connaissances 1.0 | avril 2013 à décembre 2026 | ton de tous les articles du thème « bourse », par jour UTC |
| StockNet | janvier 2014 à mars 2016 | tweets horodatés sur 87 actions américaines |
| Yahoo Finance | 2013 à 2026 | cours d'ouverture et de clôture ajustés (SPY et grandes entreprises) |

Les cours utilisés avec les tweets sont ceux livrés avec StockNet, qui contiennent
aussi des entreprises disparues depuis 2017.

## Ce qu'on savait, et quand

- Le fichier GDELT du jour *d* paraît vers 07:00 UTC le jour *d+1*, avant l'ouverture
  de New York. Il sert donc à la première séance qui suit *d*. Les nouvelles du
  vendredi, du samedi et du dimanche servent au lundi.
- Un tweet écrit avant 09:00, heure de New York, sert à la séance du jour. Après
  09:00, il sert à la séance suivante.
- Le signal est comparé au rendement **de l'ouverture à la clôture**. Le saut entre la
  clôture de la veille et l'ouverture est mesuré à part, car personne ne peut
  l'obtenir en achetant à l'ouverture.

## Signal

Ton moyen de la fenêtre, moins la moyenne des 60 séances précédentes, divisé par leur
écart-type. Il faut au moins 3 articles ou tweets dans la fenêtre et 20 séances
d'historique. Aucun de ces nombres ne sera optimisé.

Ton GDELT : pourcentage de mots positifs moins pourcentage de mots négatifs, tel que
fourni. Ton d'un tweet : VADER complété par une courte liste de mots de bourse fixée
dans le code. Les textes répétés et les tweets citant plus de 5 actions sont retirés.

## Trois tests principaux

1. **Marché** : pente du rendement de SPY sur le ton du marché.
2. **Entreprises, actualités** : corrélation de rang, chaque jour, entre le ton des
   entreprises et leur rendement ; on teste sa moyenne. Il faut 20 entreprises.
3. **Entreprises, tweets** : le même test sur StockNet.

Erreurs types de Newey-West avec 5 retards, correction de Holm sur les trois tests.

**Règle de décision.** On dit que le ton « annonce » la bourse si le test reste
significatif à 5 % après Holm. Pour les deux tests GDELT, l'effet doit aussi garder son
signe et rester significatif à 5 % sur 2020-2026, période regardée séparément.

## Analyses secondaires, rapportées quel que soit le résultat

- Profil dans le temps : même mesure de 5 séances avant à 5 séances après.
- Placebo : le signal est décalé de force dans le temps, 1 000 fois.
- Stratégie : acheter chaque jour le cinquième le plus positif et vendre le plus
  négatif, de l'ouverture à la clôture, avec 0, 2 et 5 points de base par transaction.
- Modèle appris : une régression ridge sur les mots des tweets, entraînée sur 2014,
  jugée sur janvier 2015 à mars 2016.

## Écarts au protocole

1. **Tweets : 10 entreprises par jour au lieu de 20.** Le jour médian de StockNet ne
   compte qu'environ 15 actions avec au moins 3 tweets, si bien que le seuil de 20
   écartait la plupart des séances. Décidé en comptant les tweets, avant tout
   croisement avec les rendements.
