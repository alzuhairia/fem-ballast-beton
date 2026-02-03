# Projet FEM 2D - Ballast vs Beton (thermo-mecanique)

## Objectif
Ce projet implemente un solveur FEM 2D (elements Q4) pour comparer un ballast
(modele crushable-cap simplifie) et un beton (elasticite lineaire) sous une
charge verticale et une variation thermique. Il suit le cahier des charges et
met l'accent sur la clarte du code et l'explication academique.

## Structure
- `main.py` : point d'entree (execution d'un cas ballast vs beton)
- `model.py` : maillage et lois de comportement
- `solver.py` : assemblage FEM et resolution
- `utils.py` : fonctions utilitaires (Q4, Gauss, chargement)
- `tests.py` : tests simples
- `README.md` : documentation

## Lancer le code
1. Installer les dependances : `numpy`, `scipy`, `matplotlib`
2. Executer :
   ```bash
   python main.py
   ```

## Sorties
Le script produit dans `results/` :
- `U_concrete.csv` : deplacements nodaux (beton)
- `U_ballast.csv` : deplacements nodaux (ballast)
- `disp_top_comparison.png` : comparaison sur la surface superieure
- `disp_field_concrete.png` : champ de deplacement vertical (beton)
- `disp_field_ballast.png` : champ de deplacement vertical (ballast)
- `von_mises_concrete.png` : champ de contrainte equivalente (beton)
- `von_mises_ballast.png` : champ de contrainte equivalente (ballast)

## Tests
```bash
python tests.py
```

## Hypotheses et limites
- Deformation plane (plane strain)
- Petites deformations, geometrie lineaire
- Elements Q4 bilineaires avec quadrature de Gauss 2x2
- Modele crushable-cap simplifie (retour radial heuristique)
- Materiaux isotropes, sans endommagement ni anisotropie
- Chargement applique comme pression lineaire sur une bande superieure
- Variation thermique uniforme dans tout le domaine (pas de gradient)
- Resolution incrementale avec un petit nombre d'iterations (pas de Newton complet)
- Pas de couplage thermo-hydraulique, pas de consolidation ni fluage

## Lecture des resultats
- La courbe `disp_top_comparison.png` montre le deplacement vertical sur la
  surface superieure : le ballast se deforme plus que le beton, ce qui est
  attendu (rigidite plus faible).
- Les cartes `disp_field_*.png` visualisent la concentration des deformations
  sous la zone chargee et l'effet de l'encastrement en base.
- Les cartes `von_mises_*.png` mettent en evidence la zone de concentration
  des contraintes sous la semelle, ce qui est utile pour l'analyse mecanique.
- La dilatation thermique peut reduire ou amplifier le deplacement vertical.
  Pour isoler l'effet mecanique, on peut fixer `delta_T = 0.0` dans `main.py`.
  Ici, `delta_T` est volontairement modere pour rester dans un regime de petites
  deformations et garder une comparaison lisible.

## Comment lire la figure de contrainte de von Mises
- Les zones les plus colorees correspondent aux contraintes equivalentes les
  plus elevees (unite : MPa).
- La concentration sous la zone chargee indique la region la plus sollicitee,
  ce qui est coherent avec l'appui et la pression appliquee.

## Interpretation numerique (ordre de grandeur)
- Avec les parametres par defaut, les deplacements verticaux sont de l'ordre de
  10^-5 m pour le beton et 10^-4 m pour le ballast, ce qui reste compatible avec
  un regime de petites deformations.
- Le chargement mecanique est le facteur dominant, tandis que le terme thermique
  ajuste le niveau de deformation (dilatation ou contraction selon le signe de
  `delta_T` et de `alpha`).
- Les limites principales du modele restent l'hypothese 2D, la linearite
  geometrique, et la simplification des lois de comportement (ballast linearise
  par defaut).

## Parametres par defaut (main.py)
- Maillage : 32 x 14 elements, domaine 0.8 m x 0.35 m
- Charge lineaire : 300 kN/m sur une bande de 0.25 m
- Beton : E = 30 GPa, nu = 0.2, alpha = 1.0e-5
- Ballast (modele par defaut) : elasticite lineaire E = 0.5 GPa, nu = 0.30,
  alpha = 1.2e-5
- Ballast (crushable-cap, option) : E0 = 300 MPa, nu0 = 0.30, pc0 = 200 kPa,
  X = 200 kPa, H_cap = 2.0e5, m_soft = 4.0, kB = 1.0, alpha = 1.2e-5
- Thermique : delta_T = 5 degC
- Increments de charge : nsteps = 12

## Activer le ballast plastique
Pour utiliser le modele crushable-cap, editer `main.py` et passer
`use_plastic_ballast = True`. Le modele est volontairement simple et peut
produire des deformations plus fortes : il sert surtout a illustrer le
comportement non lineaire.

## Parametres a ajuster
Les constantes physiques (E, nu, alpha, etc.) sont definies dans `main.py`.
Elles peuvent etre modifiees pour explorer d'autres scenarios.

## Remarque sur les dependances
Si SciPy n'est pas installe, le solveur bascule automatiquement sur une
resolution dense (NumPy). Cela reste correct pour ce petit maillage, mais
SciPy est recommande pour des maillages plus grands.
