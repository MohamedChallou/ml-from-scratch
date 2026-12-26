# Machine Learning von Grund auf

[English version](README.md)

[![Tests](https://github.com/MohamedChallou/ml-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/MohamedChallou/ml-from-scratch/actions/workflows/tests.yml)

Random Forest, Support Vector Machine, logistische Regression mit Kernel und neuronale Netze, nur
mit NumPy umgesetzt. Die Tests vergleichen den Code mit scikit-learn und numerischen Gradienten, und
vier Experimente zeigen, warum die Verfahren funktionieren.

**Ergebnisse:** Der Random Forest erreicht auf handgeschriebenen Ziffern 96,97 % und liegt damit
gleichauf mit scikit-learn (96,89 %). Auf Radardaten verbessert ein RBF-Kernel die logistische
Regression von 87,3 % auf 95,2 %.

![Random Forest: Genauigkeit nach Baumzahl und nach Merkmalen pro Split](results/random_forest.png)

## Was umgesetzt ist

| Modul | Inhalt | Geprüft gegen |
|---|---|---|
| [`forest.py`](src/ml_from_scratch/forest.py) | Entscheidungsbaum mit Informationsgewinn, Bagging, Random Forest | Vorhersagen des Baums von scikit-learn |
| [`linear_svm.py`](src/ml_from_scratch/linear_svm.py) | lineare SVM, trainiert mit Pegasos | Zielfunktion von scikit-learns `SVC` |
| [`kernel_logistic.py`](src/ml_from_scratch/kernel_logistic.py) | linearer, polynomieller und RBF-Kernel; logistische Regression mit Kernel | Kernel und `LogisticRegression` von scikit-learn |
| [`network.py`](src/ml_from_scratch/network.py) | Netz beliebiger Tiefe, Backpropagation, Dropout, L1/L2, Early Stopping | numerische Gradienten |
| [`optimizers.py`](src/ml_from_scratch/optimizers.py) | SGD, Momentum, AdaGrad, Adam | aus den Formeln berechnete Werte |
| [`initializers.py`](src/ml_from_scratch/initializers.py) | He, orthogonal, LSUV | erwartete Varianz und Orthogonalität |

scikit-learn liefert nur Datensätze und Vergleichswerte.

## Experimente

Alle Werte sind Mittelwerte über mehrere zufällige Aufteilungen oder Seeds. Die vollständigen Zahlen
liegen in [`results/`](results).

### 1. Warum schlägt ein Random Forest einen einzelnen Baum?

Handgeschriebene Ziffern (1.797 Bilder, 64 Merkmale), zehn zufällige 50/50-Aufteilungen, 100 Bäume
pro Wald:

| Modell | Testgenauigkeit in % | Ein Baum allein | Zwei Bäume stimmen überein |
|---|---:|---:|---:|
| Einzelner voller Baum | 83,73 ± 1,71 | | |
| Bagging (alle 64 Merkmale pro Split) | 95,06 ± 0,70 | 80,37 | 72,01 |
| **Random Forest (8 Merkmale pro Split)** | **96,97 ± 0,53** | 74,11 | 61,23 |
| Random Forest von scikit-learn | 96,89 ± 0,48 | | |

Die einzelnen Bäume des Random Forest sind *schlechter* als die des Baggings, stimmen aber seltener
überein. Ihre Fehler gleichen sich in der Abstimmung besser aus, und der Wald gewinnt in allen zehn
Aufteilungen. Das hat eine Grenze: Mit nur einem zufälligen Merkmal pro Split werden die Bäume zu
schwach (88,80 %).

**Meine Auswertung aus der Übung** (aus dem Englischen übersetzt):

> - Der Random Forest ist trotzdem genauer, weil die einzelnen Bäume durch die zufällige
>   Merkmalsauswahl bei jedem Split weniger miteinander korreliert sind.
> - Bäume beim Bagging stimmen häufiger überein als Bäume im Random Forest, ihre Vorhersagen sind also
>   stärker korreliert. Diese Korrelation begrenzt, wie weit die Mehrheitsabstimmung die Varianz
>   senken kann. Deshalb generalisiert Bagging schlechter.
> - Korrelation hält die Varianz des Ensembles hoch: Die Bäume lernen dieselben Muster in den Daten
>   und machen ähnliche Fehler, die sich in der Abstimmung nicht aufheben.

### 2. Lohnen sich Kernel bei wenigen Daten?

Radardaten der Ionosphäre (351 Messungen, 33 Merkmale), 20 zufällige 80/20-Aufteilungen. Alle
Hyperparameter werden per 5-facher Kreuzvalidierung innerhalb des Trainingsteils gewählt.

![Testgenauigkeit von drei Modellen auf 20 Aufteilungen](results/ionosphere.png)

Der RBF-Kernel schlägt die einfache logistische Regression in allen 20 Aufteilungen, die Klassen
sind also nicht linear trennbar. Jeder Testsatz hat nur 70 Punkte, und eine einzelne Aufteilung kann
täuschen: Das Kernel-Modell schwankt zwischen 90,0 % und 98,6 %.

**Meine Auswertung aus der Übung** (aus dem Englischen übersetzt):

> Die Ionosphären-Daten haben eine nichtlineare Struktur, die der RBF-Kernel nutzen kann.
>
> **Bandbreite des RBF-Kernels** ($\gamma = 1/(2\sigma^2)$): Die Bandbreite $\sigma$ legt fest, bis zu
> welchem Abstand Punkte als ähnlich gelten.
> - Ein großes $\sigma$ bedeutet ein kleines $\gamma$: Auch entfernte Punkte gelten als ähnlich, ihre
>   Einflussbereiche überlappen, und die Entscheidungsgrenze wird glatt. Das birgt die Gefahr von
>   Underfitting.
> - Ein kleines $\sigma$ bedeutet ein großes $\gamma$: Nur nahe Punkte gelten als ähnlich, ihre
>   Einflussbereiche wirken nur lokal, und die Entscheidungsgrenze wird zackig. Das birgt die Gefahr
>   von Overfitting.
>
> **Warum zählt jeder Trainingspunkt?** Im Minimum ist der Gradient 0, also gilt
> $K(p - y + \lambda\alpha) = 0$. Multipliziert man beide Seiten mit $K^{-1}$, folgt
> $\alpha_i = (y_i - p_i)/\lambda$. $\alpha_i = 0$ ist nur möglich, wenn genau $p_i = y_i$ gilt, aber die
> Sigmoid-Funktion erreicht nie genau 0 oder 1. In der SVM tragen nur Punkte mit $m_i \le 1$ bei, also
> falsch klassifizierte Punkte und richtig klassifizierte innerhalb oder auf dem Rand der Margin.
>
> **Margin der SVM:** Mit größerem $\lambda$ wachsen die Breite der Margin und die Zahl der Support
> Vectors. Das macht das Modell robust gegen Ausreißer, kann aber zu Underfitting führen. Ein
> kleineres $\lambda$ macht Verletzungen der Margin teuer, was zu Overfitting führen kann.
>
> **Was die Modelle liefern:**
> - Die lineare SVM trifft nur Klassenentscheidungen, ohne Wahrscheinlichkeiten. Die Vorhersage ist
>   mit $O(D)$ günstig.
> - Die logistische Regression liefert auch Wahrscheinlichkeiten, mit Vorhersage in $O(D)$.
> - Die logistische Regression mit Kernel liefert ebenfalls Wahrscheinlichkeiten, die Vorhersage
>   liegt aber in $O(ND)$, und sie braucht einen Parameter pro Trainingspunkt.
>
> **Große Datensätze:** Für $N = 10^6$ hätte die Gram-Matrix insgesamt $N^2 = 10^{12}$ Einträge, was etwa
> 8 TB Speicher kosten würde. Jeder Schritt des Gradientenabstiegs braucht $N^2 = 10^{12}$
> Operationen. Das Training würde also zu viel Speicher und zu viel Zeit brauchen.

### 3. Wie wirken Optimierer und Initialisierung zusammen?

Ein schmales Netz mit drei verdeckten Schichten lernt zwei ineinander gedrehte Spiralen. Jede
Kombination bekommt ihre eigene Lernrate, die auf getrennten Seeds gewählt wird.

![Validierungsverlust nach Optimierer und Initialisierung](results/training.png)

- **Einfaches SGD hängt von der Initialisierung ab:** Mit LSUV oder He erreicht es etwa 99 %
  Genauigkeit. Mit kleinen Zufallsgewichten sind es im Mittel 93,2 %, und der schlechteste von 20
  Läufen bleibt bei 50 %, also beim Raten.
- **Adam kaum:** Alle vier Initialisierungen enden zwischen 99,6 % und 99,8 %.

### 4. Welche Regularisierung hilft gegen Overfitting?

Ein Netz mit zwei verdeckten Schichten zu je 64 Neuronen wird auf nur 100 verrauschten Punkten
trainiert (20 Seeds, je 2.000 Testpunkte):

| Verfahren | Trainingsgenauigkeit in % | Testgenauigkeit in % | Testverlust |
|---|---:|---:|---:|
| Keines | 95,5 | 84,7 ± 1,8 | 1,00 |
| Dropout | 89,2 | 85,3 ± 2,0 | 0,46 |
| Early Stopping | 87,9 | 85,0 ± 1,4 | 0,37 |
| L1 | 91,2 | 86,6 ± 0,9 | 0,36 |
| **L2** | 91,3 | **87,1 ± 1,0** | **0,32** |

Die Genauigkeit ändert sich wenig, aber der mittlere Verlust sinkt mit jedem Verfahren um mehr als
die Hälfte, und er sinkt in jedem Lauf: Ohne Regularisierung ist sich das Netz bei seinen Fehlern viel
zu sicher.

![Entscheidungsgrenzen für einen Seed](results/regularization.png)

## Selbst ausführen

Benötigt Python 3.12 oder neuer.

```bash
git clone https://github.com/MohamedChallou/ml-from-scratch.git
cd ml-from-scratch
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e ".[dev,experiments]"

pytest

python experiments/random_forest.py    # etwa 2 Minuten auf 4 Kernen
python experiments/ionosphere.py       # etwa 1 Minute, lädt 75 KB herunter
python experiments/training.py         # etwa 1 Minute
python experiments/regularization.py   # etwa 1 Minute
```

```python
from ml_from_scratch.forest import RandomForest

forest = RandomForest(n_trees=100, seed=0).fit(X_train, y_train)
predictions = forest.predict(X_test)
```

## Von den Übungen zu diesem Repository

Dieses Repository baut auf Übungen der Kurse *Machine Learning* und *Deep Learning* in meinem
Masterstudium an der Heinrich-Heine-Universität Düsseldorf auf (Wintersemester 2026/27). Momentum
und AdaGrad stammen nicht aus eigenen Lösungen, Claude hat sie für dieses Repository geschrieben. Die Kurs-Notebooks enthielten auch vorgegebenen Code, zum Beispiel den Vorwärts- und
Rückwärtsdurchlauf des Netzes. Weder die Notebooks noch die Aufgabentexte sind hier enthalten; der
Code wurde als Paket neu geschrieben. Das hat sich dabei geändert:

| | Übungen | Dieses Repository |
|---|---|---|
| Random Forest | eine Aufteilung: 96,9 %, scikit-learn 97,6 % | zehn Aufteilungen: 96,97 % gegen 96,89 % |
| Logistische Regression mit Kernel | eine Aufteilung: 97,1 % gegen 91,4 % beim linearen Modell | 20 Aufteilungen: 95,2 % gegen 87,3 % |
| He-Initialisierung | falsche Eingangsgröße ab der zweiten Schicht, Gewichte zu groß | Eingangsgröße jeder Schicht, durch Test abgesichert |
| Dropout, L1 und L2 | unfertig, Training brach mit einem Fehler ab | funktionsfähig und mit numerischen Gradienten geprüft |
| Netz | fest auf vier Schichten | beliebige Tiefe |

## Grenzen

- Der Code soll gut lesbar sein und ist nicht auf Tempo ausgelegt. scikit-learn ist deutlich
  schneller.
- Die logistische Regression mit Kernel speichert eine N × N-Matrix und eignet sich deshalb nur für
  kleine Datensätze.
- Spiralen und Halbmonde sind synthetisch. Die Ergebnisse 3 und 4 lassen sich nicht automatisch auf
  echte Daten übertragen.
- In Experiment 4 liegt die beste Dropout-Rate (0,7) am Rand der getesteten Werte.

## Einsatz von KI

Abgesehen von Momentum und AdaGrad stammen die ursprünglichen Übungslösungen von mir, ebenso die mit „Meine Auswertung aus der Übung“
gekennzeichneten Abschnitte (gekürzt) und viele der erklärenden Kommentare im Code (übersetzt und
angepasst). Die Überarbeitung entstand mit Claude
(Anthropic): Claude hat den Code als dieses Paket neu geschrieben, die oben genannten Fehler
behoben, die Tests geschrieben, die Experimente ausgeführt und den Rest dieses README entworfen.

## Daten und Quellen

- Ziffern und Halbmonde: [scikit-learn](https://scikit-learn.org/stable/datasets.html)
- Sigillito, V., Wing, S., Hutton, L., & Baker, K. (1989).
  [Ionosphere](https://doi.org/10.24432/C5W01B). UCI Machine Learning Repository, CC BY 4.0. Das
  Skript lädt die Daten herunter, sie sind hier nicht enthalten.
- Breiman (2001), *Random Forests*; Shalev-Shwartz et al. (2007), *Pegasos*; He et al. (2015),
  *Delving Deep into Rectifiers*; Mishkin und Matas (2015),
  [*All you need is a good init*](https://arxiv.org/abs/1511.06422); Kingma und Ba (2014), *Adam*
