# Sprawozdanie laboratoryjne

**Przedmiot:** Uczenie głębokie do rozpoznawania obiektów  
**Zajęcia nr / temat:** 8 — ResNet: blok rezydualny i głębokie sieci  
**Autor / grupa:** Jakub Powroźnik, Gr lab 5.03  
**Data:** 10.12.2026

## 1. Cel ćwiczenia

Celem ćwiczenia było zbadanie wpływu głębokości sieci oraz połączeń rezydualnych na przebieg treningu i trafność klasyfikacji obrazów. Porównano cztery modele na zbiorze FashionMNIST: płytszą i głębszą sieć plain, bez połączeń skrótowych, oraz odpowiadające im warianty rezydualne.

Dodatkowo zestawiono wszystkie cztery architektury z modelem ResNet-18 pod względem liczby parametrów, liczby bloków i docelowego rozmiaru wejścia.

## 2. Metoda i implementacja

### Narzędzia i zbiór danych

Wykorzystano Python oraz biblioteki PyTorch, torchvision i matplotlib. Eksperyment wykonano w Google Colab. Pełny kod znajduje się w notatniku `lab08_jp.ipynb`.

Zbiór FashionMNIST zawiera 60 000 obrazów treningowych i 10 000 testowych, należących do 10 klas odzieży. Obrazy mają rozmiar 28 × 28 pikseli i jeden kanał. Przygotowanie danych obejmowało konwersję do tensora oraz normalizację ze średnią 0,2860 i odchyleniem standardowym 0,3530. Nie stosowano augmentacji.

Wszystkie modele korzystały z tego samego podziału danych. Zbiór testowy służył do końcowej oceny każdego wariantu po sześciu epokach.

### Budowa bloku BasicBlock

Gałąź główna bloku składała się z następujących operacji:

**Splot 3 × 3 → BatchNorm → ReLU → splot 3 × 3 → BatchNorm.**

W wariancie rezydualnym do wyniku gałęzi głównej dodawano sygnał ze skrótu, a następnie stosowano ReLU. Przy zgodnych wymiarach skrót przekazywał wejście bez zmian. Przy zmianie liczby kanałów lub rozdzielczości wykorzystywano projekcję: splot 1 × 1 z odpowiednim krokiem oraz BatchNorm.

Dla skrótu tożsamościowego wynik w punkcie sumowania opisuje zależność:

**H(x) = F(x) + x**

Gałąź główna uczy się zatem korekty F(x) względem wejścia. Skrót zapewnia dodatkową drogę przepływu gradientu, co może ułatwiać optymalizację głębokiej sieci.

W wariancie plain pomijano dodawanie skrótu. Końcowe ReLU działało bezpośrednio na wyniku gałęzi głównej.

### Architektura modeli

Przyjęto dwa układy bloków: **(2, 2, 2)** oraz **(4, 4, 4)**. Dla każdej głębokości przygotowano wariant plain i rezydualny. Liczba kanałów w trzech etapach wynosiła kolejno 16, 32 i 64.

| Część sieci | Konfiguracja | Kształt wyjścia na obraz |
|---|---|---|
| Wejście | Obraz w skali szarości | 1 × 28 × 28 |
| Stem | Splot 3 × 3, BatchNorm, ReLU | 16 × 28 × 28 |
| Etap 1 | 2 lub 4 bloki, 16 kanałów | 16 × 28 × 28 |
| Etap 2 | 2 lub 4 bloki, pierwszy z krokiem 2 | 32 × 14 × 14 |
| Etap 3 | 2 lub 4 bloki, pierwszy z krokiem 2 | 64 × 7 × 7 |
| Głowica | GAP → Flatten → Linear(64, 10) | 10 logitów |

W obrębie jednej głębokości oba warianty miały identyczną budowę gałęzi głównych. Różniły się obecnością połączeń skrótowych i dodatkowych projekcji w modelu rezydualnym.

### Konfiguracja treningu

| Ustawienie | Wartość |
|---|---|
| Optymalizator | Adam |
| Współczynnik uczenia | 0,001 |
| Funkcja straty | CrossEntropyLoss |
| Liczba epok | 6 |
| Rozmiar paczki treningowej | 128 |
| Rozmiar paczki testowej | 256 |
| Ziarno losowe | 0, ustawiane przed treningiem każdego modelu |
| Augmentacja | Brak |

W każdej epoce zapisywano średnią stratę treningową, ważoną liczbą przykładów w paczkach. Po zakończeniu treningu obliczano accuracy na całym zbiorze testowym. Nie wybierano najlepszej epoki na podstawie wyników testowych.

## 3. Wyniki

### Trafność klasyfikacji i końcowa strata

| Model | Układ bloków | Accuracy testowe po 6. epoce | Strata treningowa po 6. epoce |
|---|---|---|---|
| Plain — płytszy | (2, 2, 2) | **92,00%** | 0,1818 |
| Rezydualny — płytszy | (2, 2, 2) | 91,72% | 0,1844 |
| Plain — głębszy | (4, 4, 4) | 91,61% | 0,2150 |
| Rezydualny — głębszy | (4, 4, 4) | 91,63% | **0,1708** |

Najwyższą trafność testową uzyskała płytsza sieć plain. Najniższą stratę treningową osiągnęła głębsza sieć rezydualna.

### Krzywe straty treningowej

![Krzywe straty treningowej](krzywe_straty_lab08.png)

We wszystkich modelach strata malała w kolejnych epokach. Głębszy model plain miał najwyższą stratę przez cały trening, natomiast głębszy model rezydualny — najniższą. Krzywe obu płytszych modeli przebiegały blisko siebie.

### Porównanie architektur z ResNet-18

| Model | Układ bloków | Liczba bloków | Liczba parametrów | Docelowe wejście: C × H × W |
|---|---|---|---|---|
| Plain — płytszy | (2, 2, 2) | 6 | 172 218 | 1 × 28 × 28 |
| Rezydualny — płytszy | (2, 2, 2) | 6 | 174 970 | 1 × 28 × 28 |
| Plain — głębszy | (4, 4, 4) | 12 | 366 650 | 1 × 28 × 28 |
| Rezydualny — głębszy | (4, 4, 4) | 12 | 369 402 | 1 × 28 × 28 |
| torchvision ResNet-18 | (2, 2, 2, 2) | 8 | 11 689 512 | 3 × 224 × 224 |

ResNet-18 uwzględniono z domyślną głowicą dla 1000 klas. Porównanie dotyczyło architektury i nie obejmowało jego treningu na FashionMNIST.

## 4. Analiza i interpretacja

### Wpływ głębokości w sieciach plain

Zwiększenie liczby bloków z 6 do 12 pogorszyło dopasowanie sieci plain w przyjętym czasie treningu. Końcowa strata wzrosła z 0,1818 do 0,2150, czyli o około 0,0332. Głębszy wariant miał wyższą stratę przez wszystkie sześć epok.

Taki przebieg jest zgodny z problemem degradacji: zwiększenie głębokości utrudniło optymalizację, mimo większej liczby parametrów. Trafność testowa również spadła, z 92,00% do 91,61%, czyli o 0,39 punktu procentowego. Wniosek dotyczy zastosowanego protokołu; sześć epok nie pozwala stwierdzić, jak modele zachowywałyby się po dłuższym treningu.

### Wpływ głębokości w sieciach rezydualnych

W rodzinie rezydualnej zwiększenie głębokości obniżyło stratę treningową z 0,1844 do 0,1708. Głębszy model uzyskiwał niższą stratę przez cały trening, co wskazuje na skuteczniejsze dopasowanie danych treningowych.

Poprawa nie przełożyła się jednak na wyższe accuracy testowe. Trafność zmalała z 91,72% do 91,63%, czyli o 0,09 punktu procentowego. Niższa wartość funkcji straty na treningu nie gwarantuje zatem lepszego rozpoznawania nowych obrazów.

### Wpływ połączeń rezydualnych przy tej samej głębokości

W płytszej architekturze połączenia rezydualne nie zapewniły przewagi. Wariant rezydualny zakończył trening ze stratą 0,1844 wobec 0,1818 dla plain, a jego accuracy było niższe o 0,28 punktu procentowego.

Przy większej głębokości skróty wyraźnie poprawiły dopasowanie danych treningowych. Strata modelu rezydualnego wyniosła 0,1708 wobec 0,2150 dla plain, czyli była niższa o około 0,0442. Różnica accuracy wyniosła jednak tylko 0,02 punktu procentowego na korzyść wariantu rezydualnego. Wyniki wskazują więc przede wszystkim na korzyść w optymalizacji, bez wyraźnej poprawy trafności testowej.

### Liczba parametrów i porównanie z ResNet-18

Modele rezydualne miały o 2752 parametry więcej niż odpowiadające im modele plain. Różnica pochodziła z dwóch projekcji skrótu:

- Przejście 16 → 32 kanały: 16 · 32 wag splotu oraz 64 parametry BatchNorm, razem 576.
- Przejście 32 → 64 kanały: 32 · 64 wag splotu oraz 128 parametrów BatchNorm, razem 2176.

Skróty tożsamościowe nie dodawały uczonych parametrów.

Głębsza ResNetSmall miała więcej bloków niż ResNet-18, ale znacznie mniej parametrów. Wynikało to z węższych etapów, prostszej części wejściowej i mniejszej głowicy klasyfikującej. Sama liczba bloków nie określa więc wielkości modelu.

### Ograniczenia eksperymentu

Każdy model trenowano tylko raz, dlatego nie oszacowano zmienności wyników. Niewielkie różnice accuracy wymagają potwierdzenia w powtórzeniach. Ponadto sześć epok mogło nie wystarczyć do ustabilizowania treningu wszystkich architektur.

Porównanie plain i residual obejmowało niewielką różnicę liczby parametrów wynikającą z projekcji. Nie analizowano również poszczególnych klas ani błędnych predykcji, więc nie można określić, które rodzaje odzieży sprawiały modelom największą trudność.

## 5. Wnioski

1. Zwiększenie głębokości sieci plain pogorszyło dopasowanie w zastosowanym protokole. Głębszy model miał wyższą stratę treningową przez cały eksperyment, co jest zgodne z problemem degradacji.
2. Połączenia rezydualne ułatwiły trening głębszej architektury. Uzyskała ona najniższą końcową stratę, równą 0,1708.
3. Najwyższe accuracy testowe, wynoszące 92,00%, osiągnęła płytsza sieć plain. Większa głębokość i zastosowanie skrótów nie zagwarantowały lepszej klasyfikacji danych testowych.
4. W głębszych modelach dodanie skrótów wyraźnie zmniejszyło stratę treningową, ale poprawiło accuracy jedynie o 0,02 punktu procentowego. Korzyść dotyczyła głównie optymalizacji.
5. Małe sieci miały znacznie mniej parametrów niż ResNet-18, mimo że głębsze warianty zawierały więcej bloków. Rozmiar modelu zależy również od szerokości warstw i budowy głowicy.
6. Dalsze badania powinny objąć kilka ziaren losowych, dłuższy trening i osobny zbiór walidacyjny do doboru hiperparametrów. Można również porównać normy gradientów w pierwszych warstwach, aby dokładniej zbadać wpływ skrótów na optymalizację.
