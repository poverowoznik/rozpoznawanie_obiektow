# Sprawozdanie laboratoryjne

**Przedmiot:** Uczenie głębokie do rozpoznawania obiektów
**Zajęcia nr / temat:** 7 — Gotowe architektury CNN: przegląd i porównanie
**Autor / grupa:** Jakub Powroźnik Gr. lab 5.03
**Data:** 1.12

## 1. Cel ćwiczenia

Celem ćwiczenia było przeprowadzenie własnego benchmarku gotowych architektur CNN z `torchvision.models` (wagi pretrenowane na ImageNet-1K) na samodzielnie zebranym zbiorze zdjęć. Porównano sześć modeli pod względem dokładności (top-1, top-3, top-5), liczby parametrów i czasu inferencji, wskazano front Pareto w układzie top-1 – liczba parametrów oraz przeanalizowano błędy modeli na konkretnych zdjęciach. Na tej podstawie uzasadniono wybór architektury dla dwóch scenariuszy: serwera (maksymalna dokładność) oraz urządzenia edge / wideo (szybkość i mały rozmiar).

## 2. Metoda i implementacja

**Narzędzia:** Python, PyTorch 2.9.1, torchvision, pandas, matplotlib, Pillow. Całość uruchomiono w notatniku Jupyter (`lab07_JP.ipynb`) na CPU.

**Zbiór zdjęć.** 17 zdjęć znalezionych samodzielnie w serwisie Pixabay (spoza zbioru ImageNet), z 10 różnych klas ImageNet-1K. Wszystkie zdjęcia są udostępnione na licencji Pixabay Content License. Klasę referencyjną każdego zdjęcia przypisano **przed** uruchomieniem modeli i nie zmieniano jej po zobaczeniu wyników.

![Zbiór zdjęć](zbior_zdjec.png)

| Plik | Klasa referencyjna | Źródło |
|---|---|---|
| kot_1.jpg | tabby | [Pixabay #10300356](https://pixabay.com/pl/photos/kot-kocię-uroczy-pomarańczowy-kot-10300356/) |
| kot_2.jpg | tabby | [Pixabay #468232](https://pixabay.com/pl/photos/kot-zwierzę-domowe-zwierzę-kot-mora-468232/) |
| kot_3.jpg | tabby | [Pixabay #5767334](https://pixabay.com/pl/photos/kot-szalik-mora-ciepły-portret-5767334/) |
| kot_4.jpg | tabby | [Pixabay #1940487](https://pixabay.com/pl/photos/kot-futro-makrela-portret-kitty-1940487/) |
| kot_5.jpg | tabby | [Pixabay #61079](https://pixabay.com/photos/cat-pet-animal-mackerel-cat-61079/) |
| kot_6.jpg | tabby | [Pixabay #9389500](https://pixabay.com/pl/photos/kot-zwierzę-ssak-koci-domowy-9389500/) |
| kot_7.jpg | Persian cat | [Pixabay #9494429](https://pixabay.com/pl/photos/kotek-brytyjski-długowłosy-9494429/) |
| kot_8.jpg | tabby | [Pixabay #10277383](https://pixabay.com/photos/cat-animal-outdoors-grass-nature-10277383/) |
| laptop.jpg | laptop | [Pixabay #459196](https://pixabay.com/photos/macbook-laptop-google-display-459196/) |
| ford.jpg | racer | [Pixabay #2420637](https://pixabay.com/users/dimitrisvetsikas1969-1857980/), autor: dimitrisvetsikas1969 |
| amg.jpg | racer | [Pixabay #5797678](https://pixabay.com/users/wintermeyer-1130931/), autor: wintermeyer |
| mercedes.jpg | sports car | [Pixabay #3585098](https://pixabay.com/users/autophotography-5777245/), autor: AutoPhotography |
| rower.jpg | mountain bike | [Pixabay #324388](https://pixabay.com/users/hans-2/), autor: Hans |
| pizza.jpg | pizza | [Pixabay #8635314](https://pixabay.com/users/pixellabs-38195676/), autor: PixelLabs |
| burger.jpg | cheeseburger | [Pixabay #10579613](https://pixabay.com/users/u_zo3rgrmzh7-53468438/), autor: u_zo3rgrmzh7 |
| bann.jpg | banana | [Pixabay #8719086](https://pixabay.com/users/leducduy-43393114/), autor: leducduy |
| kawa.jpg | espresso | [Pixabay #756490](https://pixabay.com/users/gadost0-1003319/), autor: gadost0 |

Uwaga: w ImageNet-1K nie ma jednej klasy „kot domowy”. Koty pręgowane przypisano do `tabby`, a puchatego kociaka (opisanego w serwisie jako brytyjski długowłosy) do najbliższej dostępnej klasy `Persian cat`. Klasy `tabby`, `tiger cat` i `Egyptian cat` są do siebie bardzo podobne, co wpływa na wyniki (sekcja 4).

**Modele i wagi** (wersje wag podano jawnie):

| Model | Wagi |
|---|---|
| AlexNet | IMAGENET1K_V1 |
| VGG-16 | IMAGENET1K_V1 |
| ResNet-18 | IMAGENET1K_V1 |
| ResNet-50 | IMAGENET1K_V2 |
| MobileNetV3-small | IMAGENET1K_V1 |
| EfficientNet-B0 | IMAGENET1K_V1 |

**Preprocessing.** Dla każdego modelu użyto `weights.transforms()` właściwych dla jego wag, a wszystkie modele oceniały ten sam zestaw zdjęć.

**Metryki dokładności.** Dla każdego zdjęcia uporządkowano wszystkie 1000 klas malejąco według logitów (`argsort`), a następnie wyznaczono pozycję klasy referencyjnej w rankingu. Top-k to odsetek zdjęć, dla których ta pozycja jest ≤ k. Liczbę parametrów odczytano z `weights.meta["num_params"]`.


**Pomiar czasu.** Mierzono wyłącznie czas przejścia w przód (forward) na CPU, przy rozmiarze paczki 1, na tych samych 17 zdjęciach po wcześniejszym przygotowaniu tensorów. Modele w trybie `eval()` i `torch.inference_mode()`, 3 przebiegi rozgrzewkowe i 10 mierzonych. Wynik to średni czas jednego przebiegu po całym zbiorze podzielony przez liczbę zdjęć (ms/obraz).

## 3. Wyniki

Urządzenie: CPU, batch = 1, zakres pomiaru: sam forward, 17 zdjęć.

| Model | Parametry [mln] | Top-1 [%] | Top-3 [%] | Top-5 [%] | Czas [ms/obraz] |
|---|---|---|---|---|---|
| AlexNet | 61,10 | 70,59 | 88,24 | 88,24 | 7,65 |
| VGG-16 | 138,36 | 58,82 | 100,00 | 100,00 | 54,63 |
| ResNet-18 | 11,69 | 64,71 | 94,12 | 100,00 | 9,25 |
| ResNet-50 | 25,56 | 64,71 | 100,00 | 100,00 | 18,07 |
| MobileNetV3-small | 2,54 | 52,94 | 94,12 | 100,00 | 31,52 |
| EfficientNet-B0 | 5,29 | 58,82 | 94,12 | 100,00 | 89,72 |

Przy 17 zdjęciach jedno trafienie zmienia wynik o ok. 5,9 punktu procentowego. Rozrzut top-1 między modelami (52,9–70,6%) to różnica zaledwie 3 zdjęć (9–12 trafień z 17).

**Wykres top-1 vs liczba parametrów** (oś parametrów w skali log, front Pareto zaznaczony):

![Pareto](pareto.png)

Front Pareto (wyniki z własnych zdjęć): **MobileNetV3-small, EfficientNet-B0, ResNet-18, AlexNet**. VGG-16 i ResNet-50 są zdominowane: ResNet-18 ma taki sam top-1 co ResNet-50 przy mniejszej liczbie parametrów, a VGG-16 ma niższy top-1 niż ResNet-18 przy wielokrotnie większej liczbie parametrów.

**Porównanie z opublikowanymi wynikami (baseline).** Dla porównania dokładność top-1 na ImageNet-1K z metadanych wag:

| Model | Top-1 opublikowane [%] | Top-1 własny zbiór [%] |
|---|---|---|
| AlexNet | 56,5 | 70,6 |
| VGG-16 | 71,6 | 58,8 |
| ResNet-18 | 69,8 | 64,7 |
| ResNet-50 (V2) | 80,9 | 64,7 |
| MobileNetV3-small | 67,7 | 52,9 |
| EfficientNet-B0 | 77,7 | 58,8 |

Kolejność modeli na własnym zbiorze różni się od opublikowanej (np. AlexNet wypada najlepiej), co omówiono w sekcji 4.

**Pozycja poprawnej klasy w rankingu** (1 = trafienie w top-1) dla zdjęć, na których co najmniej jeden model pomylił się w top-1:

| Zdjęcie | Klasa ref. | AlexNet | VGG-16 | ResNet-18 | ResNet-50 | MobileNetV3-s | EfficientNet-B0 |
|---|---|---|---|---|---|---|---|
| kot_2 | tabby | 1 | 2 | 1 | 1 | 2 | 2 |
| kot_4 | tabby | 2 | 2 | 2 | 2 | 2 | 2 |
| kot_5 | tabby | 2 | 2 | 2 | 2 | 2 | 2 |
| kot_8 | tabby | 6 | 3 | 4 | 3 | 4 | 4 |
| kot_1 | tabby | 19 | 3 | 3 | 2 | 3 | 2 |
| kot_6 | tabby | 1 | 3 | 3 | 2 | 3 | 3 |
| laptop | laptop | 2 | 2 | 2 | 2 | 2 | 2 |
| amg | racer | 1 | 1 | 1 | 1 | 2 | 1 |

Pozostałe 9 zdjęć (kot_3, kot_7, ford, mercedes, rower, pizza, burger, bann, kawa) wszystkie modele rozpoznały poprawnie w top-1.

**Dodatkowo: czas dla różnych rozmiarów paczki (CPU), ms/obraz:**

| Model | batch 1 | batch 5 | batch 17 |
|---|---|---|---|
| AlexNet | 8,52 | 5,41 | 4,88 |
| EfficientNet-B0 | 88,26 | 68,21 | 47,35 |
| MobileNetV3-small | 30,95 | 24,99 | 12,65 |
| ResNet-18 | 9,12 | 10,17 | 14,94 |
| ResNet-50 | 17,56 | 17,95 | 86,93 |
| VGG-16 | 54,46 | 50,58 | 71,82 |

Dla AlexNet, EfficientNet-B0 i MobileNetV3-small czas na obraz maleje wraz z rozmiarem paczki. Dla ResNet-18, ResNet-50 i VGG-16 rośnie, a wartość dla ResNet-50 przy batch = 17 (86,9 ms) jest nietypowo wysoka. Pomiar wykonano jednokrotnie (po 5 powtórzeń), więc wynik należy traktować ostrożnie; przyczyny nie ustalono. [Jeśli powtórzysz pomiar, zaktualizuj ten akapit.]

## 4. Analiza i interpretacja

**Ograniczenia zbioru.** Zbiór liczy 17 zdjęć, a różnice w top-1 między modelami wynoszą 1–3 zdjęcia, więc nie są statystycznie wiarygodne. 8 z 17 zdjęć to koty, a 9 z 17 zdjęć wszystkie modele rozpoznały poprawnie w top-1, więc zbiór jest w dużej części łatwy i słabo różnicuje modele. Dlatego kolejność modeli różni się od opublikowanej, a AlexNet (56,5% na ImageNet) uzyskał najwyższy top-1 na własnym zbiorze.

**Niejednoznaczność klas.** Większość błędów top-1 nie wynika z pomyłek wizualnych, lecz z bliskości klas ImageNet:
- **kot_4 i kot_5** (silnie pręgowane koty): wszystkie 6 modeli wskazało na 1. miejscu `tiger cat`, a klasa referencyjna `tabby` była druga. Granica między `tabby` i `tiger cat` jest płynna.
- **laptop**: wszystkie modele wskazały `notebook`, a `laptop` było drugie. ImageNet-1K zawiera obie klasy opisujące w praktyce ten sam przedmiot.
- **kot_2**: modele rozdzieliły się między `tabby` a `Egyptian cat` (VGG-16, MobileNetV3-small i EfficientNet-B0 wybrały `Egyptian cat`).
- **amg**: MobileNetV3-small wybrał `sports car` (ok. 52%) przed `racer` (ok. 48%) — niewielki margines między nakładającymi się klasami.

**Pomyłki widoczne w obrazie.** Najtrudniejszy był **kot_8** (szary kot na trawie w rozmytym tle): ResNet-18 i MobileNetV3-small wskazały `lynx`, a AlexNet umieścił `tabby` dopiero na 6. miejscu. Możliwe przyczyny: dziki, naturalny kontekst (trawa, las) i barwa sierści zbliżona do rysia. Dla **kot_1** (rudy kot z łapą przy pyszczku) AlexNet wskazał `golden retriever`, a poprawną klasę umieścił na 19. miejscu, podczas gdy pozostałe modele miały ją na 2.–3. miejscu. Prawdopodobnie wpłynęły rudy kolor sierści, niecodzienna poza i niewielki obiekt na rozmytym tle (to hipoteza, niezweryfikowana osobnymi eksperymentami). Na tych zdjęciach AlexNet, najstarszy i najsłabszy model w zestawie, wypada wyraźnie gorzej niż nowsze architektury (pozycje 6 i 19).

**Pewność predykcji.** ResNet-50 (wagi V2) ma wyraźnie niższe prawdopodobieństwa softmax (ok. 19–28% na zdjęciach z błędem) niż pozostałe modele, mimo że trafia w top-3 w 100% przypadków. Podobny efekt zaobserwowano na zajęciach (44% dla samojeda). Wynika to prawdopodobnie ze sposobu trenowania tych wag i nie oznacza słabszej dokładności.

**Czas a liczba parametrów.** Liczba parametrów nie przekłada się wprost na czas: EfficientNet-B0 ma ok. 5,3 mln parametrów, a jest najwolniejszy (89,7 ms), znacznie wolniejszy niż ResNet-50 (25,6 mln, 18,1 ms). Na tym CPU ResNet-18 (9,25 ms) jest też szybszy niż MobileNetV3-small (31,5 ms), mimo ok. 4,6 razy większej liczby parametrów.

## 5. Wnioski

**Serwer (maksymalna dokładność).** Rekomenduję **ResNet-50 (IMAGENET1K_V2)**: ma najwyższe opublikowane top-1 w zestawie (80,9%) i 100% trafień w top-3 i top-5 na własnym zbiorze, a czas 18 ms/obraz na CPU jest akceptowalny. Na własnym zbiorze nie leży on na froncie Pareto top-1 (jest zdominowany przez ResNet-18), więc wybór opieram na dokładności opublikowanej oraz top-3/top-5, a nie na top-1 z 17 zdjęć.

**Urządzenie edge / wideo (szybkość i mały rozmiar).** Rekomenduję **ResNet-18**: leży na froncie Pareto, ma 11,7 mln parametrów i 9,25 ms/obraz. Przy kamerze 30 FPS odstęp między klatkami wynosi ok. 33,3 ms; po odliczeniu co najmniej 15 ms na pozostałe etapy potoku zostaje ok. 18,3 ms na forward, co spełniają ResNet-18 i AlexNet (ResNet-50 na granicy, 18,07 ms), natomiast MobileNetV3-small (31,5 ms) i EfficientNet-B0 (89,7 ms) nie. Jeśli kluczowy jest sam rozmiar modelu (2,5 mln parametrów), pozostaje MobileNetV3-small, ale na tym CPU nie daje przewagi czasowej. Wybór dla konkretnego urządzenia należy potwierdzić pomiarem na jego sprzęcie.

**Ograniczenia i kierunki poprawy:**
- Zbiór jest mały i w dużej części łatwy; kolejne kroki to większy, bardziej zróżnicowany zbiór (m.in. trudniejsze kadry, zasłonięte obiekty, podobne klasy).
- Klasy referencyjne dla kotów i laptopa są niejednoznaczne; można je łączyć w grupy (np. `tabby` + `tiger cat`) lub oceniać w top-3.
- Pomiar czasu powtórzyć na GPU oraz więcej razy dla różnych rozmiarów paczki, aby sprawdzić powtarzalność nietypowych wyników.
- Pełniejsza ocena wymagałaby także pomiaru na docelowym urządzeniu oraz pomiaru całego potoku (odczyt, preprocessing, forward).

