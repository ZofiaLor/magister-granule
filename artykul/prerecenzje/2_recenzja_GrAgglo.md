# Recenzja: *GrAgglo: Granular Hierarchical Agglomerative Clustering Algorithm*

**Rekomendacja:** major revision

Pomysł jest czytelny, a kod jest dostępny publicznie, co jest dużym plusem. Główne zastrzeżenia dotyczą tego, że wnioski idą dalej niż dane, oraz braku kilku kluczowych definicji i porównań.

---

## 1. Uwagi zasadnicze

### 1.1. Za mocne twierdzenia w abstrakcie i podsumowaniu

- Abstrakt twierdzi, że algorytm daje *te same* klastry co wersja crisp.
- Podsumowanie twierdzi, że redukuje dane *bez utraty informacji*.

Żadne z tych twierdzeń nie jest prawdziwe. Granulacja z definicji traci informację, a tabele 4–9 pokazują wyraźne różnice (np. ‘corners’ 1.00 vs 0.93, ‘spheres’ precision 0.51 vs 0.45). Trzeba to przeformułować na „porównywalne” lub „statystycznie nieodróżnialne”, z zastrzeżeniem z punktu 1.2.

### 1.2. Brak istotności to nie dowód równoważności

Testy Friedmana i Wilcoxona są liczone na n = 6 zbiorach. Przy n = 6 najmniejsze możliwe dwustronne p w teście Wilcoxona wynosi 0.031, więc test ma znikomą moc. Wniosek, że GrAgglo daje wyniki „statistically indistinguishable”, jest metodologicznie słaby.

Propozycje:

- test równoważności (TOST) z ustalonym marginesem albo przynajmniej wielkości efektu z przedziałami ufności,
- więcej zbiorów danych (np. benchmarki z UCI lub zbiory Fräntiego).

### 1.3. Metryki jakości

- Accuracy, precision i recall wymagają dopasowania etykiet klastrów do klas, bo etykiety klastrów są arbitralne. Brakuje opisu, jak to jest robione (np. algorytmem węgierskim).
- Standardem w literaturze są **ARI** i **NMI**; warto je dodać.
- AGGCLUS jest deterministyczny, a w tabelach ma niezerowe odchylenia (np. ‘lagoon’ 0.9125 ± 0.0834). Trzeba jasno napisać, po czym uśredniane są wyniki: po rozmiarach zbiorów, po ξ, po typach relacji?
- Jeśli wyniki GrAgglo są uśrednione po wszystkich ξ, włącznie z 0.9–0.95, których autorzy sami odradzają, obraz jest zaniżony. Lepiej raportować konfigurację najlepszą lub rekomendowaną.

### 1.4. Complete-linkage porównuje dwie porażki

Na ‘circles’, ‘corners’ i ‘lagoon’ oba warianty mają accuracy około 0.45–0.56. Równoważność dwóch słabych wyników niewiele mówi. Warto dodać **average-linkage** i **metodę Warda**, które są w praktyce częściej używane.

### 1.5. Brakujące definicje w algorytmie

Bez nich algorytmu nie da się odtworzyć z samego tekstu:

- **FUZZYDISTANCE** nie jest zdefiniowany. Jak z D atrybutów, każdy z własnym p<sub>cd</sub>, powstaje jedna rozmyta odległość? Jaka jest wynikowa rozmytość (max po atrybutach)?
- **FINDINDICESOFTHECLOSESTGRANULES** nie jest opisany. Jak dokładnie działa progowanie ξ? Co się dzieje, gdy kilka par jest nieodróżnialnych (remisy)? To serce metody.
- **FUZZYAGGREGATION**: jak zdefiniowane są rozmyte min/max i jaka jest rozmytość wyniku?
- Parametr `r` w `CLUSTERSTOGRANULES(V, U, r)` nie jest zdefiniowany, a ta sama litera oznacza potem nowy wiersz macierzy.
- Parametru `p` w linii 10 nie ma w liście wejść.
- Opis ξ („threshold for the fuzzy minimum operation”) nie zgadza się z jego głównym użyciem (wyszukiwanie najbliższej pary).

### 1.6. Brak ablacji: czy rozmytość coś daje?

Jaki jest wynik zwykłego algorytmu aglomeracyjnego uruchomionego na samych centrach V z FCM (albo k-means)? Jeśli wyniki są podobne, wkład liczb ekstensjonalnych jest niewykazany. Jeśli gorsze, jest to mocny argument za metodą. Bez tej ablacji wkład pracy jest dyskusyjny.

### 1.7. Brakujący przegląd literatury i punkty odniesienia

Schemat „najpierw skompresuj dane, potem klastruj hierarchicznie” jest dobrze znany. Należy co najmniej omówić, a najlepiej porównać:

- BIRCH (Zhang i in., 1996), dostępny także w scikit-learn,
- CURE,
- data bubbles (Breunig i in., 2001),
- dwuetapowe k-means + agglomerative,
- fastcluster oraz single-linkage przez MST,
- granular clustering w ujęciu Pedrycza.

Bez tego nowość metody jest niejasna.

### 1.8. Uczciwość porównania czasów

Tabela 1 porównuje GrAgglo z naiwną implementacją O(n³), co zawyża przyspieszenie. Uczciwym punktem odniesienia jest scikit-learn (tabela 2), a tam GrAgglo wygrywa dopiero od około 20 000 punktów, a przy 200 granulach dopiero od 40 000. To trzeba wyraźnie powiedzieć w abstrakcie i podsumowaniu.

Brakuje ponadto:

- opisu sprzętu (CPU, RAM),
- liczby powtórzeń pomiarów czasu,
- informacji o rozgrzewce. Odchylenie 35.47 ms przy średniej 27.79 ms dla scikit-learn wygląda na efekt pierwszego uruchomienia.

### 1.9. Zbiory rzeczywiste

- Odległość euklidesowa na (lat, lon) jest geograficznie niepoprawna; standardem jest odległość haversine. Trzeba to co najmniej uzasadnić.
- Na rys. 8 i 19 dla ‘gowalla’ oś sięga około 400. Szerokość geograficzna nie przekracza 90°, więc w danych są błędne rekordy, które należy oczyścić lub skomentować.
- Klasyczny algorytm aglomeracyjny na próbce 500 000 punktów wymaga macierzy odległości rzędu 10¹¹ elementów, czyli terabajtów pamięci. Jak to zostało policzone? Trzeba podać implementację i parametry.
- Ocena jest wyłącznie wizualna. Warto dodać miary wewnętrzne (silhouette na próbce, Davies–Bouldin) albo porównanie z podziałem na kontynenty.

---

## 2. Niespójności do poprawienia

- Sekcja 4.2 wspomina konfigurację „500 samples and 200 granules”, której nie ma w tabeli 1. Tabela zaczyna się od 1000, a wszystkie jej komórki są oznaczone ↓.
- Sekcja 4.1 wymienia rozmiary 1000–50 000, a tabela 1 zawiera 1500, 2500, 3500 i 4500.
- Zdanie „All experiments confirm the linear time complexity” nie pasuje do tabeli 3: przy 200 granulach i 4–5 mln punktów czas rośnie skokowo. Późniejsze wyjaśnienie (pamięć) trzeba pogodzić z wcześniejszym twierdzeniem.
- W sekcji 2.1 FCM ma złożoność O(n), a w sekcji 3 O(XGDI). Porównywanie FCM (który nie jest algorytmem hierarchicznym) z SLINK jest też nie na miejscu.
- Twierdzenie, że SLINK „cannot handle a case when more pairs of clusters have the same minimal distance”, jest wątpliwe, bo wynik single-linkage jest jednoznaczny także przy remisach. Warto sprawdzić źródło.
- ⋆-relacja podobieństwa to relacja zwrotna, symetryczna i ⋆-przechodnia. Obecne sformułowanie („defined as a left continuous t-norm that is reflexive…”) myli relację z t-normą.
- We wzorze (11) brakuje indeksu S.
- We wzorach (18)–(22) sumy idą od i = 0 do C, czyli obejmują C+1 klastrów.
- Notacja u<sub>ci</sub> we wzorze (17) i u<sub>ij</sub> w Alg. 2 jest niespójna.
- Nagłówek kolumny w tabeli 2 i w jej podpisie to „AGGCLUS”, a powinno być „scikit-learn” (analogicznie do zmiany na rys. 10).

---

 
---

## 4. Priorytety przed wysłaniem

1. Doprecyzować algorytm (punkt 1.5).
2. Dodać ablację na samych centrach (1.6) i porównanie z BIRCH (1.7).
3. Przejść na ARI i NMI (1.3).
4. Złagodzić twierdzenia w abstrakcie i podsumowaniu (1.1, 1.8).
