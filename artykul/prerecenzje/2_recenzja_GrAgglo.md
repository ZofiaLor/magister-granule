# Recenzja: *GrAgglo: Granular Hierarchical Agglomerative Clustering Algorithm*

**Rekomendacja:** major revision

Pomysł jest czytelny, a kod jest dostępny publicznie, co jest dużym plusem. Główne zastrzeżenia dotyczą tego, że wnioski idą dalej niż dane, oraz braku kilku kluczowych definicji i porównań.

## 1. Uwagi zasadnicze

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

## 4. Priorytety przed wysłaniem

1. Doprecyzować algorytm (punkt 1.5).
2. Dodać ablację na samych centrach (1.6) i porównanie z BIRCH (1.7).
3. Przejść na ARI i NMI (1.3).
 
