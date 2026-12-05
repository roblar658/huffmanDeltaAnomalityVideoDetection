# huffmanDeltaAnomalityVideoDetection

## Bilder (tar i bruk AI genererte videoer)
<img width="959" height="569" alt="image" src="https://github.com/user-attachments/assets/900d4700-849e-44e9-b13a-b5858034d19f" />
<img width="959" height="550" alt="image" src="https://github.com/user-attachments/assets/0e5153ea-fc5a-4e0e-9e2e-1503a24c3937" />
<img width="957" height="560" alt="image" src="https://github.com/user-attachments/assets/41eb10ac-3ec4-42e6-8f6c-83dbc5c2341c" />

---

## Delta-Kanonisk Huffman Video Streaming (Python 3 + Tkinter)

En spesialtilpasset, tapsfri **Delta-Kanonisk Huffman-kode (DCH)** for videostrømming og **anomalideteksjon** der Huffman-kodetabellen oppdateres dynamisk per bilde, og **kun endringene (delta)** sendes som binær payload over en ekte lokal TCP-forbindelse mellom **Server** og **Klient**.

### Innhold
- [3 inkluderte AI-genererte naturvideoer (`videos/`)](#3-inkluderte-ai-genererte-naturvideoer-videos)
- [To-fase flyt i Tkinter](#to-fase-flyt-i-tkinter)
- [Kjøring](#kjøring)
- [Matematisk forklaring](#matematisk-forklaring)
  1. [End-to-end arkitektur](#1-end-to-end-arkitektur)
  2. [Tapsfri temporal differansekoding (modulo 256)](#2-tapsfri-temporal-differansekoding-modulo-256)
  3. [Empirisk histogram og eksponentielt glattet minne (EMA)](#3-empirisk-histogram-og-eksponentielt-glattet-minne-ema)
  4. [Shannon-entropi, kryssentropi og KL-divergens](#4-shannon-entropi-kryssentropi-og-kl-divergens)
  5. [Lengdebegrenset Huffman og heltalls-Kraft-budsjett](#5-lengdebegrenset-huffman-og-heltalls-kraft-budsjett)
  6. [Kanonisk Huffman-konstruksjon og 10-bits LUT-dekoding](#6-kanonisk-huffman-konstruksjon-og-10-bits-lut-dekoding)
  7. [Bit-pakket delta-koding og DHVF-protokoll](#7-bit-pakket-delta-koding-og-dhvf-protokoll)
  8. [Kostnadsstyrt modusvalg per bilde](#8-kostnadsstyrt-modusvalg-per-bilde)
  9. [Statistisk anomali- og endringsdeteksjon](#9-statistisk-anomali--og-endringsdeteksjon)
  10. [Eksakte måleresultater og kompleksitet](#10-eksakte-måleresultater-og-kompleksitet)
- [IEEE teknisk rapport (PDF / LaTeX)](#ieee-teknisk-rapport-pdf--latex)

### 3 inkluderte AI-genererte naturvideoer (`videos/`)
Alle tre naturvideoene ligger både som standard **`.mp4`** (384×288, spillbare i vanlig videospiller) og som tapsfri **`.dhclip`** (kjører rett i Python 3 uten OpenCV/Pillow):
1. **`01_nordlys_fjord.mp4` / `.dhclip`** — Nordlys over norsk fjord med stjernehimmel, fjell, fjord-speiling og nordlysutbrudd.
2. **`02_fossefall_skog.mp4` / `.dhclip`** — Fossefall i nordisk granskog med solstråler, skum, tåke, sky-overgang og ildfluer.
3. **`03_solnedgang_hav.mp4` / `.dhclip`** — Solnedgang over hav med drivende stormskyer, bølgeglitter, sjøfugler og lynblink.

### To-fase flyt i Tkinter
1. **Fase 1 — Bare video:** Programmet starter rett i en ren videovisning (Server original og Klient dekodet over lokal TCP) helt uten grafer, tabeller eller kompresjonstall underveis.
2. **Fase 2 — Slutt-oppsummering med highlight-grafer & bildevisning:** Når videoen er ferdig, bytter vinduet automatisk til oppsummeringen:
   - **3 klikkbare grafer** som highlighter **NÅR** endringer skjer (rødrosa bånd) og **HVOR MYE** (kompresjonsstørrelse, Huffman Δ-payload + antall endrede symboler, samt kompresjonsrate & entropi).
   - **Bilde der komprimeringen/endringen skjedde:** Server original vs. Klient dekodet (eller piksel-endring Δ mot forrige bilde).
   - **`Topp:` rullegardin nedover helt til høyre** i bildepanelet for å hoppe direkte til de største endringene, i tillegg til `◀ Forrige endring` / `Neste endring ▶`, piltaster (`←`/`→`) og klikk rett i grafene.

### Kjøring
Krever kun standard **Python 3** (3.9+) med innebygd `tkinter` — ingen eksterne pakker nødvendig.

```bash
python3 main.py
```

Valgfrie flagg:
```bash
python3 main.py --preset natur_nordlys
python3 main.py --preset natur_fossefall
python3 main.py --preset natur_solnedgang
python3 main.py --video videos/03_solnedgang_hav.mp4 --frames 0
python3 main.py --no-gui
```

Tester og benchmark:
```bash
python3 test_codec.py
python3 benchmark.py
```

---

## Matematisk forklaring

Kjerneideen bak prosjektet er **kompresjonsbasert anomalideteksjon**: når en videostrøm er rolig og forutsigbar, holder residualfordelingen mellom to påfølgende bilder seg skarp rundt null, slik at både **bitraten** og **endringene i Huffman-kodetabellen** ($\Delta L_t$) er små. Når det oppstår en brå visuell hendelse (som lynblink, nordlysutbrudd eller sceneskift), endrer den empiriske symbolfordelingen seg momentant — det gir målbare utslag i både **Shannon-entropi** $H(X_t)$, **tabell-delta** $D_t$, **antall endrede symboler** $\lvert\Delta S_t\rvert$ og **total pakkestørrelse** $W_t$.

### 1. End-to-end arkitektur

![End-to-end matematisk pipeline](docs/diagrams/01_pipeline_architecture.png)

```mermaid
flowchart LR
    subgraph Server["Server-node (DeltaHuffmanEncoder)"]
        I["I_t ∈ Z₂₅₆^(W×H×C)"] --> TD["Temporal diff\n(I_t − I_{t-1}) mod 256"]
        TD --> EMA["Histogram h_t(s)\n+ EMA-glatting h̃_t(s)"]
        EMA --> HUFF["Min-Heap Huffman\n+ Kraft-budsjett (L ≤ 15)"]
        HUFF --> CAN["Kanonisk kodebok C_t\n& delta ΔL_t = L_t − L_{t-1}"]
        CAN --> MODE["Kostnadsstyrt valg\nKEEP / DELTA / FULL"]
    end

    MODE -- "TCP 127.0.0.1\n4 B len + 28 B DHVF + payload" --> UNPACK

    subgraph Client["Klient-node (DeltaHuffmanDecoder)"]
        UNPACK["Les header & oppdater L_t\nSjekk Σ 2^(-L_s) ≤ 1"] --> LUT["10-bit LUT dekoder\nO(1) for L ≤ 10"]
        LUT --> INV["Invers diff\n(Î_{t-1} + R_t) mod 256"]
        INV --> CRC["CRC32(Î_t) == orig_crc32"]
    end

    CRC -. "Per-bilde telemetri" .-> ANOM["Anomalideteksjon\nτ_d, τ_c, W_t/W_{t-1} & S_t"]
```

---

### 2. Tapsfri temporal differansekoding (modulo 256)

La bilde $t \in \lbrace 0, 1, \dots, T-1 \rbrace$ være en flat byte-vektor av lengde $N = W \cdot H \cdot C$ (standard $128 \times 96 \times 3 = 36\thinspace 864$ bytes) over den cykliske gruppen $\mathbb{Z}_{256} = \lbrace 0, 1, \dots, 255 \rbrace$:

$$
I_t \in \mathbb{Z}_{256}^{N}
$$

For $t = 0$ (eller med `--no-temporal`) kodes $R_0 = I_0$ direkte. For $t \ge 1$ beregner serveren (`temporal_diff_encode` i `codec/protocol.py`) den bytevise residualen modulo 256:

$$
R_t[i] = (I_t[i] - I_{t-1}[i]) \bmod 256, \qquad i \in \lbrace 0, \dots, N-1 \rbrace
$$

På klientsiden rekonstrueres bildet **eksakt og tapsfritt** uten ekstra fortegnsbit (`temporal_diff_decode`):

$$
\hat{I}_t[i] = (\hat{I}_{t-1}[i] + R_t[i]) \bmod 256
$$

**Bevis for eksakt invertibilitet:** Ved induksjon med $\hat{I}_0 = I_0$ og induksjonshypotese $\hat{I}_{t-1} = I_{t-1}$ får vi i $\mathbb{Z}_{256}$:

$$
(\hat{I}_{t-1}[i] + (I_t[i] - I_{t-1}[i])) \bmod 256 \equiv I_t[i] \pmod{256}
$$

Siden $I_t[i] \in \lbrace 0, \dots, 255 \rbrace$, er $\hat{I}_t[i] = I_t[i]$ for hver eneste byte. Små negative endringer som $-1, -2, -3$ pakkes til $255, 254, 253$, som alle får korte Huffman-koder på lik linje med $+1, +2, +3$.

*(I gråtonemodus `--gray` konverteres RGB først med heltalls-Rec. 601: $Y = \lfloor (77 R + 150 G + 29 B) / 256 \rfloor$.)*

![Effekt av temporal differansekoding og entropireduksjon](docs/diagrams/03_temporal_entropy_reduction.png)

I `03_solnedgang_hav` kollapser entropien på et rolig bilde (`f=30`) fra **7,01 b/sym** til **3,51 b/sym** ($\Delta H = -3{,}50$ b/sym, der **45,4 %** av alle bytes har $r = 0$). Under lynblinket (`f=54`) faller andelen $r = 0$ til **29,9 %** og entropien skyter opp til **5,44 b/sym** ($+1{,}94$ b/sym).

---

### 3. Empirisk histogram og eksponentielt glattet minne (EMA)

For hvert residualbilde $R_t$ beregnes det eksakte 256-symbolers histogrammet:

$$
h_t(s) = \sum_{i=0}^{N-1} \mathbf{1}[R_t[i] = s], \qquad s \in \lbrace 0, \dots, 255 \rbrace, \qquad \sum_{s=0}^{255} h_t(s) = N
$$

Hvis man bygger et helt nytt Huffman-tre utelukkende fra $h_t$, vil små tilfeldige svingninger i sjeldne symboler skape unødvendig «flimring» i kodelengdene fra bilde til bilde. Derfor vedlikeholder `DeltaHuffmanEncoder` et **eksponentielt glattet gjennomsnitt (EMA)** styrt av stabilitetsparameteren $\alpha \in [0, 0{,}95]$ (standard $\alpha = 0{,}35$):

$$
\tilde{h}_0(s) = h_0(s), \qquad \tilde{h}_t(s) = \alpha \tilde{h}_{t-1}(s) + (1 - \alpha) h_t(s) \quad (t \ge 1)
$$

Heltallsvektene $w_t(s)$ som mates inn i Huffman-trebyggeren beregnes deretter stykkevis:

```math
w_t(s) =
\begin{cases}
\max(1, \mathrm{round}(\tilde{h}_t(s))), & \text{hvis } h_t(s) > 0 \\
\mathrm{round}(0{,}25 \cdot \tilde{h}_t(s)), & \text{hvis } h_t(s) = 0 \text{ og } \mathrm{round}(0{,}25 \cdot \tilde{h}_t(s)) \ge 2 \\
0, & \text{ellers}
\end{cases}
```

- **Aktive symboler ($h_t(s) > 0$):** Garanteres $w_t(s) \ge 1$, slik at alle symboler i bildet garantert får en gyldig kode ($L_t(s) \ge 1$).
- **Nylig brukte inaktive symboler ($h_t(s) = 0$):** Beholder et dempet minne ($0{,}25 \cdot \tilde{h}_t(s)$) så lenge vekten er $\ge 2$, slik at symboler slipper å slettes og legges til annethvert bilde. Det reduserer størrelsen på $\Delta$-tabellen og øker sjansen for `MODE_KEEP_PREV`.

---

### 4. Shannon-entropi, kryssentropi og KL-divergens

Med empirisk sannsynlighetsfordeling $p_t(s) = h_t(s) / N$ er **Shannon-entropien** (i bit per symbol):

$$
H(X_t) = -\sum_{s : p_t(s) > 0} p_t(s) \log_2 p_t(s) \in [0, 8]
$$

Faktisk gjennomsnittlig kodelengde med kodebokens lengder $L_t(s)$ er:

$$
\bar{L}_t = \frac{1}{N} \sum_{s=0}^{255} h_t(s) L_t(s) = \sum_{s=0}^{255} p_t(s) L_t(s)
$$

Ved **Shannons kildekodingsteorem** gjelder det for enhver prefiksfri kode at:

$$
\max(1, H(X_t)) \le \bar{L}_t < H(X_t) + 1
$$

Gulvet $\bar{L}_t \ge 1$ oppstår fordi en symbol-for-symbol Huffman-kode må tildele **minst 1 bit** til hvert aktivt symbol — også når $H(X_t) < 1$ (som tydelig ses i testscenen `dynamisk`, der $H = 0{,}856$ b/sym og $\bar{L} = 1{,}458$ b/sym).

Når kodeboken bygges fra EMA-fordelingen $q_t(s) = w_t(s) / \sum_j w_t(j)$ i stedet for $p_t(s)$, tilsvarer den forventede kodelengden tilnærmet **kryssentropien**:

$$
\bar{L}_t \approx H(p_t, q_t) = H(p_t) + D_{\mathrm{KL}}(p_t \Vert q_t)
$$

der **Kullback–Leibler-divergensen** er:

$$
D_{\mathrm{KL}}(p_t \Vert q_t) = \sum_{s : p_t(s) > 0} p_t(s) \log_2 \frac{p_t(s)}{q_t(s)} \ge 0
$$

Dette forklarer matematisk avveiningen i $\alpha$:
- **Lav $\alpha \to 0$:** $q_t \to p_t \implies D_{\mathrm{KL}} \to 0$ (minimal bildedata-payload), men mer flimring og større $\Delta$-tabell.
- **Høy $\alpha \to 0{,}9$:** Færre tabellendringer (mindre $\Delta$-payload), men etterslep øker $D_{\mathrm{KL}}(p_t \Vert q_t)$ ved bevegelse og scener med rask endring.

---

### 5. Lengdebegrenset Huffman og heltalls-Kraft-budsjett

Huffman-treet bygges med egenimplementert binær min-heap (`CustomMinHeap`, uten `heapq`), der nodene ordnes etter tuplet `(vekt, trehøyde, node_id)` for deterministisk tie-breaking som også holder trehøyden lav.

For at hver kodelengde skal passe i **4 bit** ($0 \dots 15$, der $0$ betyr inaktivt symbol), begrenses alle aktive kodelengder til $L_{\max} = 15$. Enhver gyldig binær prefiksfri kode må oppfylle **Kraft–McMillan-ulikheten**:

$$
\sum_{s : L_s > 0} 2^{-L_s} \le 1
$$

For å unngå flyttallsfeil multipliseres ulikheten med $W = 2^{L_{\max}} = 2^{15} = 32\thinspace 768$, slik at budsjettet blir et **eksakt heltall** (`build_length_limited_lengths`):

$$
K = \sum_{s : L_s > 0} 2^{15 - L_s} \le 32\thinspace 768
$$

Dersom det ubegrensede Huffman-treet har $\max_s L_s > 15$, utføres følgende tre steg:

1. **Klipping:** Sett $L_s \leftarrow \min(L_s, 15)$ for alle aktive symboler. Dette gir typisk et overløp $K > W$.
2. **Steg 1 — Fjern overløp ($K > W$):** Iterer over aktive symboler sortert etter **stigende vekt** (sjeldneste først, med egen stabil `custom_merge_sort`). For hvert symbol med $L_s < 15$, øk $L_s \leftarrow L_s + 1$. Endringen i heltalls-Kraft-sum er eksakt:

   $$
   \Delta K = 2^{15 - (L_s + 1)} - 2^{15 - L_s} = -2^{15 - (L_s + 1)}
   $$

3. **Steg 2 — Fyll ledig kapasitet ($K < W$):** Iterer etter **synkende vekt** (hyppigste først). Dersom $L_s > 1$ og $K + 2^{15 - L_s} \le W$, forkort $L_s \leftarrow L_s - 1$:

   $$
   \Delta K = 2^{15 - (L_s - 1)} - 2^{15 - L_s} = +2^{15 - L_s}
   $$

I alle de 360 testbildene nedenfor oppnår algoritmen **eksakt komplett kode** med $\sum 2^{-L_s} = 1{,}000000$. Klienten dobbeltsjekker alltid at $\sum 2^{-L_s} \le 1 + 10^{-9}$ etter hver tabelloppdatering.

---

### 6. Kanonisk Huffman-konstruksjon og 10-bits LUT-dekoding

I stedet for å serialisere selve trestrukturen, overføres **utelukkende lengdevektoren** $L_t = (L_t(0), \dots, L_t(255))$. Både server og klient rekonstruerer eksakt samme prefiksfrie kodebok deterministisk via kanonisk Huffman (`CanonicalCodebook`):

La $n_b = \lvert \lbrace s \in \lbrace 0,\dots,255 \rbrace : L(s) = b \rbrace \rvert$ (`bl_count[b]`) for $b \in \lbrace 1, \dots, 15 \rbrace$, med $n_0 = 0$. Startkoden $c_0[b]$ (`first_code[b]`) for hver bitlengde er:

$$
c_0[0] = 0, \qquad c_0[b] = (c_0[b-1] + n_{b-1}) \cdot 2
$$

Deretter tildeles symbolene med lengde $b$ i stigende symbolrekkefølge $s = 0, 1, \dots, 255$ påfølgende heltallskoder $c_0[b], c_0[b] + 1, \dots$

For rask dekoding i ren Python 3 bygges en direkte oppslagstabell (**LUT**) av størrelse $2^{10} = 1024$ (`LUT_BITS = 10`). Hvert symbol med kode $c$ og lengde $l \le 10$ fyller hele prefiksintervallet:

$$
k \in [c \cdot 2^{10 - l}, (c + 1) \cdot 2^{10 - l} - 1] \implies \mathrm{lutSym}[k] = s, \quad \mathrm{lutLen}[k] = l
$$

- **Hurtigsti ($L \le 10$):** Les (`peek`) de neste 10 bittene fra bufferen → ett tabelloppslag i **$O(1)$**, konsumer kun $l$ bit.
- **Fallback ($11 \le L \le 15$):** Hvis `lut_len[peek] == 0`, leses 1 bit av gangen og sammenlignes mot `first_code[b]` og `ordered_syms` (maksimalt 15 bit-steg).

![Kanonisk Huffman-kodelengder og 10-bits LUT-dekoding](docs/diagrams/04_canonical_huffman_and_lut.png)

---

### 7. Bit-pakket delta-koding og DHVF-protokoll

Mellom bilde $t-1$ og bilde $t$ identifiseres mengden av endrede symboler i stigende rekkefølge:

$$
\Delta S_t = \lbrace s \in \lbrace 0, \dots, 255 \rbrace : L_t(s) \neq L_{t-1}(s) \rbrace = \lbrace s_1 < s_2 < \dots < s_m \rbrace
$$

Hvis $m = \lvert\Delta S_t\rvert > 0$, pakker `encode_delta_lengths` først 8-bit `(m - 1)` og deretter for hvert $k = 1, \dots, m$ to variabel-lengde prefikskoder:

**1. Symbol-gap** $g_k = s_k - s_{k-1} - 1$ (med $s_0 = -1$):

| Intervall for $g_k$ | Prefiks | Restfelt | Total lengde |
| :--- | :---: | :---: | :---: |
| $0 \le g_k < 4$ | `0` | 2-bit $g_k$ | **3 bit** |
| $4 \le g_k < 20$ | `10` | 4-bit $(g_k - 4)$ | **6 bit** |
| $20 \le g_k \le 255$ | `11` | 8-bit $g_k$ | **10 bit** |

**2. Kodelengde-delta** $d_k = L_t(s_k) - L_{t-1}(s_k)$:

| Verdi av $d_k$ | Bitkode | Total lengde |
| :--- | :---: | :---: |
| $d_k = +1$ | `00` | **2 bit** |
| $d_k = -1$ | `01` | **2 bit** |
| $d_k = +2$ | `100` | **3 bit** |
| $d_k = -2$ | `101` | **3 bit** |
| Ellers ($\lvert d_k \rvert \ge 3$) | `11` + 4-bit $L_t(s_k)$ | **6 bit** |

Total lengde på delta-payloaden blir dermed:

$$
D_t^{\mathrm{delta}} = \left\lceil \frac{1}{8}\left(8 + \sum_{k=1}^{m} (b_{\mathrm{gap}}(g_k) + b_{\mathrm{diff}}(d_k))\right) \right\rceil \quad \text{bytes}
$$

Til sammenligning tar en full 4-bits tabell (`pack_full_lengths`) alltid eksakt $D^{\mathrm{full}} = \frac{256 \cdot 4}{8} = 128$ **bytes**.

![Binær DHVF-pakkestruktur og delta-bitstrømformat](docs/diagrams/02_packet_and_delta_bitformat.png)

Hvert bilde sendes over TCP (`127.0.0.1`, `TCP_NODELAY`) som en 4-byte lengdeprefikset `DHVF`-pakke med **28-byte fast Big-Endian header** (`>4sIHHBBIHII`):

$$
W_t = 28 + D_t + \left\lceil \frac{B_t}{8} \right\rceil \quad \text{bytes}
$$

der $B_t = \sum_{s=0}^{255} h_t(s) L_t(s)$ er eksakt antall kodede databit.

---

### 8. Kostnadsstyrt modusvalg per bilde

For hvert bilde $t \ge 1$ sammenligner serveren den **totale bytekostnaden** for inntil tre gyldige oppdateringsmodi:

```math
\begin{aligned}
C_{\mathrm{keep}}  &= \left\lceil \frac{1}{8}\sum_{s=0}^{255} h_t(s) L_{t-1}(s) \right\rceil \qquad (\text{kun gyldig hvis } \forall s: h_t(s) > 0 \implies L_{t-1}(s) > 0) \\
C_{\mathrm{delta}} &= D_t^{\mathrm{delta}} + \left\lceil \frac{1}{8}\sum_{s=0}^{255} h_t(s) L_t^{\mathrm{cand}}(s) \right\rceil \\
C_{\mathrm{full}}  &= 128 + \left\lceil \frac{1}{8}\sum_{s=0}^{255} h_t(s) L_t^{\mathrm{cand}}(s) \right\rceil
\end{aligned}
```

Koderen velger det moduset som minimerer totalen (med prioritet `KEEP_PREV` ved uavgjort, og `DELTA_UPDATE` når $D_t^{\mathrm{delta}} \le 128$):

$$
m_t^\star = \arg\min_{m \in \mathcal{M}_{\mathrm{gyldig}}(t)} C_m
$$

- **`MODE_KEEP_PREV` (`0`):** $0$ byte tabell-payload — beholder $L_{t-1}$ når merkostnaden i bildedata er mindre enn eller lik tabelloppdateringen.
- **`MODE_DELTA_UPDATE` (`1`):** Sender kun $D_t^{\mathrm{delta}} \le 128$ bytes med endrede symboler.
- **`MODE_FULL_TABLE` (`2`):** Automatisk fallback til $128$-byte pakket tabell ved ekstremt sceneskift eller startbilde der delta-bitstrømmen ville blitt lengre enn 128 B.

*(Ved $t = 0$ velges `MODE_DELTA_UPDATE` dersom $D_0^{\mathrm{delta}} < 128$, ellers `MODE_FULL_TABLE`.)*

---

### 9. Statistisk anomali- og endringsdeteksjon

Når strømmingen er ferdig, analyserer `detect_change_events` (`network/stream_nodes.py`) tidsseriene $D_t$ (delta-payload i bytes), $c_t = \lvert\Delta S_t\rvert$ (antall endrede symboler) og $W_t$ (total pakkestørrelse i bytes). For å unngå at startbildet ($t = 0$) forvrenger statistikken beregnes gjennomsnitt og populasjonsstandardavvik over halen $\mathcal{T} = \lbrace 1, \dots, T-1 \rbrace$ (for $T > 2$, med $M = \lvert\mathcal{T}\rvert$):

$$
\mu_d = \frac{1}{M}\sum_{t \in \mathcal{T}} D_t, \qquad \sigma_d = \sqrt{\frac{1}{M}\sum_{t \in \mathcal{T}} (D_t - \mu_d)^2}
$$

$$
\mu_c = \frac{1}{M}\sum_{t \in \mathcal{T}} c_t, \qquad \sigma_c = \sqrt{\frac{1}{M}\sum_{t \in \mathcal{T}} (c_t - \mu_c)^2}
$$

De adaptive tersklene har et nedre gulv for å unngå falske alarmer på helt statiske sekvenser:

$$
\tau_d = \max(18{,}0, \mu_d + 0{,}95 \sigma_d), \qquad \tau_c = \max(14{,}0, \mu_c + 0{,}95 \sigma_c)
$$

Hvert bilde $t$ flagges som en **endringshendelse (highlight/anomali)** dersom minst én av de fem reglene utløses, og tildeles en additiv **alvorlighetsscore** $S_t$:

| Regel | Betingelse | Bidrag til $S_t$ | Etikett |
| :--- | :--- | :---: | :--- |
| 1. Startbilde | $t = 0$ | $+1{,}5$ | `Starttabell` |
| 2. Full tabell-reset | $m_t^\star = 2$ (`MODE_FULL_TABLE`) | $+3{,}0$ | `Full tabell (128B)` |
| 3. Stor $\Delta$-payload | $D_t \ge \tau_d \land D_t > 0$ | $+D_t / \max(1, \mu_d)$ | `Stor Δ-payload` |
| 4. Mange $\Delta$-symboler | $c_t \ge \tau_c \land c_t > 0$ | $+c_t / \max(1, \mu_c)$ | `Mange Δ-symboler` |
| 5. Størrelseshopp ($t > 0$) | $\dfrac{W_t}{\max(1, W_{t-1})} \ge 1{,}65 \land (W_t - W_{t-1}) \ge 1500\text{ B}$ | $+1{,}4 \cdot \dfrac{W_t}{\max(1, W_{t-1})}$ | `Sceneskift / Størrelseshopp` |

I GUI-ets `Topp:`-rullegardin sorteres hendelsene etter `(delta_bytes, severity, changed_symbols)`.

**Visuelt piksel-endringskart (`frames_diff_to_ppm`):** For hver piksel $p$ beregnes $L_\infty$-normen mot forrige bilde:

$$
d_p = \lVert I_t(p) - I_{t-1}(p) \rVert_\infty = \max(\lvert R_t(p)-R_{t-1}(p) \rvert, \lvert G_t(p)-G_{t-1}(p) \rvert, \lvert B_t(p)-B_{t-1}(p) \rvert)
$$

- Uendrede piksler ($d_p = 0$) dempes til bakgrunn $(\lfloor R/8 \rfloor, \lfloor G/8 \rfloor, \lfloor B/8 \rfloor)$.
- Endrede piksler ($d_p > 0$) forsterkes til varmefarge $(\min(255, 64 + 3 d_p), \min(255, 2 d_p), 28)$.

![Ekte telemetri og anomalideteksjon på 03_solnedgang_hav](docs/diagrams/05_anomaly_detection_solnedgang.png)

---

### 10. Eksakte måleresultater og kompleksitet

Målt over lokal TCP (`90` bilder, `128×96` RGB = `3 317 760 B` / `3 240,0 KB` rådata per video, $\alpha = 0{,}35$, full tabell-baseline = $90 \times 128 = 11\thinspace 520$ B):

| Preset | $H(X)$ uten $\Delta_t$ | $H(X)$ med $\Delta_t$ | Snitt $\bar{L}$ | $\bar{L} - H$ | Wire (TCP) | Rate (vs. uten $\Delta_t$) | $\Delta$-tabell (spart) | Modus `K / D / F` | Spikes | Kraft-sum | CRC-feil |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `natur_nordlys` | 6,84 b | 3,67 b | 3,73 b | +0,061 b | 1 557 073 B | **2,13×** (1,16×) | 8 388 B (**−27,2 %**) | `0 / 86 / 4` | 12 | 1,0000 | 0 |
| `natur_fossefall` | 6,93 b | 3,25 b | 3,30 b | +0,052 b | 1 381 509 B | **2,40×** (1,14×) | 9 911 B (**−14,0 %**) | `0 / 66 / 24` | 30 | 1,0000 | 0 |
| `natur_solnedgang` | 7,02 b | 3,58 b | 3,61 b | +0,032 b | 1 508 406 B | **2,20×** (1,13×) | 7 165 B (**−37,8 %**) | `0 / 84 / 6` | 11 | 1,0000 | 0 |
| `dynamisk` *(test)* | 3,51 b | 0,86 b | 1,46 b | +0,601 b | 609 050 B | **5,45×** (2,24×) | 1 895 B (**−83,6 %**) | `2 / 88 / 0` | 14 | 1,0000 | 0 |

*Merk om EMA-avveiningen:* På `natur_solnedgang` faller tabell-overheaden monotont med $\alpha$ — fra `9 111 B` ($\alpha = 0{,}00$) til `7 165 B` ($\alpha = 0{,}35$) og `3 746 B` ($\alpha = 0{,}90$, **−67,5 %** vs. full tabell) — mens kode-redundansen $\bar{L} - H(X)$ øker fra `+0,017` til `+0,032` og `+0,248` b/sym på grunn av $D_{\mathrm{KL}}(p_t \Vert q_t)$. Uten glatting ($\alpha = 0{,}00$) gir DCH `1 503 889 B` totalt på `natur_solnedgang`, lavere enn full enkeltbilde-Huffman (`1 506 298 B`).

![Ytelsessammenligning, EMA-stabilitet og Shannon-grense](docs/diagrams/06_preset_comparison_and_ema.png)

#### Tids- og plasskompleksitet per bilde

La $N = W \cdot H \cdot C$ være antall bytes per bilde og $\lvert\Sigma\rvert = 256$ alfabetstørrelsen ($L_{\max} = 15$, `LUT_BITS = 10`, $2^{10} = 1024$):

| Steg | Tidskompleksitet | Merknad |
| :--- | :---: | :--- |
| Temporal diff / invers diff | $O(N)$ | Én bytevis pasning modulo 256 |
| Histogram + EMA-oppdatering | $O(N + \lvert\Sigma\rvert)$ | Konstant alfabetstørrelse 256 |
| Huffman-tre (`CustomMinHeap`) | $O(\lvert\Sigma\rvert \log \lvert\Sigma\rvert)$ | Maks 256 bladnoder |
| Lengdebegrensning (Kraft) | $O(\lvert\Sigma\rvert \log \lvert\Sigma\rvert)$ | Stabil merge-sort + heltallsbudsjett |
| Kanonisk kodebok + 10-bit LUT | $O(\lvert\Sigma\rvert + 2^{10})$ | Deterministisk fra $L_t[0..255]$ |
| Delta-koding / -dekoding | $O(\lvert\Sigma\rvert)$ | Skriver kun $m = \lvert\Delta S_t\rvert$ endringer |
| Bitstrøm-koding | $O(N)$ | 32-bit batch-tømming i `encode()` |
| Bitstrøm-dekoding (LUT) | $O(N)$ forventet | $O(1)$ per symbol for $L \le 10$; maks $O(N \cdot L_{\max})$ worst case |
| CRC32-verifisering | $O(N)$ | IEEE 802.3 CRC32 via `zlib.crc32` |

---

### IEEE teknisk rapport (PDF / LaTeX)

En komplett 10-siders 2-kolonners IEEE-rapport på engelsk (`IEEEtran`, forfatter: **Gemini, AI made by Google**) som presenterer hele det matematiske grunnlaget, bevis, protokoll og eksperimentelle resultater på alle 6 forhåndsinnstillinger — med samtlige 7 tabeller og 6 engelske figurer (`docs/diagrams_en/`) samlet etter referansene — ligger direkte i hovedmappen:

- **PDF (klar til lesing):** [dch_ieee_paper.pdf](dch_ieee_paper.pdf)
- **LaTeX-kildekode:** [dch_ieee_paper.tex](dch_ieee_paper.tex)

Re-kompilering med Tectonic (fra hovedmappen):
```bash
tectonic -X compile dch_ieee_paper.tex
```
