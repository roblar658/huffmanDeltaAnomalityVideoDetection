# huffmanDeltaAnomalityVideoDetection

## Bilder (tar i bruk AI genererte videoer)
<img width="959" height="569" alt="image" src="https://github.com/user-attachments/assets/900d4700-849e-44e9-b13a-b5858034d19f" />
<img width="959" height="550" alt="image" src="https://github.com/user-attachments/assets/0e5153ea-fc5a-4e0e-9e2e-1503a24c3937" />
<img width="957" height="560" alt="image" src="https://github.com/user-attachments/assets/41eb10ac-3ec4-42e6-8f6c-83dbc5c2341c" />

---

## Delta-Kanonisk Huffman Video Streaming (Python 3 + Tkinter)

En spesialtilpasset, tapsfri **Delta-Kanonisk Huffman-kode (DCH)** for videostrømming der Huffman-kodetabellen oppdateres dynamisk per bilde, og **kun endringene (delta)** sendes som binær payload over en ekte lokal TCP-forbindelse mellom **Server** og **Klient**.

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
