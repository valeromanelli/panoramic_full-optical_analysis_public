# MappePanoramic

Software per l’analisi di acquisizioni di fluorescenza da quattro videocamere,
la generazione delle mappe di optical mapping e la loro proiezione sulla mesh 3D del cuore.

## Avvio in PyCharm

1. Apri **D:\Repositories\MappePanoramic** come progetto PyCharm.
2. Seleziona l'interprete Python della venv già in uso.
3. Imposta **Script path** = `D:\Repositories\MappePanoramic\main.py`.
4. Imposta **Working directory** = `D:\Repositories\MappePanoramic`.
5. Avvia la configurazione `MappePanoramic`.

Da terminale PowerShell (venv attiva):

```powershell
cd "D:\Repositories\MappePanoramic"
python main.py
```

## Dove si trova il codice

```text
MappePanoramic/
├── main.py                       # UNICO avvio della GUI
├── panoramic/                     # CODICE APPLICATIVO
│   ├── ui/
│   │   ├── main_window.py        # Finestra principale e segnali Qt
│   │   ├── visualization_widgets.py
│   │   ├── mesh_validation_dialog.py
│   │   └── ...
│   ├── controllers/               # Flussi utente: ROI, mappe, 3D, proiezione
│   │   ├── acquisition.py
│   │   ├── mapping.py
│   │   ├── calibration.py
│   │   ├── reconstruction.py
│   │   └── projection.py
│   ├── analysis/                  # Parametri delle mappe/attivazione
│   ├── processing/                # Preprocessing, metadati, video
│   ├── calibration/               # Geometria camere, maschere
│   ├── reconstruction/            # Mesh e metodi di proiezione
│   │   └── uncalibrated_loft.py   # Algoritmo SENZA calibrazione (ancora attivo)
│   └── validation/                # Metriche numeriche di validazione
├── tests/                         # Test e regressioni, non caricati dalla GUI
│   ├── run_checks.py
│   └── ...
├── requirements.txt              # Conservato se presente localmente
└── logo optimap.png              # Icona originale
```

## Test

```powershell
python tests\run_checks.py
python tests\check_projection_wiring.py --repo .
```

Alcuni test presenti in `tests/` richiedono `calibration.camset` e `rig_config.json`
(dati non inclusi nell'archivio inviato). Alcuni test originali hanno fixture
incomplete e non fanno parte della suite headless standard.

## Cosa è stato eliminato

- `MacMain_v2.py`, `MacMain.py` e i precedenti launcher alternativi;
- gli script sperimentali precedentemente conservati in `tools/legacy/`;
- i moduli dai nomi obsoleti (`ftn_...`, `wt_...`, `trid_functions`, ...), rimpiazzati;
- i vecchi file di test/verify dalla radice: tutti i test conservati sono in `tests/`;
- i due confronti strutturali duplicati, sostituiti da `tests/check_source_equivalence.py`.

**Non eliminare** le modalità `legacy` visibili nella GUI: indicano il metodo di
ricostruzione *senza calibrazione*, che resta parte del comportamento richiesto.
Le chiavi `legacy` dei file di output e dello stato interno rimangono invariate
per evitare modifiche ai dati esportati.

La struttura e i nomi sono cambiati; i corpi dei metodi del flusso operativo
rimangono equivalenti a livello AST alla versione originale. Questa verifica
non sostituisce il test della GUI su Windows (PyQt6, VTK, PyVista) con dati veri.
