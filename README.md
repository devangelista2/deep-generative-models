# Deep Generative Models

Il repository contiene due edizioni indipendenti dello stesso corso:

| Edizione | Cartella da modificare | Sito |
| --- | --- | --- |
| Università di Bologna, predefinita | `Unibo/` | [Unibo](https://devangelista2.github.io/deep-generative-models/Unibo/) |
| Università di Modena e Reggio Emilia | `Unimore/` | [Unimore](https://devangelista2.github.io/deep-generative-models/Unimore/) |

La [pagina principale](https://devangelista2.github.io/deep-generative-models/)
reindirizza a Unibo. Il selettore nella barra laterale di entrambe le edizioni
permette di cambiare università.

## Modificare una versione

Apri la cartella dell'università desiderata. Ogni edizione contiene i propri
notebook, `intro.md`, indice `_toc.yml`, configurazione `_config.yml`, immagini,
bibliografia, stile e script. Le lezioni sono inizialmente identiche: le modifiche
in una cartella non si propagano all'altra. Personalizza i dati del corso Unimore
in `Unimore/intro.md` quando saranno disponibili.

I comandi degli script che usano percorsi relativi vanno eseguiti dalla cartella
dell'edizione, per esempio `cd Unimore` e poi
`python scripts/create_low_probability_samples.py`. Dataset e risultati locali
restano esclusi da Git e non vengono duplicati automaticamente.

I dataset, i modelli già addestrati e i materiali d'esame preesistenti sono
conservati in `Unibo/data/`, `Unibo/artifacts/` e `Unibo/exam/`. Gli appunti di
sviluppo sono raccolti in `docs/`. L'ambiente locale `.venv/` contiene anche gli
strumenti per compilare il sito.

## Anteprima locale

Dalla radice del repository, con le dipendenze di `requirements.txt` installate:

```sh
jupyter-book build Unibo
jupyter-book build Unimore
```

Su Windows, usando direttamente l'ambiente locale:

```powershell
.venv/Scripts/jupyter-book.exe build Unibo
.venv/Scripts/jupyter-book.exe build Unimore
```

Le pagine generate si trovano rispettivamente in `Unibo/_build/html/` e
`Unimore/_build/html/`. Per visualizzare il sito completo con il selettore,
organizza le due build nelle sottocartelle `Unibo/` e `Unimore/` di una directory
temporanea, con `index.html` alla radice, come nel workflow di pubblicazione.

## Pubblicazione

Esegui commit e push su `main`: il workflow `.github/workflows/deploy.yml`
compila entrambe le edizioni e pubblica un unico sito GitHub Pages. È possibile
avviarlo anche manualmente dalla scheda Actions. Il workflow mantiene il metodo
di pubblicazione GitHub Actions già utilizzato dal repository.

`requirements.txt`, il workflow e questa documentazione sono condivisi.
