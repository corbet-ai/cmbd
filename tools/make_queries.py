#!/usr/bin/env python3
"""Writes fixtures/queries.json: one short search query per role and language
(12 roles x 4 languages) for the relevance measurement. The relevant documents
of a query are the fixture texts whose id starts with the role."""
import json, pathlib
Q = {
 "nurse": dict(en="nursing job on a hospital ward", de="Stelle als Pflegefachfrau im Spital", fr="emploi d'infirmier dans un hôpital", it="lavoro come infermiere in ospedale"),
 "electrician": dict(en="electrician for building wiring", de="Elektriker für Gebäudeinstallationen", fr="électricien pour installations de bâtiments", it="elettricista per impianti negli edifici"),
 "backend": dict(en="software developer for server-side web services", de="Softwareentwickler für Webdienste im Hintergrund", fr="développeur de services web côté serveur", it="sviluppatore di servizi web lato server"),
 "accountant": dict(en="bookkeeper at a trust company", de="Buchhalter bei einer Treuhandgesellschaft", fr="comptable dans une fiduciaire", it="contabile presso una fiduciaria"),
 "bakery": dict(en="shop assistant at a bakery early in the morning", de="Verkauf in der Bäckerei am frühen Morgen", fr="vendeuse en boulangerie tôt le matin", it="commessa in panetteria al mattino presto"),
 "driver": dict(en="lorry driver delivering groceries", de="Lastwagenfahrer für Lebensmittellieferungen", fr="chauffeur de camion pour livrer des aliments", it="camionista per consegne di alimenti"),
 "teacher": dict(en="teacher for a primary school class", de="Lehrer für eine Primarschulklasse", fr="enseignant pour une classe d'école primaire", it="insegnante per una classe elementare"),
 "chef": dict(en="cook in a restaurant hot kitchen", de="Koch in der warmen Küche eines Restaurants", fr="cuisinier en cuisine chaude de restaurant", it="cuoco nella cucina calda di un ristorante"),
 "analyst": dict(en="analyst working with data and dashboards", de="Analyst für Daten und Auswertungen", fr="analyste travaillant sur des données et des tableaux de bord", it="analista che lavora con dati e dashboard"),
 "logistics": dict(en="warehouse worker picking orders", de="Lagerarbeiter für Bestellungen", fr="employé d'entrepôt préparant des commandes", it="magazziniere per la preparazione degli ordini"),
 "reception": dict(en="front desk job at a hotel", de="Arbeit am Empfang eines Hotels", fr="poste à la réception d'un hôtel", it="lavoro alla reception di un hotel"),
 "mechanical": dict(en="engineer designing machines", de="Ingenieur für die Konstruktion von Maschinen", fr="ingénieur de conception de machines", it="ingegnere per la progettazione di macchine"),
}
out = [dict(id=f"{r}-{l}", role=r, lang=l, text=t) for r, d in Q.items() for l, t in d.items()]
p = pathlib.Path(__file__).resolve().parent.parent / "fixtures" / "queries.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
print(len(out), "queries")
